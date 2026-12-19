import os, io, json, re, sqlite3, base64
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import anthropic

ROOT = Path(__file__).parent
DB = ROOT / "signals.db"
MODEL_PRO = os.getenv("MODEL_PRO", "claude-sonnet-5-5")
MODEL_FAST = os.getenv("MODEL_FAST", "claude-haiku-5-5")
MIN_CONFIDENCE = int(os.getenv("MIN_CONFIDENCE", "75"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "8"))

PROMPT = """You are a cautious chart screenshot analyst. Use ONLY visible chart evidence.
Read symbol, timeframe, current price if legible, trend, up to 3 visible support/resistance levels,
and last 3-5 candles' momentum/wicks/rejection. A breakout is confirmed only after candle close.
Choose UP, DOWN, or NO_TRADE. Use NO_TRADE for unclear, choppy, range-middle, ambiguous,
or low-quality screenshots. Never invent unreadable prices. Do not imply certainty or guaranteed profit.
Return ONLY JSON:
{"symbol":"","timeframe":"","trend":"UPTREND|DOWNTREND|RANGE|UNCLEAR",
"current_price":null,"support_levels":[],"resistance_levels":[],
"breakout":{"status":"NONE|BREAKOUT_UP|BREAKOUT_DOWN|FAKEOUT|RETEST","level":null,"confirmed":false},
"signal":"UP|DOWN|NO_TRADE","expiry":"1m|2m|3m|5m|10m|15m|null",
"confidence":0,"risk":"LOW|MEDIUM|HIGH",
"reasoning":"বাংলায় সর্বোচ্চ ২টি ছোট বাক্য","no_trade_reason":""}
Confidence is an estimate of visual setup clarity, NOT a probability of winning."""

app = FastAPI(title="AI Screenshot Signal Bot")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

def db():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, symbol TEXT,
            timeframe TEXT, signal TEXT, expiry TEXT, confidence INTEGER,
            risk TEXT, reasoning TEXT, no_trade_reason TEXT, result TEXT DEFAULT ''
        )""")
init_db()

def prepare_image(raw: bytes):
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "ছবিটি পড়া যাচ্ছে না। PNG/JPG/WEBP দিন।")
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode()

def call_ai(img_b64, model):
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    resp = client.messages.create(
        model=model, max_tokens=700, temperature=0,
        system=PROMPT,
        messages=[{"role":"user","content":[
            {"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":img_b64}},
            {"type":"text","text":"Analyze this chart screenshot. Return JSON only."}
        ]}]
    )
    raw = "".join(x.text for x in resp.content if x.type == "text")
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.I).strip()
    return json.loads(raw)

def safe_validate(r):
    signal = r.get("signal")
    if signal not in ("UP", "DOWN", "NO_TRADE"):
        r["signal"] = "NO_TRADE"
        r["expiry"] = None
        r["no_trade_reason"] = "AI ফলাফল সঠিক ফরম্যাটে আসেনি"
        return r
    if signal == "NO_TRADE":
        r["expiry"] = None
        return r
    if r.get("risk") not in ("LOW", "MEDIUM"):
        r.update(signal="NO_TRADE", expiry=None, no_trade_reason="ঝুঁকি বেশি বা অনির্ধারিত")
    elif int(r.get("confidence") or 0) < MIN_CONFIDENCE:
        r.update(signal="NO_TRADE", expiry=None, no_trade_reason=f"কনফিডেন্স {MIN_CONFIDENCE}% এর কম")
    elif r.get("expiry") not in {"1m","2m","3m","5m","10m","15m"}:
        r.update(signal="NO_TRADE", expiry=None, no_trade_reason="এক্সপায়ারি পরিষ্কার নয়")
    else:
        b = r.get("breakout") or {}
        up_ok = b.get("status") == "BREAKOUT_UP" and b.get("confirmed")
        dn_ok = b.get("status") == "BREAKOUT_DOWN" and b.get("confirmed")
        if r.get("trend") == "DOWNTREND" and signal == "UP" and not up_ok:
            r.update(signal="NO_TRADE", expiry=None, no_trade_reason="ডাউনট্রেন্ডে নিশ্চিত ব্রেকআউট নেই")
        elif r.get("trend") == "UPTREND" and signal == "DOWN" and not dn_ok:
            r.update(signal="NO_TRADE", expiry=None, no_trade_reason="আপট্রেন্ডে নিশ্চিত ব্রেকডাউন নেই")
        elif r.get("trend") in ("RANGE","UNCLEAR") and b.get("status") != "RETEST":
            r.update(signal="NO_TRADE", expiry=None, no_trade_reason="রেঞ্জ/অস্পষ্ট মার্কেট")
        elif b.get("status") == "FAKEOUT":
            r.update(signal="NO_TRADE", expiry=None, no_trade_reason="ফেক-আউটের ঝুঁকি")
    return r

@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "static" / "index.html").read_text(encoding="utf-8")

@app.get("/manifest.json")
def manifest():
    return JSONResponse({"name":"AI Screenshot Signal Bot","short_name":"AI Signal",
      "start_url":"/","display":"standalone","background_color":"#0b1220",
      "theme_color":"#111827","icons":[{"src":"/static/icon.svg","sizes":"any","type":"image/svg+xml","purpose":"any maskable"}]})

@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), mode: str = "pro"):
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(503, "সার্ভারে ANTHROPIC_API_KEY সেট করা হয়নি।")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"সর্বোচ্চ {MAX_UPLOAD_MB}MB ছবি আপলোড করা যাবে।")
    img = prepare_image(raw)
    try:
        if mode == "fast":
            result = call_ai(img, MODEL_FAST)
        else:
            # দুইটি পৃথক বিশ্লেষণ; অমিল হলে সতর্কতামূলক NO_TRADE
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                a, b = list(ex.map(lambda _: call_ai(img, MODEL_PRO), range(2)))
            if a.get("signal") != b.get("signal"):
                result = a
                result.update(signal="NO_TRADE", expiry=None, no_trade_reason="দুই AI বিশ্লেষণে মিল নেই")
                result["confidence"] = min(int(a.get("confidence") or 0), int(b.get("confidence") or 0))
            else:
                result = a
                result["confidence"] = min(int(a.get("confidence") or 0), int(b.get("confidence") or 0))
                if a.get("expiry") != b.get("expiry"):
                    result["expiry"] = None
                    result.update(signal="NO_TRADE", no_trade_reason="দুই AI-এর expiry এক নয়")
        result = safe_validate(result)
    except Exception as e:
        raise HTTPException(502, f"AI বিশ্লেষণ ব্যর্থ: {str(e)[:240]}")
    created = datetime.now(timezone.utc).isoformat()
    with db() as con:
        cur = con.execute("""INSERT INTO signals(created_at,symbol,timeframe,signal,expiry,confidence,risk,reasoning,no_trade_reason)
          VALUES(?,?,?,?,?,?,?,?,?)""",
          (created, result.get("symbol"), result.get("timeframe"), result.get("signal"),
           result.get("expiry"), int(result.get("confidence") or 0), result.get("risk"),
           result.get("reasoning"), result.get("no_trade_reason")))
        result["id"] = cur.lastrowid
    return result

@app.get("/api/history")
def history():
    with db() as con:
        rows = con.execute("SELECT * FROM signals ORDER BY id DESC LIMIT 50").fetchall()
    return [dict(x) for x in rows]

@app.post("/api/result/{signal_id}")
def set_result(signal_id: int, payload: dict):
    value = payload.get("result")
    if value not in ("win","loss"):
        raise HTTPException(400, "result অবশ্যই win অথবা loss হবে")
    with db() as con:
        cur = con.execute("UPDATE signals SET result=? WHERE id=?", (value, signal_id))
        if not cur.rowcount: raise HTTPException(404, "সিগন্যাল পাওয়া যায়নি")
    return {"ok": True}

@app.get("/api/stats")
def stats():
    with db() as con:
        total = con.execute("SELECT COUNT(*) n FROM signals").fetchone()["n"]
        done = con.execute("SELECT COUNT(*) n FROM signals WHERE result IN ('win','loss')").fetchone()["n"]
        wins = con.execute("SELECT COUNT(*) n FROM signals WHERE result='win'").fetchone()["n"]
    return {"total":total,"completed":done,"wins":wins,"losses":done-wins,
            "win_rate": round(wins/done*100,1) if done else None}
