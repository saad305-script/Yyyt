import hmac
import logging
import os
import sqlite3
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BASE_URL = os.getenv("QWEN_BASE_URL", "").strip()
MODEL = os.getenv("QWEN_MODEL", "").strip()
API_KEY = os.getenv("QWEN_API_KEY", "").strip() or "local-no-key"
ACCESS_PASSWORD = os.getenv("APP_ACCESS_PASSWORD", "").strip()
MAX_HISTORY = max(2, min(100, int(os.getenv("MAX_HISTORY_MESSAGES", "24"))))
DB_PATH = Path(os.getenv("DATABASE_PATH", str(ROOT / "chat_history.sqlite3")))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("qwen-chat")

app = FastAPI(title="Qwen Chat", version="0.2.0")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    conversation_id: Optional[str] = Field(default="default", max_length=100)


def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    return conn


def require_access(x_app_password: Optional[str]):
    if not ACCESS_PASSWORD:
        raise HTTPException(status_code=503, detail="إعداد الحماية غير مكتمل على الخادم.")
    if not x_app_password or not hmac.compare_digest(x_app_password, ACCESS_PASSWORD):
        raise HTTPException(status_code=401, detail="كلمة مرور التطبيق غير صحيحة.")


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "model_configured": bool(MODEL and BASE_URL),
        "password_required": bool(ACCESS_PASSWORD),
    }


@app.get("/api/history")
def history(conversation_id: str = "default", x_app_password: Optional[str] = Header(default=None)):
    require_access(x_app_password)
    with db() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 100",
            (conversation_id,),
        ).fetchall()
    return {"messages": [{"role": role, "content": content} for role, content in reversed(rows)]}


@app.post("/api/chat")
def chat(body: ChatRequest, x_app_password: Optional[str] = Header(default=None)):
    require_access(x_app_password)
    if not BASE_URL or not MODEL:
        raise HTTPException(
            status_code=503,
            detail="لم يتم إعداد اتصال Qwen بعد. راجع إعدادات النموذج في الاستضافة.",
        )

    conversation_id = body.conversation_id or "default"
    with db() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT ?",
            (conversation_id, MAX_HISTORY),
        ).fetchall()

    messages = [
        {"role": "system", "content": "أنت مساعد ذكي ومفيد. أجب بلغة المستخدم، واستخدم العربية عندما يكتب بها."}
    ]
    messages.extend(
        {"role": role, "content": content}
        for role, content in reversed(rows)
    )
    messages.append({"role": "user", "content": body.message})

    try:
        client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=180.0)
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7,
        )
        answer = response.choices[0].message.content or ""
        if not answer:
            raise RuntimeError("The model returned an empty response")
    except Exception:
        logger.exception("Qwen provider request failed")
        raise HTTPException(status_code=502, detail="تعذر الحصول على رد من نموذج Qwen. تحقق من إعدادات الاتصال والحصة.")

    with db() as conn:
        conn.executemany(
            "INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
            [(conversation_id, "user", body.message), (conversation_id, "assistant", answer)],
        )
    return {"reply": answer, "model": MODEL}


@app.delete("/api/history")
def clear_history(conversation_id: str = "default", x_app_password: Optional[str] = Header(default=None)):
    require_access(x_app_password)
    with db() as conn:
        conn.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
    return {"ok": True}
