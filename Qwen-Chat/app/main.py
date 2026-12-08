import os
import sqlite3
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BASE_URL = os.getenv("QWEN_BASE_URL", "").strip()
MODEL = os.getenv("QWEN_MODEL", "").strip()
API_KEY = os.getenv("QWEN_API_KEY", "").strip() or "local-no-key"
MAX_HISTORY = max(2, int(os.getenv("MAX_HISTORY_MESSAGES", "24")))
DB_PATH = ROOT / "chat_history.sqlite3"

app = FastAPI(title="Qwen Chat", version="0.1.0")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    conversation_id: Optional[str] = Field(default="default", max_length=100)


def db():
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


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "model_configured": bool(MODEL),
        "endpoint_configured": bool(BASE_URL),
    }


@app.get("/api/history")
def history(conversation_id: str = "default"):
    with db() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 100",
            (conversation_id,),
        ).fetchall()
    return {"messages": [{"role": r, "content": c} for r, c in reversed(rows)]}


@app.post("/api/chat")
def chat(body: ChatRequest):
    if not BASE_URL or not MODEL:
        raise HTTPException(
            status_code=503,
            detail="لم يتم إعداد خادم Qwen بعد. أضف QWEN_BASE_URL و QWEN_MODEL في ملف .env.",
        )

    conversation_id = body.conversation_id or "default"
    with db() as conn:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (?, 'user', ?)",
            (conversation_id, body.message),
        )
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

    try:
        client = OpenAI(
            base_url=BASE_URL,
            api_key=API_KEY,
            timeout=180.0,
        )
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7,
        )
        answer = response.choices[0].message.content or ""
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"تعذر الاتصال بخادم النموذج: {str(exc)[:500]}")

    with db() as conn:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (?, 'assistant', ?)",
            (conversation_id, answer),
        )
    return {"reply": answer, "model": MODEL}


@app.delete("/api/history")
def clear_history(conversation_id: str = "default"):
    with db() as conn:
        conn.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
    return {"ok": True}
