"""HTTP API around the RAG pipeline. Run from p1_ml_rag/:   uvicorn api:app --app-dir app --reload
Interactive docs: http://localhost:8000/docs

The API is the single entry point: validation, user scoping, errors, logs.
It is NOT exposed directly to the internet: only the UI (behind the login proxy) calls it.
"""
import logging
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config  # noqa: E402
from rag import answer  # noqa: E402
from storage import Storage  # noqa: E402

logger = logging.getLogger("api")
logging.basicConfig(level=logging.INFO)

MAX_QUESTION_CHARS = 1000
HISTORY_TURNS = 6   # last N messages passed to the pipeline (used once the RAG is conversational)

app = FastAPI(title="ML Books RAG API", version="1.0")


# ------------------------------------------------------------------ dependencies
@lru_cache
def get_storage() -> Storage:
    return Storage(os.getenv("APP_DATABASE_URL", config.PGVECTOR_CONNECTION_STRING))


def get_user(x_user: str = Header(default="local")) -> str:
    """Identity set by the login proxy (Caddy) in production. Locally: 'local'."""
    return x_user.strip() or "local"


# ------------------------------------------------------------------ schemas
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class Source(BaseModel):
    n: int
    title: str
    chapter: str
    page_label: str


class Message(BaseModel):
    role: str
    content: str
    sources: list[Source] = []


class AskResponse(Message):
    latency_ms: int


class Conversation(BaseModel):
    id: str
    title: str


# ------------------------------------------------------------------ routes
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/conversations", response_model=list[Conversation])
def list_conversations(user: str = Depends(get_user), storage: Storage = Depends(get_storage)):
    return storage.list_conversations(user)


@app.post("/conversations", response_model=Conversation, status_code=201)
def create_conversation(user: str = Depends(get_user), storage: Storage = Depends(get_storage)):
    return storage.create_conversation(user)


@app.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, user: str = Depends(get_user),
                        storage: Storage = Depends(get_storage)):
    if not storage.delete_conversation(user, conversation_id):
        raise HTTPException(404, "Conversation not found")


@app.get("/conversations/{conversation_id}/messages", response_model=list[Message])
def list_messages(conversation_id: str, user: str = Depends(get_user), storage: Storage = Depends(get_storage)):
    if not storage.get_conversation(user, conversation_id):
        raise HTTPException(404, "Conversation not found")
    return storage.list_messages(conversation_id)


@app.post("/conversations/{conversation_id}/messages", response_model=AskResponse)
def ask(conversation_id: str, body: AskRequest, user: str = Depends(get_user),
        storage: Storage = Depends(get_storage)):
    if not storage.get_conversation(user, conversation_id):
        raise HTTPException(404, "Conversation not found")
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Empty question")

    history = [{"role": m["role"], "content": m["content"]}
               for m in storage.list_messages(conversation_id)[-HISTORY_TURNS:]]
    t0 = time.time()
    try:
        result = answer(question, history)
    except Exception:
        # Full details in the server logs, never in the response (would leak internals)
        logger.exception("RAG pipeline failed (conversation=%s)", conversation_id)
        raise HTTPException(503, "The assistant is temporarily unavailable. Please try again.")
    latency_ms = int((time.time() - t0) * 1000)

    saved = storage.add_exchange(conversation_id, question, result["answer"], result["sources"])
    logger.info("answered conversation=%s latency_ms=%d sources=%d standalone=%r", conversation_id, latency_ms,
                len(result["sources"]), result.get("standalone_question"))
    # Only answer + cited sources go back: never the context/retrieved chunks (copyright, size, internals)
    return {**saved, "latency_ms": latency_ms}
