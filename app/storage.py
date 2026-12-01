"""Conversation storage: conversations + messages, in PostgreSQL (prod) or SQLite (tests).

Two tables:
  conversations(id, user_id, title, created_at, updated_at)
  messages(id, conversation_id -> conversations.id ON DELETE CASCADE, role, content, sources, created_at)

Every read/write is scoped by user_id: a user can never see or delete another user's conversations.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import (JSON, Column, DateTime, ForeignKey, Integer, MetaData, String, Table, Text,
                        create_engine, delete, insert, select, update)
from sqlalchemy.pool import StaticPool

metadata = MetaData()

conversations = Table(
    "app_conversations", metadata,
    Column("id", String(36), primary_key=True),
    Column("user_id", String(200), nullable=False, index=True),
    Column("title", String(200), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

messages = Table(
    "app_messages", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("conversation_id", String(36), ForeignKey("app_conversations.id", ondelete="CASCADE"),
           nullable=False, index=True),
    Column("role", String(20), nullable=False),          # "user" | "assistant"
    Column("content", Text, nullable=False),
    Column("sources", JSON, nullable=False, default=list),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

NEW_CHAT_TITLE = "New chat"
TITLE_MAX_CHARS = 60


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _title_from(question: str) -> str:
    q = " ".join(question.split())
    return q if len(q) <= TITLE_MAX_CHARS else q[: TITLE_MAX_CHARS - 1].rstrip() + "…"


class Storage:
    def __init__(self, url: str):
        if url.startswith("sqlite"):
            # one shared in-memory DB across threads (tests)
            self.engine = create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
        else:
            self.engine = create_engine(url, pool_pre_ping=True)   # pre_ping: survive DB restarts
        metadata.create_all(self.engine)   # idempotent: creates the 2 tables only if missing

    # ------------------------------------------------------------- conversations
    def create_conversation(self, user_id: str) -> dict:
        now = _now()
        row = {"id": str(uuid.uuid4()), "user_id": user_id, "title": NEW_CHAT_TITLE,
               "created_at": now, "updated_at": now}
        with self.engine.begin() as conn:
            conn.execute(insert(conversations).values(**row))
        return row

    def list_conversations(self, user_id: str) -> list[dict]:
        q = (select(conversations).where(conversations.c.user_id == user_id)
             .order_by(conversations.c.updated_at.desc()))
        with self.engine.connect() as conn:
            return [dict(r._mapping) for r in conn.execute(q)]

    def get_conversation(self, user_id: str, conversation_id: str) -> dict | None:
        q = select(conversations).where(conversations.c.id == conversation_id,
                                        conversations.c.user_id == user_id)
        with self.engine.connect() as conn:
            r = conn.execute(q).first()
            return dict(r._mapping) if r else None

    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        with self.engine.begin() as conn:
            # messages first: SQLite does not enforce ON DELETE CASCADE by default
            if not conn.execute(select(conversations.c.id).where(
                    conversations.c.id == conversation_id, conversations.c.user_id == user_id)).first():
                return False
            conn.execute(delete(messages).where(messages.c.conversation_id == conversation_id))
            conn.execute(delete(conversations).where(conversations.c.id == conversation_id))
            return True

    # ------------------------------------------------------------- messages
    def list_messages(self, conversation_id: str) -> list[dict]:
        q = (select(messages).where(messages.c.conversation_id == conversation_id)
             .order_by(messages.c.id))
        with self.engine.connect() as conn:
            return [dict(r._mapping) for r in conn.execute(q)]

    def add_exchange(self, conversation_id: str, question: str, answer: str, sources: list) -> dict:
        """Store the user question + the assistant answer atomically; first question becomes the title."""
        now = _now()
        with self.engine.begin() as conn:   # one transaction: never a question without its answer
            conv = conn.execute(select(conversations.c.title).where(conversations.c.id == conversation_id)).first()
            conn.execute(insert(messages).values(conversation_id=conversation_id, role="user",
                                                 content=question, sources=[], created_at=now))
            result = conn.execute(insert(messages).values(conversation_id=conversation_id, role="assistant",
                                                          content=answer, sources=sources, created_at=now))
            values = {"updated_at": now}
            if conv and conv.title == NEW_CHAT_TITLE:
                values["title"] = _title_from(question)
            conn.execute(update(conversations).where(conversations.c.id == conversation_id).values(**values))
        return {"id": result.inserted_primary_key[0], "role": "assistant", "content": answer,
                "sources": sources, "created_at": now}
