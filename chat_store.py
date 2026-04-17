"""
chat_store.py — NoSQL chat persistence using TinyDB

TinyDB stores everything as a JSON file (chats.json).
Schema:
  sessions collection:
    { id, title, domain, created_at, updated_at }

  messages collection:
    { session_id, role, content, debug, timestamp }
"""

import os
import uuid
from datetime import datetime
from tinydb import TinyDB, Query

DB_PATH = os.path.join(os.path.dirname(__file__), "chats.json")

db          = TinyDB(DB_PATH)
sessions    = db.table("sessions")
messages    = db.table("messages")

Session = Query()
Message = Query()


# ─────────────────────────────────────────────
# Session CRUD
# ─────────────────────────────────────────────

def create_session(domain: str, first_message: str = "") -> str:
    """Create a new chat session. Returns the new session_id."""
    session_id = str(uuid.uuid4())
    title = _make_title(first_message) if first_message else "New Chat"
    sessions.insert({
        "session_id": session_id,
        "title":      title,
        "domain":     domain,
        "created_at": _now(),
        "updated_at": _now(),
    })
    return session_id


def get_all_sessions() -> list:
    """Return all sessions sorted by updated_at descending (newest first)."""
    all_s = sessions.all()
    return sorted(all_s, key=lambda s: s["updated_at"], reverse=True)


def get_session(session_id: str) -> dict | None:
    result = sessions.get(Session.session_id == session_id)
    return result


def update_session_title(session_id: str, title: str):
    sessions.update(
        {"title": title, "updated_at": _now()},
        Session.session_id == session_id
    )


def update_session_domain(session_id: str, domain: str):
    sessions.update(
        {"domain": domain, "updated_at": _now()},
        Session.session_id == session_id
    )


def touch_session(session_id: str):
    """Update the updated_at timestamp (called after each message)."""
    sessions.update({"updated_at": _now()}, Session.session_id == session_id)


def delete_session(session_id: str):
    sessions.remove(Session.session_id == session_id)
    messages.remove(Message.session_id == session_id)


# ─────────────────────────────────────────────
# Message CRUD
# ─────────────────────────────────────────────

def save_message(session_id: str, role: str, content: str, debug: dict = None):
    messages.insert({
        "session_id": session_id,
        "role":       role,
        "content":    content,
        "debug":      debug or {},
        "timestamp":  _now(),
    })
    touch_session(session_id)


def get_messages(session_id: str) -> list:
    """Return all messages for a session in chronological order."""
    msgs = messages.search(Message.session_id == session_id)
    return sorted(msgs, key=lambda m: m["timestamp"])


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _now() -> str:
    return datetime.utcnow().isoformat()


def _make_title(first_message: str) -> str:
    """Use the first 40 chars of the opening message as the chat title."""
    cleaned = first_message.strip().replace("\n", " ")
    return cleaned[:40] + ("…" if len(cleaned) > 40 else "")
