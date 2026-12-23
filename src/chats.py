"""Earlier conversations of people who are logged in. Each person can only reach their own."""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

KEEP = 50  # chats per person; the oldest go first


class SavedMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=12_000)
    sources: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    is_emergency: bool = False
    detected_language: str = Field(default="english", max_length=32)
    follow_up_topic: str = Field(default="", max_length=300)
    follow_ups: list[str] = Field(default_factory=list, max_length=6)
    unsupported_numbers: list[str] = Field(default_factory=list, max_length=100)


class SaveChatRequest(BaseModel):
    id: Optional[str] = Field(default=None, max_length=64)  # empty for a new chat
    messages: list[SavedMessage] = Field(..., min_length=1, max_length=200)


class ChatStore:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        with self._db:
            self._db.execute("PRAGMA secure_delete = ON")  # deleted health chats are overwritten, not just unlinked
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, owner TEXT, title TEXT, updated REAL, messages TEXT)"
            )

    def save(self, owner: str, messages: list[dict[str, Any]], chat_id: Optional[str] = None) -> Optional[str]:
        """Returns the chat id, or None when the given chat does not exist for this person."""
        title = next((m["content"] for m in messages if m["role"] == "user"), "Chat").replace("\n", " ")[:60]
        body = json.dumps(messages, ensure_ascii=False)
        with self._lock, self._db:
            if chat_id:
                found = self._db.execute(
                    "UPDATE chats SET title = ?, updated = ?, messages = ? WHERE id = ? AND owner = ?",
                    (title, time.time(), body, chat_id, owner),
                ).rowcount
                return chat_id if found else None
            chat_id = secrets.token_urlsafe(12)
            self._db.execute("INSERT INTO chats VALUES (?, ?, ?, ?, ?)", (chat_id, owner, title, time.time(), body))
            self._db.execute(
                "DELETE FROM chats WHERE owner = ? AND id NOT IN "
                "(SELECT id FROM chats WHERE owner = ? ORDER BY updated DESC, rowid DESC LIMIT ?)", (owner, owner, KEEP),
            )
        return chat_id

    def list(self, owner: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, title, updated FROM chats WHERE owner = ? ORDER BY updated DESC, rowid DESC", (owner,)
            ).fetchall()
        return [{"id": i, "title": t, "updated": u} for i, t, u in rows]

    def get(self, owner: str, chat_id: str) -> Optional[list[dict[str, Any]]]:
        with self._lock:
            row = self._db.execute("SELECT messages FROM chats WHERE id = ? AND owner = ?", (chat_id, owner)).fetchone()
        return json.loads(row[0]) if row else None

    def delete(self, owner: str, chat_id: Optional[str] = None) -> int:
        """Delete one chat, or all of them when no id is given."""
        with self._lock, self._db:
            if chat_id is None:
                return self._db.execute("DELETE FROM chats WHERE owner = ?", (owner,)).rowcount
            return self._db.execute("DELETE FROM chats WHERE id = ? AND owner = ?", (chat_id, owner)).rowcount
