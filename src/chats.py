"""Earlier conversations. Each account and each browser can only reach its own; a chat with a link can be read by anyone who has it."""

from __future__ import annotations

import json
import secrets
import time
from pathlib import Path
from typing import Any, Optional, Union

from pydantic import BaseModel, Field

from src.database import Database, as_database, forget

KEEP = 50  # chats per person; the oldest go first
GUEST = "guest:"  # start of the owner name of a browser without a login; a username cannot contain ":"
GUEST_DAYS = 90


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


class ChatIds(BaseModel):
    ids: list[str] = Field(..., max_length=KEEP)


class ChatStore:
    def __init__(self, target: Union[str, Path, Database]) -> None:
        self._db = as_database(target)
        self._db.setup([
            "CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, owner TEXT, title TEXT, updated DOUBLE PRECISION, messages TEXT)",
            ("chats", "share", "TEXT"),  # secret part of the link, empty when the chat has none
        ])

    def save(self, owner: str, messages: list[dict[str, Any]], chat_id: Optional[str] = None) -> Optional[str]:
        """Returns the chat id, or None when the given chat does not exist for this person."""
        title = next((m["content"] for m in messages if m["role"] == "user"), "Chat").replace("\n", " ")[:60]
        body = json.dumps(messages, ensure_ascii=False)
        with self._db.transaction() as run:
            if chat_id:
                found = run(
                    "UPDATE chats SET title = ?, updated = ?, messages = ? WHERE id = ? AND owner = ?",
                    (title, time.time(), body, chat_id, owner),
                ).rowcount
                return chat_id if found else None
            chat_id = secrets.token_urlsafe(12)
            run("INSERT INTO chats (id, owner, title, updated, messages) VALUES (?, ?, ?, ?, ?)", (chat_id, owner, title, time.time(), body))
            run("DELETE FROM chats WHERE owner = ? AND id NOT IN "
                "(SELECT id FROM chats WHERE owner = ? ORDER BY updated DESC LIMIT ?)", (owner, owner, KEEP))
            if owner.startswith(GUEST):
                run("DELETE FROM chats WHERE substr(owner, 1, ?) = ? AND updated < ?",
                    (len(GUEST), GUEST, time.time() - GUEST_DAYS * 86_400))
        return chat_id

    def list(self, owner: str) -> list[dict[str, Any]]:
        return self._db.remember("chats", ("list", owner), lambda: self._read_list(owner))

    def _read_list(self, owner: str) -> Any:
        with self._db.transaction() as run:
            rows = run("SELECT id, title, updated FROM chats WHERE owner = ? ORDER BY updated DESC", (owner,)).fetchall()
        return [{"id": i, "title": t, "updated": u} for i, t, u in rows]

    def get(self, owner: str, chat_id: str) -> Optional[list[dict[str, Any]]]:
        with self._db.transaction() as run:
            row = run("SELECT messages FROM chats WHERE id = ? AND owner = ?", (chat_id, owner)).fetchone()
        return json.loads(row[0]) if row else None

    def claim(self, guest: str, owner: str, ids: list[str]) -> int:
        """Move chats of a browser into the account the person has just logged in to."""
        with self._db.transaction() as run:
            return sum(run("UPDATE chats SET owner = ? WHERE id = ? AND owner = ?", (owner, i, guest)).rowcount for i in ids)

    def share(self, owner: str, chat_id: str) -> Optional[str]:
        """The secret part of the link to this chat. The same one every time."""
        with self._db.transaction() as run:
            row = run("SELECT share FROM chats WHERE id = ? AND owner = ?", (chat_id, owner)).fetchone()
            if not row:
                return None
            token = row[0] or secrets.token_urlsafe(24)
            run("UPDATE chats SET share = ? WHERE id = ?", (token, chat_id))
        return token

    def unshare(self, owner: str, chat_id: str) -> int:
        with self._db.transaction() as run:
            return run("UPDATE chats SET share = NULL WHERE id = ? AND owner = ?", (chat_id, owner)).rowcount

    def shared(self, token: str) -> Optional[list[dict[str, Any]]]:
        with self._db.transaction() as run:
            row = run("SELECT messages FROM chats WHERE share = ?", (token,)).fetchone()
        return json.loads(row[0]) if row else None

    def delete(self, owner: str, chat_id: Optional[str] = None) -> int:
        """Delete one chat, or all of them when no id is given."""
        with self._db.transaction() as run:
            if chat_id is None:
                return run("DELETE FROM chats WHERE owner = ?", (owner,)).rowcount
            return run("DELETE FROM chats WHERE id = ? AND owner = ?", (chat_id, owner)).rowcount

    def forget(self, owner: str) -> int:
        with self._db.transaction() as run:
            return forget(run, "chats", owner)
