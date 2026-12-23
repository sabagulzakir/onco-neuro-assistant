"""Remembers answers to questions that many people ask, so they come at once and cost no AI request.

Only the first question of a chat is remembered, and only for exactly the same words: a similar question can need a
different medical answer. The question itself is not stored, only a hash of it.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Optional, Union

from src.database import Database, as_database

KEEP = 1000


def answer_key(*parts: Any) -> str:
    """Small differences in spaces, capitals and punctuation do not matter."""
    tidy = [" ".join(re.findall(r"[^\W_]+(?:\.\d+)?", str(p).lower())) for p in parts]
    return hashlib.sha256("|".join(tidy).encode("utf-8")).hexdigest()


class AnswerCache:
    def __init__(self, target: Union[str, Path, Database]) -> None:
        self._db = as_database(target)
        self._db.setup(["CREATE TABLE IF NOT EXISTS answers (id TEXT PRIMARY KEY, body TEXT, created DOUBLE PRECISION)"])

    def get(self, key: str, max_days: float) -> Optional[dict[str, Any]]:
        with self._db.transaction() as run:
            row = run("SELECT body, created FROM answers WHERE id = ?", (key,)).fetchone()
        return json.loads(row[0]) if row and row[1] > time.time() - max_days * 86400 else None

    def put(self, key: str, body: dict[str, Any]) -> None:
        with self._db.transaction() as run:
            run("DELETE FROM answers WHERE id = ?", (key,))
            run("INSERT INTO answers VALUES (?, ?, ?)", (key, json.dumps(body, ensure_ascii=False), time.time()))
            run("DELETE FROM answers WHERE id NOT IN (SELECT id FROM answers ORDER BY created DESC LIMIT ?)", (KEEP,))

    def drop(self, key: str) -> None:
        with self._db.transaction() as run:
            run("DELETE FROM answers WHERE id = ?", (key,))
