"""Health diary: when a symptom happened and how bad it was. Only for people who are logged in.

It records and counts. It never explains the numbers; that is the doctor's part.
"""

from __future__ import annotations

import secrets
import sqlite3
import threading
from datetime import date, time
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

SYMPTOMS = ("headache", "seizure", "low_mood", "anxiety", "tremor", "dizziness", "nausea", "pain", "tiredness", "sleep", "other")
KEEP = 1000  # entries per person


class DiaryEntry(BaseModel):
    day: date
    at: Optional[time] = None
    symptom: Literal[SYMPTOMS]
    severity: int = Field(..., ge=1, le=10)
    minutes: Optional[int] = Field(default=None, ge=0, le=1440)
    note: str = Field(default="", max_length=300)

    @field_validator("day")
    @classmethod
    def not_in_the_future(cls, value: date) -> date:
        # One day of slack, because the server can be in another time zone
        if (value - date.today()).days > 1:
            raise ValueError("The day is in the future.")
        return value


class DiaryStore:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        with self._db:
            self._db.execute("PRAGMA secure_delete = ON")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS diary (id TEXT PRIMARY KEY, owner TEXT, day TEXT, at TEXT, symptom TEXT, "
                "severity INTEGER, minutes INTEGER, note TEXT)"
            )

    def add(self, owner: str, entry: DiaryEntry) -> str:
        """Returns the id, or "" when the diary is full."""
        entry_id = secrets.token_urlsafe(9)
        with self._lock, self._db:
            if self._db.execute("SELECT count(*) FROM diary WHERE owner = ?", (owner,)).fetchone()[0] >= KEEP:
                return ""
            self._db.execute("INSERT INTO diary VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                entry_id, owner, entry.day.isoformat(), entry.at.strftime("%H:%M") if entry.at else "",
                entry.symptom, entry.severity, entry.minutes, entry.note.strip(),
            ))
        return entry_id

    def list(self, owner: str) -> list[dict[str, Any]]:
        """Newest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id, day, at, symptom, severity, minutes, note FROM diary WHERE owner = ? "
                "ORDER BY day DESC, at DESC, rowid DESC", (owner,)
            ).fetchall()
        return [dict(zip(("id", "day", "at", "symptom", "severity", "minutes", "note"), row)) for row in rows]

    def delete(self, owner: str, entry_id: Optional[str] = None) -> int:
        """Delete one entry, or all of them when no id is given."""
        with self._lock, self._db:
            if entry_id is None:
                return self._db.execute("DELETE FROM diary WHERE owner = ?", (owner,)).rowcount
            return self._db.execute("DELETE FROM diary WHERE id = ? AND owner = ?", (entry_id, owner)).rowcount
