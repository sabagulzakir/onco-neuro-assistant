"""Health diary: when a symptom happened and how bad it was. Only for people who are logged in.

It records and counts. It never explains the numbers; that is the doctor's part.
"""

from __future__ import annotations

import secrets
from datetime import date, time
from pathlib import Path
from time import time as now
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator

from src.database import Database, as_database, forget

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
    def __init__(self, target: Union[str, Path, Database]) -> None:
        self._db = as_database(target)
        self._db.setup([
            "CREATE TABLE IF NOT EXISTS diary (id TEXT PRIMARY KEY, owner TEXT, day TEXT, at TEXT, symptom TEXT, "
            "severity INTEGER, minutes INTEGER, note TEXT)",
            ("diary", "created", "DOUBLE PRECISION"),
        ])

    def add(self, owner: str, entry: DiaryEntry) -> str:
        """Returns the id, or "" when the diary is full."""
        entry_id = secrets.token_urlsafe(9)
        with self._db.transaction() as run:
            if run("SELECT count(*) FROM diary WHERE owner = ?", (owner,)).fetchone()[0] >= KEEP:
                return ""
            run("INSERT INTO diary (id, owner, day, at, symptom, severity, minutes, note, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                entry_id, owner, entry.day.isoformat(), entry.at.strftime("%H:%M") if entry.at else "",
                entry.symptom, entry.severity, entry.minutes, entry.note.strip(), now(),
            ))
        return entry_id

    def list(self, owner: str) -> list[dict[str, Any]]:
        """Newest first."""
        return self._db.remember("diary", ("list", owner), lambda: self._read_list(owner))

    def _read_list(self, owner: str) -> Any:
        with self._db.transaction() as run:
            rows = run(
                "SELECT id, day, at, symptom, severity, minutes, note FROM diary WHERE owner = ? "
                "ORDER BY day DESC, at DESC, coalesce(created, 0) DESC", (owner,)
            ).fetchall()
        return [dict(zip(("id", "day", "at", "symptom", "severity", "minutes", "note"), row)) for row in rows]

    def delete(self, owner: str, entry_id: Optional[str] = None) -> int:
        """Delete one entry, or all of them when no id is given."""
        with self._db.transaction() as run:
            if entry_id is None:
                return run("DELETE FROM diary WHERE owner = ?", (owner,)).rowcount
            return run("DELETE FROM diary WHERE id = ? AND owner = ?", (entry_id, owner)).rowcount

    def forget(self, owner: str) -> int:
        with self._db.transaction() as run:
            return forget(run, "diary", owner)
