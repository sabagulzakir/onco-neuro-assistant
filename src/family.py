"""Family members inside one account, and saved reports and symptom checks.

The owner of a row is "name" for the account holder and "name/member" for a family member. A username cannot contain "/".
"""

from __future__ import annotations

import json
import secrets
import time
from datetime import date
from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator

from src.database import Database, as_database, forget

MAX_MEMBERS = 8
KEEP_RECORDS = 40  # per person; the oldest go first
MAX_RECORD = 60_000  # characters


class NewMember(BaseModel):
    name: str = Field(..., min_length=1, max_length=30)

    @field_validator("name")
    @classmethod
    def tidy(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("The name is empty.")
        return value


class NewRecord(BaseModel):
    kind: Literal["report", "symptoms"]
    day: date
    title: str = Field(default="", max_length=80)
    body: dict[str, Any]

    @field_validator("body")
    @classmethod
    def not_too_big(cls, value: dict[str, Any]) -> dict[str, Any]:
        if len(json.dumps(value, ensure_ascii=False)) > MAX_RECORD:
            raise ValueError("This is too long to save.")
        return value


class FamilyStore:
    def __init__(self, target: Union[str, Path, Database]) -> None:
        self._db = as_database(target)
        self._db.setup(["CREATE TABLE IF NOT EXISTS members (id TEXT PRIMARY KEY, owner TEXT, name TEXT, created DOUBLE PRECISION)"])

    def add(self, owner: str, name: str) -> Optional[str]:
        """Returns the id, or None when there are already too many."""
        member_id = secrets.token_hex(6)
        with self._db.transaction() as run:
            if run("SELECT count(*) FROM members WHERE owner = ?", (owner,)).fetchone()[0] >= MAX_MEMBERS:
                return None
            run("INSERT INTO members VALUES (?, ?, ?, ?)", (member_id, owner, name, time.time()))
        return member_id

    def list(self, owner: str) -> list[dict[str, str]]:
        return self._db.remember("members", ("list", owner), lambda: self._read_list(owner))

    def _read_list(self, owner: str) -> Any:
        with self._db.transaction() as run:
            rows = run("SELECT id, name FROM members WHERE owner = ? ORDER BY created", (owner,)).fetchall()
        return [{"id": i, "name": n} for i, n in rows]

    def owns(self, owner: str, member_id: str) -> bool:
        return self._db.remember("members", ("owns", owner, member_id), lambda: self._read_owns(owner, member_id))

    def _read_owns(self, owner: str, member_id: str) -> Any:
        with self._db.transaction() as run:
            return run("SELECT 1 FROM members WHERE id = ? AND owner = ?", (member_id, owner)).fetchone() is not None

    def delete(self, owner: str, member_id: Optional[str] = None) -> int:
        with self._db.transaction() as run:
            if member_id is None:
                return run("DELETE FROM members WHERE owner = ?", (owner,)).rowcount
            return run("DELETE FROM members WHERE id = ? AND owner = ?", (member_id, owner)).rowcount


class RecordStore:
    def __init__(self, target: Union[str, Path, Database]) -> None:
        self._db = as_database(target)
        self._db.setup([
            "CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, owner TEXT, kind TEXT, day TEXT, title TEXT, "
            "body TEXT, created DOUBLE PRECISION)"
        ])

    def add(self, owner: str, record: NewRecord) -> str:
        record_id = secrets.token_urlsafe(9)
        with self._db.transaction() as run:
            run("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?)", (
                record_id, owner, record.kind, record.day.isoformat(), record.title,
                json.dumps(record.body, ensure_ascii=False), time.time(),
            ))
            run("DELETE FROM records WHERE owner = ? AND id NOT IN "
                "(SELECT id FROM records WHERE owner = ? ORDER BY created DESC LIMIT ?)", (owner, owner, KEEP_RECORDS))
        return record_id

    def list(self, owner: str) -> list[dict[str, Any]]:
        """Newest first, by the date on the report."""
        return self._db.remember("records", ("list", owner), lambda: self._read_list(owner))

    def _read_list(self, owner: str) -> Any:
        with self._db.transaction() as run:
            rows = run("SELECT id, kind, day, title, body FROM records WHERE owner = ? ORDER BY day DESC, created DESC", (owner,)).fetchall()
        return [{"id": i, "kind": k, "day": d, "title": t, "body": json.loads(b)} for i, k, d, t, b in rows]

    def delete(self, owner: str, record_id: str) -> int:
        with self._db.transaction() as run:
            return run("DELETE FROM records WHERE id = ? AND owner = ?", (record_id, owner)).rowcount

    def forget(self, owner: str) -> int:
        with self._db.transaction() as run:
            return forget(run, "records", owner)
