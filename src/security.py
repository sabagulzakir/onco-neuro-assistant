"""Accounts, login tokens, rate limits and admin checks. Data lives in one SQLite file."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

import bcrypt

TOKEN_DAYS = 7
_USERNAME = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD = 8


class AuthError(ValueError):
    """Bad credentials or an invalid new account. The message is safe to show."""


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class UserStore:
    """Users with bcrypt passwords. Only a hash of each login token is stored."""

    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        with self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY COLLATE NOCASE, password BLOB)")
            self._db.execute("CREATE TABLE IF NOT EXISTS tokens (digest TEXT PRIMARY KEY, name TEXT, expires REAL)")
        # Checked when the user does not exist, so the reply time does not reveal which names are taken
        self._dummy = bcrypt.hashpw(b"no such user", bcrypt.gensalt())

    @staticmethod
    def _bytes(password: str) -> bytes:
        # bcrypt reads at most 72 bytes; hashing first keeps long and Urdu passwords fully significant
        return hashlib.sha256(password.encode("utf-8")).hexdigest().encode("ascii")

    def register(self, name: str, password: str) -> None:
        if not _USERNAME.match(name):
            raise AuthError("Use 3 to 32 letters, numbers, dots, dashes or underscores for the username.")
        if len(password) < MIN_PASSWORD:
            raise AuthError(f"The password needs at least {MIN_PASSWORD} characters.")
        hashed = bcrypt.hashpw(self._bytes(password), bcrypt.gensalt())
        try:
            with self._lock, self._db:
                self._db.execute("INSERT INTO users VALUES (?, ?)", (name, hashed))
        except sqlite3.IntegrityError as exc:
            raise AuthError("That username is taken.") from exc

    def login(self, name: str, password: str) -> str:
        with self._lock:
            row = self._db.execute("SELECT name, password FROM users WHERE name = ?", (name,)).fetchone()
        ok = bcrypt.checkpw(self._bytes(password), row[1] if row else self._dummy)
        if not row or not ok:
            raise AuthError("Wrong username or password.")
        token = secrets.token_urlsafe(32)
        with self._lock, self._db:
            self._db.execute("DELETE FROM tokens WHERE expires < ?", (time.time(),))
            self._db.execute("INSERT INTO tokens VALUES (?, ?, ?)", (_digest(token), row[0], time.time() + TOKEN_DAYS * 86400))
        return token

    def user_for(self, token: str) -> Optional[str]:
        if not token:
            return None
        with self._lock:
            row = self._db.execute("SELECT name, expires FROM tokens WHERE digest = ?", (_digest(token),)).fetchone()
        return row[0] if row and row[1] > time.time() else None

    def logout(self, token: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM tokens WHERE digest = ?", (_digest(token),))


class RateLimiter:
    """Sliding-window limits per caller, kept in memory. Use one server process, or limits are per process."""

    def __init__(self, per_minute: int, per_day: int) -> None:
        self.windows = ((60, per_minute), (86400, per_day))
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def retry_after(self, caller: str, now: Optional[float] = None) -> int:
        """Record one request. Returns 0 when allowed, otherwise the seconds to wait."""
        now = time.time() if now is None else now
        with self._lock:
            if len(self._hits) > 10_000:
                for key in [k for k, v in self._hits.items() if not v or v[-1] < now - 86400]:
                    del self._hits[key]
            hits = self._hits[caller]
            while hits and hits[0] <= now - 86400:
                hits.popleft()
            for seconds, limit in self.windows:
                recent = [t for t in hits if t > now - seconds]
                if limit and len(recent) >= limit:
                    return max(1, int(recent[-limit] + seconds - now) + 1)
            hits.append(now)
        return 0


def is_admin(given: str, expected: str) -> bool:
    """Constant-time token check. With no admin token configured, nobody is admin."""
    return bool(expected) and hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))
