"""Accounts, login tokens, rate limits and admin checks. Data lives in SQLite or Postgres (src/database.py)."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional, Union

import bcrypt

from src.database import Database, as_database

TOKEN_DAYS = 7
_USERNAME = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD = 8


class AuthError(ValueError):
    """Bad credentials or an invalid new account. The message is safe to show."""


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _new_recovery_code() -> str:
    """80 random bits without look-alike letters, for example K7QM-2XHD-9TRW-4BNC."""
    letters = "".join(secrets.choice("ABCDEFGHJKMNPQRSTVWXYZ23456789") for _ in range(16))
    return "-".join(letters[i:i + 4] for i in range(0, 16, 4))


def _recovery_digest(code: str) -> str:
    return _digest(re.sub(r"[^A-Z0-9]", "", code.upper()))


class UserStore:
    """Users with bcrypt passwords. Only a hash of each login token and recovery code is stored."""

    def __init__(self, target: Union[str, Path, Database]) -> None:
        self._db = as_database(target)
        self._db.setup([
            "CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY {nocase}, password {blob})",
            "CREATE UNIQUE INDEX IF NOT EXISTS users_lower ON users (lower(name))",
            ("users", "recovery", "TEXT"),
            "CREATE TABLE IF NOT EXISTS tokens (digest TEXT PRIMARY KEY, name TEXT, expires DOUBLE PRECISION)",
        ])
        # Checked when the user does not exist, so the reply time does not reveal which names are taken
        self._dummy = bcrypt.hashpw(b"no such user", bcrypt.gensalt())

    @staticmethod
    def _bytes(password: str) -> bytes:
        # bcrypt reads at most 72 bytes; hashing first keeps long and Urdu passwords fully significant
        return hashlib.sha256(password.encode("utf-8")).hexdigest().encode("ascii")

    def _hash(self, password: str) -> bytes:
        if len(password) < MIN_PASSWORD:
            raise AuthError(f"The password needs at least {MIN_PASSWORD} characters.")
        return bcrypt.hashpw(self._bytes(password), bcrypt.gensalt())

    def register(self, name: str, password: str) -> str:
        """Returns the recovery code. It is shown once and cannot be read again."""
        if not _USERNAME.match(name):
            raise AuthError("Use 3 to 32 letters, numbers, dots, dashes or underscores for the username.")
        hashed, code = self._hash(password), _new_recovery_code()
        with self._db.transaction() as run:
            added = run("INSERT INTO users (name, password, recovery) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                        (name, hashed, _recovery_digest(code))).rowcount
        if not added:
            raise AuthError("That username is taken.")
        return code

    def check(self, name: str, password: str) -> str:
        """The name as it was registered. Raises AuthError when the password is wrong."""
        with self._db.transaction() as run:
            row = run("SELECT name, password FROM users WHERE lower(name) = lower(?)", (name,)).fetchone()
        ok = bcrypt.checkpw(self._bytes(password), bytes(row[1]) if row else self._dummy)
        if not row or not ok:
            raise AuthError("Wrong username or password.")
        return row[0]

    def login(self, name: str, password: str) -> str:
        name = self.check(name, password)
        token = secrets.token_urlsafe(32)
        with self._db.transaction() as run:
            run("DELETE FROM tokens WHERE expires < ?", (time.time(),))
            run("INSERT INTO tokens VALUES (?, ?, ?)", (_digest(token), name, time.time() + TOKEN_DAYS * 86400))
        return token

    def new_recovery_code(self, name: str, password: str) -> str:
        name, code = self.check(name, password), _new_recovery_code()
        with self._db.transaction() as run:
            run("UPDATE users SET recovery = ? WHERE name = ?", (_recovery_digest(code), name))
        return code

    def reset_password(self, name: str, code: str, password: str) -> str:
        """Set a new password with the recovery code. Logs out everywhere and returns a new code."""
        with self._db.transaction() as run:
            row = run("SELECT name, recovery FROM users WHERE lower(name) = lower(?)", (name,)).fetchone()
        if not hmac.compare_digest((row and row[1]) or _digest(secrets.token_hex()), _recovery_digest(code)):
            raise AuthError("The username and the recovery code do not match.")
        hashed, new_code = self._hash(password), _new_recovery_code()
        with self._db.transaction() as run:
            changed = run("UPDATE users SET password = ?, recovery = ? WHERE name = ? AND recovery = ?",
                          (hashed, _recovery_digest(new_code), row[0], row[1])).rowcount
            if not changed:  # the same code was used a moment ago
                raise AuthError("The username and the recovery code do not match.")
            run("DELETE FROM tokens WHERE name = ?", (row[0],))
        return new_code

    def delete(self, name: str) -> None:
        with self._db.transaction() as run:
            run("DELETE FROM tokens WHERE name = ?", (name,))
            run("DELETE FROM users WHERE name = ?", (name,))

    def user_for(self, token: str) -> Optional[str]:
        if not token:
            return None
        row = self._db.remember("tokens", _digest(token), lambda: self._read_token(_digest(token)))
        return row[0] if row and row[1] > time.time() else None

    def _read_token(self, digest: str) -> Any:
        with self._db.transaction() as run:
            return run("SELECT name, expires FROM tokens WHERE digest = ?", (digest,)).fetchone()

    def logout(self, token: str) -> None:
        with self._db.transaction() as run:
            run("DELETE FROM tokens WHERE digest = ?", (_digest(token),))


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
