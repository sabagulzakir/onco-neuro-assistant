"""One small layer over SQLite (a file on this computer) and Postgres (a free online database, kept after a restart).

SQL is written once with "?" for values. {blob} and {nocase} in CREATE statements differ between the two.
"""

from __future__ import annotations

import copy
import logging
import re
import sqlite3
import ssl
import struct
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence, Union
from urllib.parse import unquote, urlsplit

logger = logging.getLogger(__name__)

IDLE_SECONDS = 20  # free online databases go to sleep and drop the connection


REMEMBER_SECONDS = 30  # one read takes a second when the database is on another continent
_WRITES = re.compile(r"\s*(?:INSERT INTO|UPDATE|DELETE FROM)\s+(\w+)", re.IGNORECASE)


class DatabaseDown(RuntimeError):
    """The online database cannot be reached right now."""


class Database:
    def __init__(self, target: Union[str, Path]) -> None:
        self.target = str(target)
        self.postgres = self.target.startswith(("postgres://", "postgresql://"))
        self._lock = threading.RLock()
        self._conn: Any = None
        self._last_use = 0.0
        self._pending: list[Any] = []
        self._known: dict[str, dict[Any, tuple[float, Any]]] = {}  # table -> key -> when, value
        self._down: tuple[type[BaseException], ...] = ()
        if self.postgres:
            from pg8000 import dbapi

            self._down = (dbapi.InterfaceError, OSError, struct.error)

    def remember(self, table: str, key: Any, load: Callable[[], Any]) -> Any:
        """load(), or for an online database its result of up to 30 seconds ago. Every change to the table forgets it."""
        if not self.postgres:
            return load()
        with self._lock:  # no write can come between reading and remembering
            known = self._known.setdefault(table, {})
            if key in known and time.monotonic() - known[key][0] < REMEMBER_SECONDS:
                return copy.deepcopy(known[key][1])
            value = load()
            known = self._known.setdefault(table, {})
            if len(known) > 2000:
                known.clear()
            known[key] = (time.monotonic(), value)
            return copy.deepcopy(value)

    def setup(self, statements: Sequence[Any]) -> None:
        """CREATE statements, or (table, column, type) for a column added later. They run on first use."""
        with self._lock:
            self._pending += list(statements)
        if not self.postgres:
            with self.transaction():
                pass

    def _connect(self) -> Any:
        if not self.postgres:
            if self.target != ":memory:":
                Path(self.target).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.target, check_same_thread=False)
            conn.execute("PRAGMA secure_delete = ON")  # deleted health data is overwritten, not just unlinked
            return conn
        from pg8000 import dbapi

        url = urlsplit(self.target)
        # Health data never travels unencrypted, and the certificate is checked
        tls = None if url.hostname in ("localhost", "127.0.0.1") else ssl.create_default_context()
        try:
            return dbapi.connect(
                user=unquote(url.username or ""), password=unquote(url.password or "") or None, host=url.hostname,
                port=url.port or 5432, database=unquote(url.path.lstrip("/")) or None, ssl_context=tls, timeout=15,
            )
        except dbapi.DatabaseError as exc:  # wrong password, unknown database, too many connections
            raise dbapi.InterfaceError(type(exc).__name__) from None

    def _run(self, sql: str, values: Sequence[Any] = ()) -> Any:
        if not self.postgres:
            return self._conn.execute(sql, tuple(values))
        written = _WRITES.match(sql)
        if written:
            self._known.pop(written[1].lower(), None)
        clean = [v.replace("\x00", "") if isinstance(v, str) else v for v in values]  # Postgres refuses this character
        cursor = self._conn.cursor()
        cursor.execute(sql.replace("?", "%s"), clean)
        return cursor

    def _close(self) -> None:
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:
            pass
        self._conn = None

    def _ready(self) -> None:
        if self.postgres and self._conn is not None and time.monotonic() - self._last_use > IDLE_SECONDS:
            try:
                self._run("SELECT 1")
                self._conn.rollback()
            except Exception:  # any failure means: open a new connection
                self._close()
        if self._conn is None:
            self._conn = self._connect()
        if self._pending:
            for item in self._pending:
                if isinstance(item, tuple):
                    self._add_column(*item)
                else:
                    self._run(item.replace("{blob}", "BYTEA" if self.postgres else "BLOB")
                              .replace("{nocase}", "" if self.postgres else "COLLATE NOCASE"))
            self._conn.commit()
            self._pending = []

    def _add_column(self, table: str, column: str, kind: str) -> None:
        if self.postgres:
            self._run(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {kind}")
        elif column not in [row[1] for row in self._run(f"PRAGMA table_info({table})")]:
            self._run(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        """Everything inside is saved together, or not at all. Gives a function: run(sql, values)."""
        with self._lock:
            try:
                self._ready()
                yield self._run
                self._conn.commit()
            except self._down as exc:
                self._close()
                # The text of the error can contain the address of the database
                logger.warning("The online database did not answer: %s", type(exc).__name__)
                raise DatabaseDown("Saved data cannot be reached right now.") from None
            except BaseException as exc:
                # Class 57P: the server is shutting this connection down
                if self.postgres and exc.args and isinstance(exc.args[0], dict) and str(exc.args[0].get("C", "")).startswith("57P"):
                    self._close()
                    raise DatabaseDown("Saved data cannot be reached right now.") from None
                try:
                    if self._conn is not None:
                        self._conn.rollback()
                except self._down:
                    self._close()
                raise
            finally:
                self._last_use = time.monotonic()


def as_database(target: Union[str, Path, Database]) -> Database:
    return target if isinstance(target, Database) else Database(target)


def forget(run: Any, table: str, owner: str) -> int:
    """Delete everything of one person, including the family members kept under "owner/..."."""
    prefix = f"{owner}/"
    return run(f"DELETE FROM {table} WHERE owner = ? OR substr(owner, 1, ?) = ?", (owner, len(prefix), prefix)).rowcount
