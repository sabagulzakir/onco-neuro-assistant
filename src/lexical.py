"""Keyword (BM25) search over the knowledge base, stored in a small SQLite FTS5 file.

Embeddings are good at meaning but can miss exact words such as drug names or rare syndromes.
SQLite ships with Python and searches on disk, so this adds no memory use.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9]+")
# Question words match almost every document and only add noise
_STOP = set(
    "a an the of in on for to and or is are was were be do does did what which who whom how why when where can could "
    "should would will may i you he she it they my your his her their me we us this that these those with from by as at "
    "have has had there about if not no any some tell explain please information".split()
)


class LexicalIndex:
    """BM25 index of (record_id, question, focus, answer)."""

    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5("
            "id UNINDEXED, qtype UNINDEXED, question, focus, answer, tokenize='porter unicode61')"
        )

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT count(*) FROM docs").fetchone()[0]

    def rebuild(self, rows: Iterable[tuple[str, str, str, str, str]]) -> int:
        """Replace the whole index. Rows are (id, qtype, question, focus, answer)."""
        with self._lock, self._db:
            self._db.execute("DELETE FROM docs")
            self._db.executemany("INSERT INTO docs VALUES (?,?,?,?,?)", rows)
        return self.count()

    def rebuild_from_store(self, store) -> int:
        def rows():
            for offset in range(0, store.count(), 2000):
                batch = store.collection.get(offset=offset, limit=2000, include=["metadatas"])
                for rec_id, meta in zip(batch["ids"], batch["metadatas"]):
                    meta = meta or {}
                    yield (rec_id, *(str(meta.get(k) or "") for k in ("qtype", "question", "focus", "answer")))

        return self.rebuild(rows())

    def search(self, query: str, top_k: int = 20, qtype: Optional[str] = None) -> list[str]:
        """Return record ids, best first."""
        words = [w for w in dict.fromkeys(_WORD.findall(query.lower())) if w not in _STOP and len(w) > 1][:24]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)
        sql = "SELECT id FROM docs WHERE docs MATCH ?"
        params: list[object] = [match]
        if qtype:
            sql += " AND qtype = ?"
            params.append(qtype.lower())
        # A match in the question or topic says more than one somewhere in a long answer
        sql += " ORDER BY bm25(docs, 0, 0, 4.0, 4.0, 1.0) LIMIT ?"
        params.append(top_k)
        with self._lock:
            return [row[0] for row in self._db.execute(sql, params)]


def open_synced_index(path: Path | str, store) -> LexicalIndex:
    """Open the index and rebuild it when it does not match the vector store."""
    index = LexicalIndex(path)
    if index.count() != store.count():
        logger.info("Building the keyword index for %d documents", store.count())
        index.rebuild_from_store(store)
    return index
