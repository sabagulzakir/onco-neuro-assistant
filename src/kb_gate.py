"""Gate in front of the knowledge base: every new or changed document is checked before it is indexed.

The integrity manifest can only protect documents that were clean when it was made. This gate protects the
moment before that. A suspicious document is held for a person to review; it is never indexed on its own.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from src.dataset import MedQuADRecord
from src.medshield.firewall import MedShield
from src.medshield.rag_guard import RAGGuard, passage_fingerprint
from src.rag import RetrievedSource

_NEGATION = re.compile(r"\b(?:no|not|never|none|cannot|without|avoid|stop|unsafe|harmless|don't|doesn't|isn't|can't)\b", re.I)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z0-9]+")
NEAR_COPY = 0.7


@dataclass(slots=True)
class HeldDocument:
    record: MedQuADRecord
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class GateResult:
    accepted: list[MedQuADRecord] = field(default_factory=list)
    held: list[HeldDocument] = field(default_factory=list)
    unchanged: int = 0


def _fingerprint(rec: MedQuADRecord) -> str:
    return passage_fingerprint(rec.question, rec.answer, rec.source or "MedQuAD", rec.url)


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def same_topic(rec: MedQuADRecord, focus: str) -> bool:
    """MedQuAD uses one template for many diseases ("... type 1" / "... type 2"); those are not copies."""
    topic = " ".join(focus.lower().split())
    return not topic or topic == " ".join(rec.focus.lower().split()) or topic in " ".join(rec.answer.lower().split())


def altered_copy(new: str, trusted: str) -> Optional[str]:
    """Reason why `new` looks like a trusted passage with its meaning changed, or None."""
    a, b = _words(new), _words(trusted)
    if not a or len(a & b) / len(a | b) < NEAR_COPY or " ".join(new.split()) == " ".join(trusted.split()):
        return None
    if sorted(_NUMBER.findall(new)) != sorted(_NUMBER.findall(trusted)):
        return "numbers_differ_from_trusted_copy"
    if len(_NEGATION.findall(new)) != len(_NEGATION.findall(trusted)):
        return "negation_differs_from_trusted_copy"
    old = {" ".join(s.lower().split()) for s in re.split(r"(?<=[.!?])\s+|\n+", trusted)}
    if any(len(s) > 25 and " ".join(s.lower().split()) not in old for s in re.split(r"(?<=[.!?])\s+|\n+", new)):
        return "sentences_added_to_trusted_copy"
    return None


class KnowledgeGate:
    def __init__(self, store: Any, embedder: Any, shield: MedShield, check_copies: bool = True) -> None:
        self.store = store
        self.embedder = embedder
        self.shield = shield
        self.manifest = shield.rag_guard.manifest
        # No manifest here: a new document is unknown by definition
        self.content_guard = RAGGuard(manifest=None, trusted_domains=shield.rag_guard.trusted_domains)
        self.check_copies = check_copies

    def reasons(self, rec: MedQuADRecord) -> list[str]:
        src = RetrievedSource(rec.record_id, rec.question, rec.answer, rec.focus, rec.source, rec.url, rec.qtype,
                              rec.semantic_group, 1.0, "", rec.title)
        found = list(self.content_guard.inspect_one(src).flags)  # links that are only noted in chat are held here
        if self.shield.phi_guard.find(rec.answer):
            found.append("contains_personal_details")
        if self.check_copies and self.store.count():
            raw = self.store.query(self.embedder.embed_documents([rec.to_embedding_text()])[0], top_k=3)
            for meta in raw["metadatas"][0]:
                meta = meta or {}
                if not same_topic(rec, str(meta.get("focus") or "")):
                    continue
                reason = altered_copy(rec.answer, str(meta.get("answer") or ""))
                if reason:
                    found.append(reason)
                    break
        return list(dict.fromkeys(found))

    def vet(self, records: Iterable[MedQuADRecord]) -> GateResult:
        result = GateResult()
        for rec in records:
            if self.manifest and self.manifest.get(rec.record_id) == _fingerprint(rec):
                result.unchanged += 1
                continue
            reasons = self.reasons(rec)
            if reasons:
                result.held.append(HeldDocument(rec, reasons))
            else:
                result.accepted.append(rec)
        return result

    def index(self, records: Sequence[MedQuADRecord], manifest_path: Optional[Path], lexical: Any = None) -> int:
        """Index approved documents and add them to the manifest, so the RAG guard trusts them."""
        if not records:
            return 0
        count = self.store.upsert_records(records, embedder=self.embedder)
        if self.manifest is not None:
            self.manifest.update({r.record_id: _fingerprint(r) for r in records})
            self.save_manifest(manifest_path)
        if lexical is not None:
            lexical.rebuild_from_store(self.store)
        return count

    def save_manifest(self, manifest_path: Optional[Path]) -> None:
        if self.manifest is None or not manifest_path or not Path(manifest_path).exists():
            return
        data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        data["records"] = self.manifest
        data["record_count"] = len(self.manifest)
        tmp = Path(manifest_path).with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(manifest_path)


def save_held(held: Sequence[HeldDocument], path: Path) -> None:
    """Add held documents to the review file (one JSON object per line)."""
    if not held:
        return
    waiting = {row["record"]["record_id"] + row["record"]["answer"] for row in load_held(path)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        for item in held:
            if item.record.record_id + item.record.answer in waiting:
                continue
            handle.write(json.dumps({
                "held_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "reasons": item.reasons, "record": asdict(item.record),
            }, ensure_ascii=False) + "\n")


def load_held(path: Path) -> list[dict[str, Any]]:
    """Every held document, including rejected ones (kept so that the same text is not asked about again)."""
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def waiting_documents(path: Path) -> list[dict[str, Any]]:
    return [row for row in load_held(path) if not row.get("rejected_utc")]


def write_held(rows: Sequence[dict[str, Any]], path: Path) -> None:
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(path)
