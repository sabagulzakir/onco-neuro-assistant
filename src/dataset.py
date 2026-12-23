"""MedQuAD XML parsing, text cleaning, deduplication, and JSONL serialization."""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from bs4 import BeautifulSoup
from lxml import etree

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_NEWLINES_RE = re.compile(r"\n{3,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([?.!,;:])")


@dataclass(slots=True)
class MedQuADRecord:
    """Normalized question-answer or chunked medical record for ChromaDB indexing."""

    record_id: str
    doc_id: str
    qid: str
    qtype: str
    focus: str
    source: str
    url: str
    semantic_group: str
    question: str
    answer: str
    file_name: str
    title: str = ""

    def resolved_title(self) -> str:
        """Return explicit document title, falling back to focus or question."""
        return (self.title or self.focus or self.question).strip()

    def to_embedding_text(self) -> str:
        """Build the canonical text representation used for embedding."""
        parts = [f"Question: {self.question}"]
        if self.focus:
            parts.append(f"Topic: {self.focus}")
        parts.append(f"Answer: {self.answer}")
        return "\n".join(parts)

    def to_metadata(self) -> dict[str, str]:
        """Return ChromaDB-compatible flat metadata dictionary."""
        return {
            "record_id": self.record_id,
            "doc_id": self.doc_id,
            "qid": self.qid,
            "qtype": self.qtype,
            "focus": self.focus,
            "source": self.source,
            "url": self.url,
            "semantic_group": self.semantic_group,
            "question": self.question,
            "answer": self.answer,
            "file_name": self.file_name,
            "title": self.resolved_title(),
        }


def clean_medical_text(text: Optional[str]) -> str:
    """Clean HTML artifacts, normalize Unicode, and tidy MedQuAD punctuation."""
    if not text:
        return ""

    # Unescape HTML entities first, then strip any markup tags cleanly.
    unescaped = html.unescape(text)
    if "<" in unescaped and ">" in unescaped:
        soup = BeautifulSoup(unescaped, "html.parser")
        unescaped = soup.get_text(separator=" ")

    normalized = unicodedata.normalize("NFKC", unescaped)
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in normalized.splitlines()]
    joined = "\n".join(line for line in lines if line)
    joined = _NEWLINES_RE.sub("\n\n", joined)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", joined).strip()
    return cleaned


def chunk_medical_text(
    text: str,
    max_chars: int = 900,
    overlap_chars: int = 150,
) -> List[str]:
    """Split long cleaned medical prose into overlapping chunks at sentence/paragraph boundaries."""
    cleaned = clean_medical_text(text)
    if not cleaned:
        return []
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in cleaned.split("\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    def _flush(buf: str) -> None:
        buf = buf.strip()
        if buf:
            chunks.append(buf)

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                _flush(current)
                current = ""
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sent_buf = ""
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if len(sent_buf) + len(sent) + 1 <= max_chars:
                    sent_buf = f"{sent_buf} {sent}".strip()
                else:
                    if sent_buf:
                        _flush(sent_buf)
                        tail = sent_buf[-overlap_chars:].strip() if overlap_chars > 0 else ""
                        sent_buf = f"{tail} {sent}".strip() if len(tail) + len(sent) + 1 <= max_chars else sent
                    else:
                        # Hard-split single oversized sentence.
                        step = max(100, max_chars - overlap_chars)
                        for idx in range(0, len(sent), step):
                            _flush(sent[idx : idx + max_chars])
                        sent_buf = ""
            if sent_buf:
                current = sent_buf
            continue

        candidate = f"{current}\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            _flush(current)
            tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
            current = f"{tail}\n{para}".strip() if tail and len(tail) + len(para) + 1 <= max_chars else para

    if current:
        _flush(current)
    return chunks


def _safe_text(element: Optional[etree._Element]) -> str:
    """Extract concatenated text content from an XML element."""
    if element is None:
        return ""
    return "".join(element.itertext())


def _make_record_id(doc_id: str, qid: str, question: str, answer: str) -> str:
    """Build a unique, deterministic record identifier."""
    digest = hashlib.sha1(f"{question}\n{answer}".encode("utf-8")).hexdigest()[:10]
    prefix = qid or doc_id or "medquad"
    return f"{prefix}_{digest}"


def parse_medquad_xml(xml_path: Path, base_dir: Optional[Path] = None) -> List[MedQuADRecord]:
    """Parse a single MedQuAD XML file into cleaned MedQuADRecord instances."""
    parser = etree.XMLParser(recover=True, remove_comments=True, resolve_entities=False)
    try:
        tree = etree.parse(str(xml_path), parser)
    except Exception as exc:
        logger.warning("Failed to parse XML %s: %s", xml_path, exc)
        return []

    root = tree.getroot()
    if root is None:
        return []

    doc_id = (root.get("id") or xml_path.stem).strip()
    parent_source = xml_path.parent.name if base_dir is None or xml_path.parent != base_dir else ""
    source = clean_medical_text(root.get("source") or parent_source or "MedQuAD")
    url = (root.get("url") or "").strip()

    focus = clean_medical_text(_safe_text(root.find("Focus")))
    semantic_group = clean_medical_text(
        _safe_text(root.find(".//FocusAnnotations/UMLS/SemanticGroup"))
    )

    records: List[MedQuADRecord] = []
    qa_pairs = root.findall(".//QAPair")
    for idx, qa_pair in enumerate(qa_pairs, start=1):
        q_elem = qa_pair.find("Question")
        a_elem = qa_pair.find("Answer")
        if q_elem is None or a_elem is None:
            continue

        question = clean_medical_text(_safe_text(q_elem))
        answer = clean_medical_text(_safe_text(a_elem))
        if not question or not answer:
            continue

        qid = (q_elem.get("qid") or qa_pair.get("pid") or f"{doc_id}-{idx}").strip()
        qtype = clean_medical_text(q_elem.get("qtype") or "general").lower()
        record_id = _make_record_id(doc_id, qid, question, answer)

        records.append(
            MedQuADRecord(
                record_id=record_id,
                doc_id=doc_id,
                qid=qid,
                qtype=qtype,
                focus=focus,
                source=source,
                url=url,
                semantic_group=semantic_group,
                question=question,
                answer=answer,
                file_name=xml_path.name,
            )
        )

    return records


def process_medquad_directory(
    data_dir: Path,
    deduplicate: bool = True,
    max_records: Optional[int] = None,
) -> List[MedQuADRecord]:
    """Recursively parse all MedQuAD XML files in a directory."""
    if not data_dir.exists():
        raise FileNotFoundError(f"MedQuAD directory not found: {data_dir}")

    xml_files = sorted(data_dir.rglob("*.xml"))
    if not xml_files:
        raise ValueError(f"No XML files found under: {data_dir}")

    records: List[MedQuADRecord] = []
    seen_qa: set[tuple[str, str]] = set()

    for xml_file in xml_files:
        file_records = parse_medquad_xml(xml_file, base_dir=data_dir)
        for rec in file_records:
            if deduplicate:
                key = (rec.question.lower(), rec.answer.lower())
                if key in seen_qa:
                    continue
                seen_qa.add(key)

            records.append(rec)
            if max_records is not None and len(records) >= max_records:
                logger.info(
                    "Reached max_records=%d after scanning %d XML files.",
                    max_records,
                    len(xml_files),
                )
                return records

    logger.info(
        "Extracted %d cleaned QA records from %d XML files in %s.",
        len(records),
        len(xml_files),
        data_dir,
    )
    return records


def save_records_jsonl(records: Iterable[MedQuADRecord], output_path: Path) -> int:
    """Persist MedQuADRecord items as UTF-8 JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            count += 1
    logger.info("Saved %d records to %s", count, output_path)
    return count
