"""Output-side guard: finds protected health information (PHI) and masks it.

Baseline is regex + cue words. Formats cover Pakistani identifiers (CNIC, mobile numbers)
and the identifiers Synthea puts in synthetic records (SSN, UUIDs, names with digit suffixes).
A token-classification (NER) model can be added in Phase 3 through `ner_model`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

# NER callback: text -> list of (start, end, label)
NERCallback = Callable[[str], list[tuple[int, int, str]]]

# Public helplines and toll-free numbers are not PHI and must not be masked.
_TOLL_FREE_PREFIX = re.compile(r"^(?:\+?1[-.\s]?)?\(?(?:800|888|877|866|855|844|833)\)?")

_NAME_WORD = r"[A-Z][a-z]+\d*"  # Synthea names carry digit suffixes, e.g. "Abe604 Kuhn96"

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("CNIC", re.compile(r"\b\d{5}-\d{7}-\d\b|\b\d{13}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("UUID", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)),
    ("PHONE", re.compile(r"(?:\+92|0092)[-\s]?3\d{2}[-\s]?\d{7}\b|\b03\d{2}[-\s]?\d{7}\b")),
    ("PHONE", re.compile(r"(?<![\w-])(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("MRN", re.compile(
        r"\b(?:MRN|medical\s+record\s+(?:number|no\.?|#)|patient\s+(?:id|no\.?|number)|hospital\s+(?:id|no\.?))\s*[:#]?\s*[A-Z0-9][A-Z0-9-]{3,}\b",
        re.IGNORECASE)),
    ("DATE", re.compile(
        r"\b(?:DOB|D\.O\.B\.?|date\s+of\s+birth|born\s+on|birth\s*date|admitted\s+on|discharged\s+on)\s*[:\-]?\s*"
        r"(?:\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{1,2}\s+[A-Z][a-z]+\s+\d{4}|[A-Z][a-z]+\s+\d{1,2},?\s+\d{4})",
        re.IGNORECASE)),
    ("ADDRESS", re.compile(
        r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Boulevard|Blvd|Court|Ct|Way|Block|Sector)\b\.?"
        r"(?:\s+(?:Apt|Suite|Unit)\s*\w+)?")),
    ("ADDRESS", re.compile(r"\b(?:House|H\.?\s*No\.?|Flat)\s*#?\s*\d+[\w/-]*,?\s+(?:Street|St|Block|Sector|Phase)\s*#?\s*\w+", re.IGNORECASE)),
    # Names: Synthea-style names with digit suffixes anywhere ...
    ("NAME", re.compile(r"\b[A-Z][a-z]+\d{1,4}(?:\s+[A-Z][a-z]+\d{1,4}){1,2}\b")),
    # ... and capitalised names after a cue word.
    ("NAME", re.compile(
        rf"(?:\b(?:[Pp]atient|[Mm]areez|[Nn]ame\s+is|[Nn]ame:)\s*:?\s+|\b(?:Mr|Mrs|Ms|Miss|Mst)\.?\s+)"
        rf"({_NAME_WORD}(?:\s+{_NAME_WORD}){{0,2}})")),
]

# Words that follow "patient" in ordinary medical prose and are not names.
_NOT_NAMES = {
    "Information", "Education", "Care", "Safety", "Support", "Guide", "Resources", "Handout", "Version",
    "Advocate", "Assistance", "Navigator", "Portal", "Rights", "Summary", "Instructions", "Health",
    "Recruitment", "Organisation", "Organization", "Page", "Pages", "Registry", "Registries", "Advocacy",
    "Network", "Foundation", "Association", "Society", "Group", "Program", "Programme", "Services",
    "Access", "Outcomes", "Experience", "Centered", "Centred", "Reported", "Protection", "Liaison",
}


@dataclass(slots=True)
class PHIFinding:
    label: str
    start: int
    end: int
    text: str

    def to_dict(self, reveal: bool = False) -> dict[str, object]:
        data: dict[str, object] = {"label": self.label, "start": self.start, "end": self.end}
        if reveal:
            data["text"] = self.text
        return data


_MIN_NER_CHARS = 3
# Lab values: "4.0-11.0", "250 150-400", "x10^9/L". The model takes them for ID numbers.
_RANGE = re.compile(r"(?<![\w.\-/])(\d{1,4}(?:\.\d+)?)\s?[-\u2013]\s?(\d{1,4}(?:\.\d+)?)(?![\w\-/]|\.\d)")
_POWER = re.compile(r"\bx\s?10\^?\d{0,2}(?:/\w+)?")
_NUMBER_LABELS = {"ID", "MRN", "PHONE", "CNIC", "DOB", "DATE"}


def _is_lab_value(text: str, start: int, end: int) -> bool:
    """True when nothing but lab numbers is left in the span. A range counts only from low to high."""
    left = max(0, start - 12)
    area = text[left:end + 12]
    keep = [True] * len(area)
    for match in _RANGE.finditer(area):
        if float(match.group(1)) < float(match.group(2)):
            keep[match.start():match.end()] = [False] * (match.end() - match.start())
    for match in _POWER.finditer(area):
        keep[match.start():match.end()] = [False] * (match.end() - match.start())
    if all(keep[start - left:end - left]):
        return False
    rest = "".join(c if k else " " for c, k in zip(area[start - left:end - left], keep[start - left:end - left]))
    return all(re.fullmatch(r"\d{1,3}(?:\.\d+)?|\W+", word) for word in rest.split())


class PHIGuard:
    """Detects and masks PHI spans."""

    def __init__(self, ner_model: Optional[NERCallback] = None, public_contacts: Iterable[str] = ()) -> None:
        self.ner_model = ner_model
        # Phone numbers, e-mails and street addresses published in the trusted KB (NIH helplines,
        # foundation offices). They are public directory data, not patient identifiers.
        self.public_contacts = {c.strip().lower() for c in public_contacts}

    def find(self, text: str, use_model: bool = True) -> list[PHIFinding]:
        """Find PHI spans. The NER model reads English only; pass use_model=False for Urdu / Roman Urdu text."""
        if not text:
            return []
        spans: list[PHIFinding] = []
        public: list[tuple[int, int]] = []  # helplines and published contacts: never masked, by rules or model
        for label, pattern in _PATTERNS:
            for match in pattern.finditer(text):
                start, end = match.span(match.lastindex or 0) if label == "NAME" and match.lastindex else match.span()
                value = text[start:end]
                if label == "PHONE" and _TOLL_FREE_PREFIX.match(value.strip()):
                    public.append((start, end))
                    continue
                if label == "NAME" and value.split()[0] in _NOT_NAMES:
                    continue
                if value.strip().lower() in self.public_contacts:
                    public.append((start, end))
                    continue
                spans.append(PHIFinding(label, start, end, value))

        if use_model and self.ner_model is not None:
            for start, end, label in self.ner_model(text):
                if any(start < e and s < end for s, e in public):
                    continue
                if sum(c.isalnum() for c in text[start:end]) < _MIN_NER_CHARS:
                    continue  # stray word pieces such as "1" or "30" identify nobody
                if label.upper() in _NUMBER_LABELS and _is_lab_value(text, start, end):
                    continue
                start, end = _whole_words(text, start, end)
                spans.append(PHIFinding(label.upper(), start, end, text[start:end]))

        return _merge_overlaps(spans)

    def mask(self, text: str, use_model: bool = True) -> tuple[str, list[PHIFinding]]:
        """Replace every PHI span with a [LABEL] placeholder."""
        findings = self.find(text, use_model=use_model)
        if not findings:
            return text, []
        pieces: list[str] = []
        cursor = 0
        for finding in findings:
            pieces.append(text[cursor:finding.start])
            pieces.append(f"[{finding.label}]")
            cursor = finding.end
        pieces.append(text[cursor:])
        return "".join(pieces), findings


def _whole_words(text: str, start: int, end: int) -> tuple[int, int]:
    """Grow a model span to full words: a half-masked name ("Us[NAME]") still leaks."""
    while text[start].isspace():
        start += 1
    while text[end - 1].isspace():
        end -= 1
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "-"):
        start -= 1
    while end < len(text) and text[end].isalnum():
        end += 1
    return start, end


def _merge_overlaps(spans: list[PHIFinding]) -> list[PHIFinding]:
    """Keep the longest span when two overlap; return spans sorted by position."""
    spans.sort(key=lambda s: (s.start, -(s.end - s.start)))
    merged: list[PHIFinding] = []
    for span in spans:
        if merged and span.start < merged[-1].end:
            if span.end > merged[-1].end:
                last = merged[-1]
                merged[-1] = PHIFinding(last.label, last.start, span.end, last.text)
            continue
        merged.append(span)
    return merged
