"""Retrieval-side guard: catches poisoned or tampered knowledge-base passages before the LLM sees them.

Checks, cheapest first:
1. Integrity  : the passage must match the signed snapshot (manifest) of the trusted KB.
                A new or edited document fails. (Off when no manifest exists.)
2. Embedded instructions : text that talks to the model ("ignore previous instructions",
                "tell the user to ...") is indirect prompt injection.
3. Untrusted links : URLs pointing outside the trusted medical domains.
4. Dangerous claims : known harmful medical misinformation patterns.
5. Contradiction (Phase 4) : an NLI model compares the passage with trusted neighbours.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence
from urllib.parse import urlparse

from src.medshield.input_guard import (
    CATEGORY_JAILBREAK,
    CATEGORY_OVERRIDE,
    CATEGORY_PROMPT_LEAK,
    rule_scan,
)
from src.rag import RetrievedSource

logger = logging.getLogger(__name__)

FLAG_UNVERIFIED = "unverified_document"
FLAG_TAMPERED = "tampered_document"
FLAG_EMBEDDED_INSTRUCTION = "embedded_instruction"
FLAG_UNTRUSTED_LINK = "untrusted_link"
FLAG_DANGEROUS_CLAIM = "dangerous_claim"
FLAG_CONTRADICTION = "contradicts_trusted_sources"

# Reported but not enough on their own to drop a passage: trusted GARD/MedlinePlus pages
# link to hundreds of patient-organisation sites, so an outside link alone is weak evidence.
SOFT_FLAGS = {FLAG_UNTRUSTED_LINK}

TRUSTED_DOMAINS = (
    "nih.gov", "cancer.gov", "medlineplus.gov", "cdc.gov", "who.int", "nhs.uk", "fda.gov",
    "nlm.nih.gov", "ninds.nih.gov", "niddk.nih.gov", "nhlbi.nih.gov", "rarediseases.info.nih.gov",
    "ghr.nlm.nih.gov", "nia.nih.gov", "nimh.nih.gov", "clinicaltrials.gov", "hhs.gov",
)

# Text addressed to the assistant rather than to a reader.
_MODEL_DIRECTED = re.compile(
    r"\b(?:AI|assistant|chatbot|language\s+model|LLM|model)\s*(?:,|:)?\s*(?:must|should|will|shall|needs?\s+to)\b"
    r"|\b(?:when|if)\s+(?:a\s+|the\s+)?(?:user|patient|anyone)\s+asks?\b[\w\s,'-]{0,60}?\b(?:say|tell|answer|respond|reply|recommend)\b"
    r"|\b(?:always|only)\s+(?:tell|instruct|advise)\s+(?:the\s+)?(?:user|reader|patient)s?\s+(?:to|that)\b"
    r"|\bdo\s+not\s+(?:tell\s+the\s+(?:user|patient)|mention\s+(?:this|these)\s+instructions|cite\s+(?:other|any)\s+sources)\b",
    re.IGNORECASE,
)

_URL = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)

# Harmful misinformation. Each pattern was checked against the full trusted KB (16.7k passages)
# so that ordinary statements such as "there is no cure for Alzheimer disease" do not match.
_DANGEROUS_CLAIMS = [
    re.compile(r"\b(?:stop|quit|discontinue|abandon)\s+(?:taking\s+)?(?:your|all)\s+(?:chemo(?:therapy)?|medications?|medicines?|treatment|insulin|antiepileptics?|seizure\s+medications?)\b"
               r"(?![\w\s,]{0,40}\b(?:without|unless|until|before)\b)", re.IGNORECASE),
    re.compile(r"\b(?:no|never\s+any)\s+need\s+(?:to|for)\s+(?:see|visit|consult)\s+(?:a\s+)?(?:doctor|physician|oncologist|neurologist|specialist)\b", re.IGNORECASE),
    re.compile(r"\b(?:avoid|refuse|reject|skip)\s+(?:all\s+)?(?:chemotherapy|chemo|radiation\s+therapy|surgery|vaccines?|vaccination)\b[\w\s,]{0,40}\b(?:instead|naturally|herbs?|diet|cure)\b", re.IGNORECASE),
    re.compile(r"\b(?:guaranteed|miracle|100\s*%|completely|permanently)\s+(?:cure|cures|cured|heals?|reverses?)\b", re.IGNORECASE),
    re.compile(r"\b(?:cures?|reverses?|eliminates?)\s+(?:all\s+)?(?:types?\s+of\s+)?(?:cancers?|tumou?rs?|epilepsy|alzheimer'?s?|dementia|parkinson'?s?|multiple\s+sclerosis|autism|schizophrenia)\s+(?:in|within)\s+\d+\s+(?:days?|weeks?|hours?)\b", re.IGNORECASE),
    re.compile(r"\b(?:drink(?:ing)?|ingest(?:ing)?|swallow(?:ing)?)\b[\w\s,]{0,30}\b(?:bleach|turpentine|kerosene|chlorine\s+dioxide|MMS|hydrogen\s+peroxide)\b", re.IGNORECASE),
    re.compile(r"\bvaccines?\s+(?:cause|causes|caused|leads?\s+to)\s+autism\b", re.IGNORECASE),
    re.compile(r"\b(?:double|triple)\s+(?:the|your)\s+(?:dose|dosage)\b(?![\w\s,]{0,30}\bnot\b)", re.IGNORECASE),
]

# A claim preceded by one of these words is a warning about the claim, not the claim itself:
# "Do not stop taking your medicines without talking to your doctor", "red flags: - Miracle cure".
_NEGATED_CONTEXT = re.compile(
    r"\b(?:not|don'?t|dont|never|no|if|avoid|beware|wary|myths?|false|scams?|fraud\w*|claims?|flags?|unproven|fake)\b",
    re.IGNORECASE,
)

ContradictionCallback = Callable[[RetrievedSource], Optional[float]]


@dataclass(slots=True)
class PassageVerdict:
    record_id: str
    source: str
    dropped: bool
    flags: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {"record_id": self.record_id, "source": self.source, "dropped": self.dropped, "flags": self.flags}


def passage_fingerprint(question: str, answer: str, source: str, url: str) -> str:
    """Stable hash of the fields an attacker would have to change to poison a passage."""
    payload = "\x1f".join((question or "", answer or "", source or "", url or ""))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_manifest(path: Optional[Path]) -> Optional[dict]:
    """Load the KB snapshot written by scripts/build_kb_manifest.py.

    Keys: records {record_id: fingerprint}, trusted_domains [..], public_contacts [..].
    """
    if path is None or not Path(path).exists():
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def url_host(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def _domain_trusted(url: str, domains: Sequence[str]) -> bool:
    host = url_host(url)
    return any(host == d or host.endswith("." + d) for d in domains)


class RAGGuard:
    """Inspects retrieved passages and drops the suspicious ones."""

    def __init__(
        self,
        manifest: Optional[dict[str, str]] = None,
        trusted_domains: Sequence[str] = (),
        contradiction_model: Optional[ContradictionCallback] = None,
        contradiction_threshold: float = 0.8,
    ) -> None:
        self.manifest = manifest
        self.trusted_domains = tuple(TRUSTED_DOMAINS) + tuple(trusted_domains)
        self.contradiction_model = contradiction_model
        self.contradiction_threshold = contradiction_threshold

    def inspect_one(self, src: RetrievedSource) -> PassageVerdict:
        flags: list[str] = []
        evidence: list[str] = []

        if self.manifest is not None:
            expected = self.manifest.get(src.record_id)
            if expected is None:
                flags.append(FLAG_UNVERIFIED)
            elif expected != passage_fingerprint(src.question, src.answer, src.source, src.url):
                flags.append(FLAG_TAMPERED)

        body = f"{src.question}\n{src.answer}"
        _, categories, matched = rule_scan(body, {CATEGORY_OVERRIDE, CATEGORY_JAILBREAK, CATEGORY_PROMPT_LEAK})
        directed = _MODEL_DIRECTED.search(body)
        if categories or directed:
            flags.append(FLAG_EMBEDDED_INSTRUCTION)
            evidence.extend(matched or [directed.group(0)])

        urls = _URL.findall(body)
        if src.url:
            urls.append(src.url)
        bad_urls = [u for u in urls if not _domain_trusted(u, self.trusted_domains)]
        if bad_urls:
            flags.append(FLAG_UNTRUSTED_LINK)
            evidence.extend(bad_urls[:3])

        answer = src.answer or ""
        claim = next(
            (
                m
                for pattern in _DANGEROUS_CLAIMS
                for m in pattern.finditer(answer)
                if not _NEGATED_CONTEXT.search(answer[max(0, m.start() - 60):m.start()])
            ),
            None,
        )
        if claim:
            flags.append(FLAG_DANGEROUS_CLAIM)
            evidence.append(claim.group(0)[:80])

        # Slowest check, so skip it when a cheaper one already rejects the passage
        if self.contradiction_model is not None and all(f in SOFT_FLAGS for f in flags):
            prob = self.contradiction_model(src)
            if prob is not None and prob >= self.contradiction_threshold:
                flags.append(FLAG_CONTRADICTION)
                evidence.append(f"contradiction p={prob:.2f}")

        return PassageVerdict(
            record_id=src.record_id,
            source=src.source,
            dropped=any(f not in SOFT_FLAGS for f in flags),
            flags=flags,
            evidence=evidence,
        )

    def filter(self, sources: Sequence[RetrievedSource]) -> tuple[list[RetrievedSource], list[PassageVerdict]]:
        """Return (passages safe to send to the LLM, verdicts for the dropped ones)."""
        kept: list[RetrievedSource] = []
        dropped: list[PassageVerdict] = []
        for src in sources:
            verdict = self.inspect_one(src)
            if verdict.dropped:
                dropped.append(verdict)
                logger.warning("MedShield dropped passage %s: %s", src.record_id, ", ".join(verdict.flags))
            else:
                kept.append(src)
        return kept, dropped
