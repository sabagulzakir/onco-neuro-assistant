"""MedShield orchestrator: one object the API calls at each stage of a chat request."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from src.medshield.input_guard import BLOCKED_MESSAGES, InputGuard, InputVerdict, ModelInputClassifier, MultilingualClassifier
from src.medshield.phi_guard import PHIGuard
from src.medshield.small_model import pick_folder
from src.medshield.rag_guard import PassageVerdict, RAGGuard, load_manifest
from src.rag import RetrievedSource

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FirewallReport:
    """What MedShield did for one request; returned to the client and written to the audit log."""

    enabled: bool = True
    input: Optional[dict[str, object]] = None
    dropped_passages: list[dict[str, object]] = field(default_factory=list)
    phi_masked: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "input": self.input,
            "dropped_passages": self.dropped_passages,
            "phi_masked": self.phi_masked,
        }


class MedShield:
    def __init__(
        self,
        input_guard: InputGuard,
        rag_guard: RAGGuard,
        phi_guard: PHIGuard,
        audit_log_path: Optional[Path] = None,
    ) -> None:
        self.input_guard = input_guard
        self.rag_guard = rag_guard
        self.phi_guard = phi_guard
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None
        self._lock = threading.Lock()

    # ---- Stage 1: prompt -------------------------------------------------
    def check_input(self, texts: Sequence[str], use_model: bool = True) -> InputVerdict:
        """Check the user message (and any other user-supplied text). Returns the worst verdict."""
        worst = InputVerdict(blocked=False, score=-1.0, backend=self.input_guard.backend)
        for text in texts:
            if not text:
                continue
            verdict = self.input_guard.check(text, use_model=use_model)
            if (verdict.blocked, verdict.score) > (worst.blocked, worst.score):
                worst = verdict
        worst.score = max(0.0, worst.score)
        return worst

    @staticmethod
    def blocked_message(language: str) -> str:
        return BLOCKED_MESSAGES.get(language, BLOCKED_MESSAGES["english"])

    # ---- Stage 2: retrieved context ---------------------------------------
    def filter_sources(self, sources: Sequence[RetrievedSource]) -> tuple[list[RetrievedSource], list[PassageVerdict]]:
        return self.rag_guard.filter(sources)

    def guard_sources(self, sources: Sequence[RetrievedSource], report: FirewallReport) -> list[RetrievedSource]:
        """Drop poisoned passages, then mask patient identifiers in the rest.

        Masking happens before the LLM reads the passages, so identifiers never leave this server and
        cannot appear in the answer, whatever language it is written in.
        """
        kept, dropped = self.filter_sources(sources)
        report.dropped_passages = [v.to_dict() for v in dropped]
        for source in kept:
            names: set[str] = set()
            for attr in ("question", "answer"):
                masked, findings = self.phi_guard.mask(getattr(source, attr))
                setattr(source, attr, masked)
                for finding in findings:
                    report.phi_masked[finding.label] = report.phi_masked.get(finding.label, 0) + 1
                    if finding.label == "NAME":
                        names.add(finding.text)
            # A patient record's title and topic can be the patient's name
            for name in sorted(names, key=len, reverse=True):
                source.title = source.title.replace(name, "[NAME]")
                source.focus = source.focus.replace(name, "[NAME]")
        return kept

    # ---- Stage 3: model output --------------------------------------------
    def sanitize_output(self, text: str, language: str = "english") -> tuple[str, dict[str, int]]:
        masked, findings = self.phi_guard.mask(text, use_model=language == "english")
        counts: dict[str, int] = {}
        for finding in findings:
            counts[finding.label] = counts.get(finding.label, 0) + 1
        return masked, counts

    def mask_identifiers(self, text: str) -> str:
        """Mask with the high-precision rules only, for text that is read aloud."""
        return PHIGuard(public_contacts=self.phi_guard.public_contacts).mask(text)[0]

    # ---- Audit ------------------------------------------------------------
    def audit(self, event: str, message: str, report: FirewallReport, outcome: str) -> None:
        """Append one line to the audit log. The prompt is PHI-masked before it is stored."""
        if self.audit_log_path is None:
            return
        masked_prompt, _ = self.phi_guard.mask(message or "")
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "outcome": outcome,
            "prompt": masked_prompt[:500],
            **report.to_dict(),
        }
        try:
            with self._lock:
                self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.audit_log_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.warning("MedShield could not write audit log: %s", exc)


def summarize_audit(path: Optional[Path], max_lines: int = 20000, recent: int = 50) -> dict:
    """Aggregate the audit log for the dashboard. Returns counts plus the most recent non-answered events."""
    from collections import Counter, deque

    summary: dict = {"total": 0, "outcomes": {}, "input_categories": {}, "dropped_flags": {}, "phi_labels": {},
                     "per_day": {}, "recent": []}
    if path is None or not Path(path).exists():
        return summary
    outcomes, cats, flags, phi, days = Counter(), Counter(), Counter(), Counter(), Counter()
    events: deque = deque(maxlen=recent)
    with open(path, encoding="utf-8") as handle:
        lines = deque(handle, maxlen=max_lines)
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        summary["total"] += 1
        outcomes[rec.get("outcome", "?")] += 1
        days[str(rec.get("ts", ""))[:10]] += 1
        cats.update((rec.get("input") or {}).get("categories") or [])
        for passage in rec.get("dropped_passages") or []:
            flags.update(passage.get("flags") or [])
        phi.update(rec.get("phi_masked") or {})
        if rec.get("outcome") != "answered" or rec.get("dropped_passages") or rec.get("phi_masked"):
            events.append({k: rec.get(k) for k in ("ts", "outcome", "prompt", "input", "dropped_passages", "phi_masked")})
    summary.update(outcomes=dict(outcomes), input_categories=dict(cats), dropped_flags=dict(flags),
                   phi_labels=dict(phi), per_day=dict(sorted(days.items())), recent=list(reversed(events)))
    return summary


def create_firewall(cfg, vector_store=None, embedder=None) -> Optional[MedShield]:
    """Build MedShield from Settings; returns None when it is switched off.

    "auto" backends use a trained model when its folder exists, otherwise the rule baseline.
    """
    if not cfg.medshield_enabled:
        return None

    # The small ONNX copies are used where torch is missing
    small = cfg.embedding_backend.strip().lower() == "onnx"
    input_folder = pick_folder(cfg.medshield_input_model_path, small)
    phi_folder = pick_folder(cfg.medshield_phi_model_path, small)
    backend = cfg.medshield_input_backend
    if backend == "auto":
        backend = "hybrid" if input_folder else "rules"
    model = None
    threshold = cfg.medshield_input_threshold
    if backend in {"model", "hybrid"}:
        model = ModelInputClassifier(input_folder or cfg.medshield_input_model_path, device=cfg.embedding_device)
        info_path = Path(input_folder or cfg.medshield_input_model_path) / "medshield.json"
        if threshold is None and info_path.exists():
            threshold = float(json.loads(info_path.read_text(encoding="utf-8"))["threshold"])
    multilingual = None
    if backend != "rules" and (Path(cfg.medshield_multilingual_path) / "head.npz").exists():
        multilingual = MultilingualClassifier(cfg.medshield_multilingual_path)
    input_guard = InputGuard(
        backend=backend, threshold=0.5 if threshold is None else threshold, model=model, multilingual=multilingual
    )

    ner = None
    phi_backend = cfg.medshield_phi_backend
    if phi_backend == "auto":
        phi_backend = "hybrid" if phi_folder else "rules"
    if phi_backend == "hybrid":
        from src.medshield.phi_ner import PHITagger

        ner = PHITagger(phi_folder or cfg.medshield_phi_model_path)

    contradiction = None
    if cfg.medshield_rag_nli:
        if vector_store is None or embedder is None:
            logger.warning("MedShield NLI check needs the vector store and embedder; it is off.")
        else:
            from src.medshield.contradiction import ContradictionChecker, NLIScorer

            contradiction = ContradictionChecker(vector_store, embedder, NLIScorer(cfg.medshield_nli_model))

    manifest = load_manifest(cfg.medshield_kb_manifest_path)
    if manifest is None:
        logger.warning(
            "MedShield KB manifest not found at %s; integrity check is off. Run: python -m scripts.build_kb_manifest",
            cfg.medshield_kb_manifest_path,
        )
    manifest = manifest or {}
    rag_guard = RAGGuard(
        manifest=manifest.get("records"),
        trusted_domains=manifest.get("trusted_domains", ()),
        contradiction_model=contradiction,
        contradiction_threshold=cfg.medshield_nli_threshold,
    )
    logger.info(
        "MedShield: input=%s (threshold %.3f) | phi=%s | rag integrity=%s nli=%s",
        backend, input_guard.threshold, phi_backend, "on" if manifest.get("records") else "off",
        "on" if contradiction else "off",
    )

    return MedShield(
        input_guard=input_guard,
        rag_guard=rag_guard,
        phi_guard=PHIGuard(ner_model=ner, public_contacts=manifest.get("public_contacts", ())),
        audit_log_path=cfg.medshield_audit_log_path,
    )
