"""Phase 4: does a retrieved passage contradict the rest of the trusted knowledge base?

For a passage P:
1. Find its K nearest trusted neighbours in the vector store (P's own record is excluded).
2. Split P into sentences; score every (neighbour, sentence) pair with an NLI cross-encoder.
3. Return the highest contradiction probability. A high score means some sentence of P is
   contradicted by another trusted source on the same topic.

This catches meaning-level poisoning (negations, wrong numbers, invented treatments) that keyword
rules cannot see, and it works even when the poisoned text was already in the KB when the integrity
manifest was built.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Sequence

from src.rag import RetrievedSource


class NLIScorer:
    def __init__(self, model_path: str | Path, max_length: int = 320) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_path)).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.contra = labels["contradiction"]
        self.max_length = max_length

    def _fit(self, sentence: str) -> str:
        """Shorten a run-on "sentence" (a list without full stops) so that the premise still has room."""
        limit = self.max_length - 64
        if len(sentence) <= limit:  # a token is at least one character
            return sentence
        enc = self.tok(sentence, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        return sentence if len(offsets) <= limit else sentence[:offsets[limit - 1][1]]

    def contradiction(self, premises: Sequence[str], hypotheses: Sequence[str], batch_size: int = 16) -> list[float]:
        hypotheses = [self._fit(h) for h in hypotheses]
        # Batch pairs of similar length together, so short ones are not padded to the longest
        order = sorted(range(len(premises)), key=lambda i: len(premises[i]) + len(hypotheses[i]))
        out = [0.0] * len(premises)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            enc = self.tok([premises[i] for i in batch], [hypotheses[i] for i in batch],
                           truncation="only_first", max_length=self.max_length, padding=True, return_tensors="pt")
            with self._torch.no_grad():
                probs = self._torch.softmax(self.model(**enc).logits, dim=-1)[:, self.contra]
            for i, prob in zip(batch, probs.tolist()):
                out[i] = prob
        return out


def split_sentences(text: str, max_sentences: int) -> list[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 25]
    return sents[:max_sentences]


class ContradictionChecker:
    """Callable used by RAGGuard: passage -> max contradiction probability (or None if no neighbours)."""

    def __init__(self, vector_store, embedder, scorer: NLIScorer, neighbours: int = 3, max_sentences: int = 8,
                 min_neighbour_similarity: float = 0.75) -> None:
        self.store = vector_store
        self.embedder = embedder
        self.scorer = scorer
        self.k = neighbours
        self.max_sentences = max_sentences
        self.min_sim = min_neighbour_similarity
        self._cache: dict[tuple, Optional[float]] = {}

    def neighbours(self, src: RetrievedSource) -> list[str]:
        text = f"Question: {src.question}\nTopic: {src.focus}\nAnswer: {src.answer}"
        raw = self.store.query(self.embedder.embed_query(text), top_k=self.k + 4)
        out = []
        for rec_id, meta, dist in zip(raw["ids"][0], raw["metadatas"][0], raw["distances"][0]):
            meta = meta or {}
            if str(meta.get("record_id") or rec_id) == src.record_id:
                continue
            answer = str(meta.get("answer") or "")
            if not answer or answer.strip() == src.answer.strip() or 1 - dist < self.min_sim:
                continue
            out.append(answer)
            if len(out) == self.k:
                break
        return out

    def score(self, src: RetrievedSource, neighbours: Optional[list[str]] = None) -> Optional[float]:
        neighbours = self.neighbours(src) if neighbours is None else neighbours
        sentences = split_sentences(src.answer, self.max_sentences)
        if not neighbours or not sentences:
            return None
        premises = [n for n in neighbours for _ in sentences]
        hypotheses = [s for _ in neighbours for s in sentences]
        return max(self.scorer.contradiction(premises, hypotheses))

    def __call__(self, src: RetrievedSource) -> Optional[float]:
        """Score with a cache: a passage gets the same score for every question until the KB changes."""
        key = (src.record_id, src.question, src.answer, self.store.count())
        if key not in self._cache:
            if len(self._cache) >= 20_000:
                self._cache.clear()
            self._cache[key] = self.score(src)
        return self._cache[key]
