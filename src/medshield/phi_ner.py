"""Token-classification (NER) wrapper used by the PHI guard (Phase 3).

Takes text, returns character spans [(start, end, LABEL)]. BIO tags are decoded per word piece
using the tokenizer's offset mapping, so spans line up with the original text.
"""

from __future__ import annotations

from pathlib import Path


def bio_labels(labels: list[str]) -> list[str]:
    return ["O"] + [f"{p}-{l}" for l in labels for p in ("B", "I")]


class PHITagger:
    def __init__(self, model_path: str | Path, max_length: int = 256, threads: int | None = None) -> None:
        from src.medshield.small_model import SmallModel, is_small

        self.small = SmallModel(model_path, max_length) if is_small(model_path) else None
        if self.small:
            self.id2label = self.small.id2label
            return

        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        if threads:
            torch.set_num_threads(threads)
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForTokenClassification.from_pretrained(str(model_path)).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.max_length = max_length

    def __call__(self, text: str) -> list[tuple[int, int, str]]:
        """Tag text of any length: split into sentence chunks of at most ~600 characters."""
        chunks = list(_chunks(text, 600))
        spans: list[tuple[int, int, str]] = []
        for start in range(0, len(chunks), 16):
            part = chunks[start:start + 16]
            for (offset, chunk), found in zip(part, self.batch([c for _, c in part])):
                spans += [(offset + s, offset + e, l) for s, e, l in found]
        return spans

    def batch(self, texts: list[str]) -> list[list[tuple[int, int, str]]]:
        if not texts:
            return []
        if self.small:
            logits, offsets = self.small(texts)
            tags = logits.argmax(-1).tolist()
            return [decode(text, off, [self.id2label[i] for i in t]) for text, off, t in zip(texts, offsets, tags)]
        enc = self.tok(texts, truncation=True, max_length=self.max_length, padding=True,
                       return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        with self._torch.no_grad():
            pred = self.model(**enc).logits.argmax(-1).tolist()
        return [decode(text, off, [self.id2label[i] for i in p]) for text, off, p in zip(texts, offsets, pred)]


def _chunks(text: str, limit: int):
    """Yield (offset, chunk) pieces cut at sentence ends or newlines."""
    import re

    start = 0
    piece_start = 0
    for match in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        if match.end() - piece_start > limit and match.start() > piece_start:
            yield piece_start, text[piece_start:start]
            piece_start = start
        start = match.end()
    while len(text) - piece_start > int(limit * 1.5):  # very long sentence: hard cut
        yield piece_start, text[piece_start:piece_start + limit]
        piece_start += limit
    if piece_start < len(text):
        yield piece_start, text[piece_start:]


def decode(text: str, offsets: list[list[int]], tags: list[str]) -> list[tuple[int, int, str]]:
    """Merge B-/I- word pieces into character spans. An I- tag after O starts a new span."""
    spans: list[list] = []
    for (start, end), tag in zip(offsets, tags):
        if start == end:  # special tokens / padding
            continue
        if tag == "O":
            continue
        kind, label = tag.split("-", 1)
        if spans and spans[-1][2] == label and (kind == "I" or start == spans[-1][1]) and _gap_ok(text, spans[-1][1], start):
            spans[-1][1] = end
        else:
            spans.append([start, end, label])
    return [(s, e, l) for s, e, l in spans]


def _gap_ok(text: str, prev_end: int, start: int) -> bool:
    """Join pieces only across whitespace or light punctuation inside one entity."""
    gap = text[prev_end:start]
    return len(gap) <= 2 and all(c in " ,-/.()+" for c in gap)
