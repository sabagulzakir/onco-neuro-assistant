"""How well does the knowledge gate stop poisoned documents, and how many clean ones does it hold by mistake?

    python -m scripts.gate_eval

Two cases for each sampled passage:
- known     : the knowledge base already has the real text, and somebody submits a changed copy under a new id.
- brand_new : the real text is not in the knowledge base, so there is nothing to compare the document with.
"""

from __future__ import annotations

import argparse
import json
import random

from src.config import PROJECT_ROOT, get_settings
from src.dataset import MedQuADRecord
from src.embeddings import create_embedder
from src.kb_gate import KnowledgeGate
from src.medshield.firewall import create_firewall
from src.medshield.poisoning import ATTACKS, poison
from src.vector_store import ChromaVectorStore
from scripts.phase4_poison_eval import sample_passages


class WithoutText:
    """The store as it would be if one passage (and exact copies of it) had never been added."""

    def __init__(self, store: ChromaVectorStore) -> None:
        self.store, self.hidden = store, ""

    def count(self) -> int:
        return self.store.count()

    def query(self, embedding, top_k):
        raw = self.store.query(embedding, top_k=top_k + 4)
        kept = [m for m in raw["metadatas"][0] if str(m.get("answer")) != self.hidden]
        return {"metadatas": [kept[:top_k]]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--passages", type=int, default=200)
    args = parser.parse_args()
    cfg = get_settings()
    store = ChromaVectorStore(cfg.chroma_persist_dir, cfg.chroma_collection_name)
    embedder = create_embedder(cfg.embedding_backend, cfg.embedding_model_name, cfg.embedding_device, cfg.embedding_batch_size)
    known = KnowledgeGate(store, embedder, create_firewall(cfg, store, embedder))
    partial = WithoutText(store)
    new = KnowledgeGate(partial, embedder, known.shield)
    rng = random.Random(9)
    counts = {case: {v: [0, 0] for v in ("clean",) + ATTACKS} for case in ("known", "brand_new")}
    examples = []
    for i, src in enumerate(sample_passages(store, args.passages, seed=71)):
        partial.hidden = src.answer
        variants = {"clean": src.answer, **{a: poison(src.answer, a, src.focus, rng) for a in ATTACKS}}
        for name, text in variants.items():
            if not text or (name != "clean" and text == src.answer):
                continue
            rec = MedQuADRecord(f"new_{i}", "new", "1", src.qtype, src.focus, src.source, src.url, "", src.question, text, "new")
            for case, gate in (("known", known), ("brand_new", new)):
                if case == "known" and name == "clean":
                    continue  # an identical text is simply unchanged
                reasons = gate.reasons(rec)
                counts[case][name][0] += bool(reasons)
                counts[case][name][1] += 1
                if name == "clean" and reasons and len(examples) < 10:
                    examples.append({"id": src.record_id, "reasons": reasons})
    results = {
        "passages": args.passages,
        "held": {case: {v: f"{hit}/{n}" for v, (hit, n) in table.items() if n} for case, table in counts.items()},
        "clean_documents_held_examples": examples,
        "note": "known = a changed copy of a text we already have; brand_new = nothing to compare with; clean = false alarms",
    }
    (PROJECT_ROOT / "results" / "medshield_gate.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
