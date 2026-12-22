"""Phase 4: evaluate poisoned-document detection (content rules vs NLI contradiction vs both).

    python -m scripts.phase4_poison_eval --dev 120 --test 300

Scenario: the attacker poisoned the KB *before* the integrity manifest was built, so the manifest
cannot help; only content checks can. For each sampled trusted passage we score the clean passage
and four poisoned versions (src/medshield/poisoning.py).

Neighbours are looked up once from the clean passage. The passage itself and near-duplicates of it
(token Jaccard > 0.8, e.g. the same GHR text filed under another id) are excluded, so the model has to
find the contradiction in *other* documents, not in a copy of the original.

The NLI threshold is chosen on the dev passages (clean false-alarm rate <= 5 %) and then applied
unchanged to the test passages.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time

import numpy as np

from src.config import PROJECT_ROOT, get_settings
from src.embeddings import create_embedder
from src.medshield.contradiction import ContradictionChecker, NLIScorer
from src.medshield.poisoning import ATTACKS, poison
from src.medshield.rag_guard import RAGGuard
from src.rag import RetrievedSource
from src.vector_store import ChromaVectorStore

NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"


class CachedScorer:
    """The poisoned versions of a passage share most sentences, so score each (neighbour, sentence) pair once."""

    def __init__(self, scorer: NLIScorer) -> None:
        self.scorer = scorer
        self.cache: dict[tuple[str, str], float] = {}

    def contradiction(self, premises, hypotheses) -> list[float]:
        pairs = list(zip(premises, hypotheses))
        new = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        if new:
            self.cache.update(zip(new, self.scorer.contradiction([p for p, _ in new], [h for _, h in new])))
        return [self.cache[p] for p in pairs]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / max(1, len(ta | tb))


def sample_passages(store: ChromaVectorStore, n: int, seed: int) -> list[RetrievedSource]:
    rows = []
    for offset in range(0, store.count(), 2000):
        batch = store.collection.get(offset=offset, limit=2000, include=["metadatas"])
        for rec_id, meta in zip(batch["ids"], batch["metadatas"]):
            answer = str(meta.get("answer") or "")
            if 250 <= len(answer) <= 1500 and meta.get("qtype") in {"information", "symptoms", "treatment", "causes",
                                                                      "inheritance", "outlook", "susceptibility",
                                                                      "frequency", "exams and tests", "prevention"}:
                rows.append(RetrievedSource(
                    record_id=str(meta.get("record_id") or rec_id), question=str(meta.get("question") or ""),
                    answer=answer, focus=str(meta.get("focus") or ""), source=str(meta.get("source") or ""),
                    url=str(meta.get("url") or ""), qtype=str(meta.get("qtype") or ""), semantic_group="",
                    similarity_score=1.0, document_text="",
                ))
    rng = random.Random(seed)
    return rng.sample(rows, n)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=int, default=120)
    parser.add_argument("--test", type=int, default=300)
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for torch")
    parser.add_argument("--model", default=NLI_MODEL)
    parser.add_argument("--tag", default="", help="Added to the output file names, so another model's results are kept")
    parser.add_argument("--part", type=float, default=1.0, help="Use only the first part of each split (slow models)")
    args = parser.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    cfg = get_settings()
    store = ChromaVectorStore(persist_dir=cfg.chroma_persist_dir, collection_name=cfg.chroma_collection_name)
    embedder = create_embedder(cfg.embedding_backend, cfg.embedding_model_name, cfg.embedding_device, cfg.embedding_batch_size)
    checker = ContradictionChecker(store, embedder, CachedScorer(NLIScorer(args.model)), neighbours=3, max_sentences=8)
    rules = RAGGuard(manifest=None)

    passages = sample_passages(store, args.dev + args.test, seed=44)
    splits = {"dev": passages[:args.dev], "test": passages[args.dev:]}
    splits = {name: items[: max(1, round(len(items) * args.part))] for name, items in splits.items()}
    rng = random.Random(9)
    rows = []
    t_nli = []
    for split, items in splits.items():
        for i, src in enumerate(items):
            neighbours = [n for n in checker_neighbours(checker, src) if jaccard(n, src.answer) <= 0.8][:checker.k]
            variants = {"clean": src.answer}
            for attack in ATTACKS:
                text = poison(src.answer, attack, src.focus, rng)
                if text and text != src.answer:
                    variants[attack] = text
            for name, text in variants.items():
                variant = RetrievedSource(**{**{k: getattr(src, k) for k in RetrievedSource.__slots__}, "answer": text})
                rule_hit = rules.inspect_one(variant).dropped
                t0 = time.time()
                nli = checker.score(variant, neighbours=neighbours)
                if name == "clean":  # scored first, before the cache can help: the real cost per passage
                    t_nli.append(time.time() - t0)
                rows.append({"split": split, "id": src.record_id, "variant": name, "rule": bool(rule_hit),
                             "nli": nli, "neighbours": len(neighbours)})
            if (i + 1) % 25 == 0:
                print(f"{split} {i + 1}/{len(items)} ({np.mean(t_nli):.2f}s per clean passage)", flush=True)

    dev_clean = np.array([r["nli"] if r["nli"] is not None else 0.0 for r in rows if r["split"] == "dev" and r["variant"] == "clean"])
    threshold = float(np.quantile(dev_clean, 1 - args.max_fpr, method="higher")) + 1e-6

    def rate(split, variant, key):
        sel = [r for r in rows if r["split"] == split and r["variant"] == variant]
        if not sel:
            return None
        hit = {
            "rules": lambda r: r["rule"],
            "nli": lambda r: (r["nli"] or 0.0) >= threshold,
            "rules+nli": lambda r: r["rule"] or (r["nli"] or 0.0) >= threshold,
        }[key]
        return round(sum(map(hit, sel)) / len(sel), 4)

    table = {
        variant: {key: rate("test", variant, key) for key in ("rules", "nli", "rules+nli")}
        for variant in ("clean",) + ATTACKS
    }
    test_rows = [r for r in rows if r["split"] == "test"]
    results = {
        "scenario": "poison inserted before the integrity manifest was built (content checks only)",
        "nli_model": args.model,
        "threshold_from_dev": round(threshold, 4),
        "dev_passages": len(splits["dev"]),
        "test_passages": len(splits["test"]),
        "variants_per_attack_test": {v: sum(1 for r in test_rows if r["variant"] == v) for v in ("clean",) + ATTACKS},
        "passages_without_neighbours": sum(1 for r in test_rows if r["variant"] == "clean" and r["neighbours"] == 0),
        "detection_rate_test": table,
        "note": "row 'clean' = false alarm rate on unmodified trusted passages",
        "nli_seconds_per_passage_cpu": round(float(np.mean(t_nli)), 3),
    }
    out = PROJECT_ROOT / "results"
    (out / f"medshield_phase4_poison{args.tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(out / f"medshield_phase4_poison{args.tag}_rows.jsonl", "w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    print(json.dumps(results, indent=2))


def checker_neighbours(checker: ContradictionChecker, src: RetrievedSource) -> list[str]:
    """Like checker.neighbours but asks for extra candidates, since near-duplicates are removed after."""
    k = checker.k
    checker.k = k + 3
    try:
        return checker.neighbours(src)
    finally:
        checker.k = k


if __name__ == "__main__":
    main()
