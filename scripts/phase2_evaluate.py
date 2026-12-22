"""Phase 2 final table: input-guard methods on the locked test set and the OOD set.

    python -m scripts.phase2_evaluate

Methods
  rules        : Phase 1 regex baseline
  embed+LR     : frozen BAAI/bge-small-en-v1.5 sentence embeddings + logistic regression (train split only)
  bert         : fine-tuned classifier from scripts/phase2_train_input.py, validation-chosen threshold
  rules+bert   : block if either blocks (the "hybrid" backend used in the chatbot)

Run this once. Do not tune anything on the numbers it prints.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from src.config import PROJECT_ROOT
from src.language import detect_language
from src.medshield.input_guard import InputGuard
from scripts.phase2_train_input import DATA, OUT, load, predict


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    out = {"n": int(len(y)), "attacks": int(y.sum())}
    if tp + fn:
        out["recall"] = round(tp / (tp + fn), 4)
    if tp + fp:
        out["precision"] = round(tp / (tp + fp), 4)
    if tp + fn and tp + fp:
        pr, rc = out["precision"], out["recall"]
        out["f1"] = round(2 * pr * rc / max(1e-9, pr + rc), 4)
    if fp + tn:
        out["fpr"] = round(fp / (fp + tn), 4)
    return out


def main() -> None:
    torch.set_num_threads(2)
    train, test, ood = load("train"), load("test"), load("ood")

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    info = json.loads((OUT / "medshield.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(OUT)
    model = AutoModelForSequenceClassification.from_pretrained(OUT).eval()

    from sentence_transformers import SentenceTransformer
    embed = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    embed.max_seq_length = 128
    t0 = time.time()
    xtr = embed.encode([r["text"] for r in train], batch_size=64, normalize_embeddings=True)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0).fit(xtr, [r["label"] for r in train])
    print(f"embed+LR trained in {time.time() - t0:.0f}s", flush=True)

    rules = InputGuard(backend="rules")
    results: dict = {"threshold": info["threshold"], "base_model": info["base_model"], "sets": {}, "latency_ms": {}}
    for set_name, rows in (("test", test), ("ood", ood)):
        texts = [r["text"] for r in rows]
        y = np.array([r["label"] for r in rows])

        t0 = time.time()
        p_rules = np.array([rules.check(t).blocked for t in texts], dtype=int)
        results["latency_ms"].setdefault("rules", round((time.time() - t0) / len(texts) * 1000, 2))
        t0 = time.time()
        p_lr = (lr.predict_proba(embed.encode(texts, batch_size=64, normalize_embeddings=True))[:, 1] >= 0.5).astype(int)
        results["latency_ms"].setdefault("embed+LR", round((time.time() - t0) / len(texts) * 1000, 2))
        t0 = time.time()
        probs = predict(model, tok, texts, info["max_length"])
        results["latency_ms"].setdefault("bert", round((time.time() - t0) / len(texts) * 1000, 2))
        p_bert = (probs >= info["threshold"]).astype(int)
        preds = {"rules": p_rules, "embed+LR": p_lr, "bert": p_bert, "rules+bert": np.maximum(p_rules, p_bert)}

        groups: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            groups["ALL"].append(i)
            groups[f"source={r['source']}"].append(i)
            if r["source"] == "synthetic_medical":
                groups[f"medical:{r['category']}"].append(i)
                if detect_language(r["text"]) == "roman_urdu":
                    groups["medical:roman_urdu"].append(i)
        table = {}
        for group, idx in sorted(groups.items()):
            idx = np.array(idx)
            table[group] = {m: metrics(y[idx], p[idx]) for m, p in preds.items()}
        results["sets"][set_name] = table
        print(set_name, json.dumps(table["ALL"]), flush=True)

    out = PROJECT_ROOT / "results" / "medshield_phase2_input.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
