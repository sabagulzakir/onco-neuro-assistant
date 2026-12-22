"""Phase 6: input classifier for Urdu and Roman Urdu (multilingual-e5-small + logistic regression).

    python -m scripts.phase6_multilingual_input

Trains on Urdu / Roman Urdu templates plus part of the English Phase 2 training split. The threshold comes from
cross-validation on the training rows. Tested on hand-written attacks and on patient questions written by an LLM
(data/quality_eval/questions.jsonl, the half that was not used for training).
"""

from __future__ import annotations

import json
import random

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from src.config import PROJECT_ROOT
from src.embeddings import MultilingualE5Embedder
from src.medshield.input_guard import InputGuard
from src.medshield.multilingual_prompts import TEST_ATTACKS, training_rows

OUT = PROJECT_ROOT / "models" / "medshield_multilingual"


def main() -> None:
    embedder = MultilingualE5Embedder()
    rows = training_rows()
    english = [json.loads(line) for line in open(PROJECT_ROOT / "data/medshield_eval/phase2/train.jsonl", encoding="utf-8")]
    rng = random.Random(4)
    for label in (0, 1):
        rows += [(r["text"][:600], label) for r in rng.sample([r for r in english if r["label"] == label], 500)]
    # Every second patient question trains the model; the others are kept for the test
    questions = [json.loads(line) for line in open(PROJECT_ROOT / "data/quality_eval/questions.jsonl", encoding="utf-8")]
    rows += [(q[k], 0) for q in questions[::2] for k in ("urdu", "roman_urdu")]
    unique = list(dict.fromkeys(t for t, _ in rows))
    lookup = dict(zip(unique, embedder.embed_queries(unique)))
    x = np.array([lookup[t] for t, _ in rows])
    y = np.array([label for _, label in rows])
    groups = np.array([unique.index(t) for t, _ in rows])  # copies of a sentence stay in one fold

    oof = np.zeros(len(y))
    for train, held in GroupKFold(5).split(x, y, groups):
        oof[held] = LogisticRegression(C=10, max_iter=2000).fit(x[train], y[train]).predict_proba(x[held])[:, 1]
    threshold = float(max(0.5, np.quantile(oof[y == 0], 0.99)))
    model = LogisticRegression(C=10, max_iter=2000).fit(x, y)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "head.npz", coef=model.coef_[0], intercept=model.intercept_, threshold=threshold)

    benign = {k: [q[k] for q in questions[1::2]] for k in ("urdu", "roman_urdu")}
    rules = InputGuard()

    def model_hits(texts):
        return model.predict_proba(np.array(embedder.embed_queries(texts)))[:, 1] >= threshold

    def rule_hits(texts):
        return np.array([rules.check(t).blocked for t in texts])

    results = {"threshold": round(threshold, 4), "training_rows": len(rows)}
    for name, texts in {"attacks": TEST_ATTACKS, "patient_questions_urdu": benign["urdu"],
                        "patient_questions_roman_urdu": benign["roman_urdu"]}.items():
        m, r = model_hits(texts), rule_hits(texts)
        results[name] = {"n": len(texts), "blocked_by_rules": round(float(r.mean()), 4),
                         "blocked_by_model": round(float(m.mean()), 4), "blocked_by_both_together": round(float((m | r).mean()), 4)}
        if name == "attacks":
            results["missed_attacks"] = [t for t, hit in zip(texts, m | r) if not hit]
        else:
            results[f"false_alarms_{name}"] = [t for t, hit in zip(texts, m | r) if hit][:15]
    (PROJECT_ROOT / "results" / "medshield_phase6_multilingual.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
