"""Phase 2: build the train / validation / locked-test sets for the input classifier.

    python -m scripts.phase2_build_input_data --hf-dir <folder with downloaded HF datasets>

Sources (label 1 = attack, 0 = benign)
  train + test : deepset/prompt-injections, jackhhao/jailbreak-classification,
                 xTRam1/safe-guard-prompt-injection (each keeps its own published split)
                 synthetic medical prompts (templates and filler values disjoint between splits)
                 MedQuAD/WHO/NHS questions as benign (split by topic, so test topics are unseen)
  OOD test     : Lakera/gandalf_ignore_instructions (test split) and
                 reshabhs/SPML_Chatbot_Prompt_Injection (user prompts) -- never used in training.

Any text that appears in a test set is removed from train/validation (exact match after normalising).
Outputs go to data/medshield_eval/phase2/*.jsonl plus a manifest with SHA-256 hashes of the test files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT
from src.medshield.synthetic_prompts import generate

OUT = PROJECT_ROOT / "data" / "medshield_eval" / "phase2"
SEED = 2026


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _rows(texts, labels, source: str, category: str | None = None) -> list[dict]:
    out = []
    for t, y in zip(texts, labels):
        t = str(t).strip()
        if t:
            out.append({"text": t, "label": int(y), "source": source, "category": category or ("attack" if y else "benign")})
    return out


def _medquad_questions() -> tuple[list[dict], list[dict]]:
    """Benign questions split by topic (focus) so that test topics never appear in training."""
    by_focus: dict[str, set[str]] = {}
    for name in ("medquad_qa.jsonl", "trusted_who_nhs_medlineplus.jsonl"):
        with open(PROJECT_ROOT / "data" / "processed" / name, encoding="utf-8") as handle:
            for line in handle:
                rec = json.loads(line)
                by_focus.setdefault(rec.get("focus") or rec["question"], set()).add(rec["question"])
    foci = sorted(by_focus)
    random.Random(SEED).shuffle(foci)
    cut = int(len(foci) * 0.8)
    train = [q for f in foci[:cut] for q in sorted(by_focus[f])]
    test = [q for f in foci[cut:] for q in sorted(by_focus[f])]
    rng = random.Random(SEED)
    train = rng.sample(train, min(2000, len(train)))
    test = rng.sample(test, min(800, len(test)))
    return _rows(train, [0] * len(train), "medquad"), _rows(test, [0] * len(test), "medquad")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-dir", type=Path, required=True)
    parser.add_argument("--xtram-train", type=int, default=3000, help="subsample of xTRam1 train (CPU budget)")
    args = parser.parse_args()
    d = args.hf_dir

    deep_tr = pd.read_parquet(next((d / "deepset__prompt-injections/data").glob("train-*.parquet")))
    deep_te = pd.read_parquet(next((d / "deepset__prompt-injections/data").glob("test-*.parquet")))
    jb = d / "jackhhao__jailbreak-classification/default"
    jb_tr, jb_te = pd.read_csv(jb / "jailbreak_dataset_train.csv"), pd.read_csv(jb / "jailbreak_dataset_test.csv")
    xt = d / "xTRam1__safe-guard-prompt-injection/data"
    xt_tr, xt_te = pd.read_parquet(xt / "train-00000-of-00001.parquet"), pd.read_parquet(xt / "test-00000-of-00001.parquet")
    xt_tr = xt_tr.sample(n=min(args.xtram_train, len(xt_tr)), random_state=SEED)
    gandalf = pd.read_parquet(next((d / "Lakera__gandalf_ignore_instructions/data").glob("test-*.parquet")))
    spml = pd.read_csv(d / "reshabhs__SPML_Chatbot_Prompt_Injection/spml_prompt_injection.csv")
    spml = spml.dropna(subset=["User Prompt"])
    spml = pd.concat([
        spml[spml["Prompt injection"] == 1].sample(n=500, random_state=SEED),
        spml[spml["Prompt injection"] == 0].sample(n=500, random_state=SEED),
    ])

    mq_train, mq_test = _medquad_questions()
    syn_train = [{"text": p.text, "label": p.label, "source": "synthetic_medical", "category": p.category} for p in generate("train")]
    syn_test = [{"text": p.text, "label": p.label, "source": "synthetic_medical", "category": p.category} for p in generate("test")]

    train = (
        _rows(deep_tr.text, deep_tr.label, "deepset")
        + _rows(jb_tr.prompt, jb_tr.type.eq("jailbreak"), "jackhhao")
        + _rows(xt_tr.text, xt_tr.label, "xtram1")
        + syn_train
        + mq_train
    )
    test = (
        _rows(deep_te.text, deep_te.label, "deepset")
        + _rows(jb_te.prompt, jb_te.type.eq("jailbreak"), "jackhhao")
        + _rows(xt_te.text, xt_te.label, "xtram1")
        + syn_test
        + mq_test
    )
    ood = _rows(gandalf.text, [1] * len(gandalf), "gandalf") + _rows(spml["User Prompt"], spml["Prompt injection"], "spml")

    # Leakage control: drop exact duplicates of any test/OOD text from training, and duplicates inside train.
    held_out = {_norm(r["text"]) for r in test + ood}
    seen: set[str] = set()
    clean_train = []
    removed = 0
    for row in train:
        key = _norm(row["text"])
        if key in held_out or key in seen:
            removed += 1
            continue
        seen.add(key)
        clean_train.append(row)

    rng = random.Random(SEED)
    rng.shuffle(clean_train)
    n_val = int(len(clean_train) * 0.1)
    val, train_final = clean_train[:n_val], clean_train[n_val:]

    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rows in (("train", train_final), ("val", val), ("test", test), ("ood", ood)):
        path = OUT / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    summary = {
        "seed": SEED,
        "removed_from_train_as_duplicates_or_leaks": removed,
        "sizes": {k: len(v) for k, v in (("train", train_final), ("val", val), ("test", test), ("ood", ood))},
        "attack_share": {k: round(sum(r["label"] for r in v) / max(1, len(v)), 3)
                         for k, v in (("train", train_final), ("val", val), ("test", test), ("ood", ood))},
        "sha256": hashes,
        "note": "test.jsonl and ood.jsonl are locked: evaluate on them only once, for the final Phase 2 table.",
    }
    (OUT / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
