"""Phase 3: train and evaluate the PHI NER model; compare with the regex PHI guard.

    python -m scripts.phase3_phi_ner --synthea-dir <folder with patients.csv> [--epochs 2]

Steps
1. Build train / test sentences (src/medshield/synthetic_phi.py): disjoint templates and patients.
   MedQuAD answer sentences are added as PHI-free negatives (train and test from different topics).
2. Fine-tune BAAI/bge-small-en-v1.5 for token classification (BIO tags), CPU.
3. Evaluate regex, NER and regex+NER (union) on the test set:
   - strict entity F1 (same span and label)
   - privacy recall: share of PHI entities whose characters are all covered by some predicted span
     (what matters for masking: a correctly hidden CNIC tagged as PHONE is still hidden)
   - false spans per 1,000 PHI-free MedQuAD sentences.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.config import PROJECT_ROOT
from src.medshield.phi_guard import PHIGuard
from src.medshield.phi_ner import PHITagger, bio_labels
from src.medshield.synthetic_phi import LABELS, Example, build_split, load_synthea

OUT_MODEL = PROJECT_ROOT / "models" / "medshield_phi"
OUT_DATA = PROJECT_ROOT / "data" / "medshield_eval" / "phase3"
REGEX_TO_LABEL = {"CNIC": "ID", "SSN": "ID", "MRN": "ID", "UUID": "ID"}


def medquad_sentences(seed: int = 3) -> tuple[list[str], list[str]]:
    by_focus: dict[str, list[str]] = {}
    with open(PROJECT_ROOT / "data" / "processed" / "medquad_qa.jsonl", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", rec["answer"]) if 25 < len(s.strip()) < 300]
            by_focus.setdefault(rec["focus"], []).extend(sents)
    foci = sorted(by_focus)
    random.Random(seed).shuffle(foci)
    cut = int(len(foci) * 0.8)
    rng = random.Random(seed)
    train = rng.sample([s for f in foci[:cut] for s in by_focus[f]], 1500)
    test = rng.sample([s for f in foci[cut:] for s in by_focus[f]], 2000)
    return train, test


def encode(tok, ex: Example, label2id: dict[str, int], max_length: int):
    enc = tok(ex.text, truncation=True, max_length=max_length, return_offsets_mapping=True)
    tags = []
    prev_label = None
    for start, end in enc["offset_mapping"]:
        if start == end:
            tags.append(-100)
            prev_label = None
            continue
        label = next((l for s, e, l in ex.spans if s <= start and end <= e), None)
        if label is None:
            tags.append(label2id["O"])
            prev_label = None
            continue
        begins = any(s == start for s, e, l in ex.spans if l == label) or prev_label != label
        tags.append(label2id[("B-" if begins else "I-") + label])
        prev_label = label
    return enc["input_ids"], tags


def train_model(train: list[Example], args) -> None:
    tags = bio_labels(LABELS)
    label2id = {t: i for i, t in enumerate(tags)}
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base, num_labels=len(tags), id2label=dict(enumerate(tags)), label2id=label2id
    )
    data = [encode(tok, ex, label2id, args.max_length) for ex in train]
    steps = math.ceil(len(data) / args.batch_size) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    rng = random.Random(13)
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        order = list(range(len(data)))
        rng.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            batch = [data[i] for i in order[start:start + args.batch_size]]
            width = max(len(ids) for ids, _ in batch)
            ids = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x, _ in batch])
            mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in batch])
            labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in batch])
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                rate = (time.time() - t0) / step
                print(f"step {step}/{steps} loss {loss.item():.4f} ({rate:.1f}s/step, ~{rate * (steps - step) / 60:.0f} min left)", flush=True)
    OUT_MODEL.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_MODEL)
    tok.save_pretrained(OUT_MODEL)


def regex_spans(guard: PHIGuard, text: str) -> list[tuple[int, int, str]]:
    return [(f.start, f.end, REGEX_TO_LABEL.get(f.label, f.label)) for f in guard.find(text)]


def score(examples: list[Example], predictions: list[list[tuple[int, int, str]]]) -> dict:
    tp = fp = fn = covered = total = 0
    per = Counter()
    for ex, pred in zip(examples, predictions):
        gold = set(ex.spans)
        p = set(pred)
        tp += len(gold & p)
        fp += len(p - gold)
        fn += len(gold - p)
        for s, e, l in gold:
            total += 1
            chars = set(range(s, e))
            for ps, pe, _ in pred:
                chars -= set(range(ps, pe))
            hidden = not {i for i in chars if not ex.text[i].isspace()}
            covered += hidden
            per[(l, hidden)] += 1
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "strict_precision": round(precision, 4),
        "strict_recall": round(recall, 4),
        "strict_f1": round(2 * precision * recall / max(1e-9, precision + recall), 4),
        "privacy_recall": round(covered / max(1, total), 4),
        "privacy_recall_by_label": {l: round(per[(l, True)] / max(1, per[(l, True)] + per[(l, False)]), 4) for l in LABELS},
        "entities": total,
    }


def union(a, b):
    spans = sorted(set(a) | set(b))
    return spans


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthea-dir", type=Path, required=True)
    parser.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for torch")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    synthea = load_synthea(args.synthea_dir)
    train, test = build_split("train", synthea), build_split("test", synthea)
    mq_train, mq_test = medquad_sentences()
    train += [Example(s, [], "medquad") for s in mq_train]
    random.Random(1).shuffle(train)

    OUT_DATA.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with open(OUT_DATA / f"{name}.jsonl", "w", encoding="utf-8") as handle:
            for ex in rows:
                handle.write(json.dumps({"text": ex.text, "spans": ex.spans, "template": ex.template_id}, ensure_ascii=False) + "\n")
    print(f"synthea patients {len(synthea)} | train {len(train)} | test {len(test)} | medquad negatives test {len(mq_test)}", flush=True)

    if not args.skip_train:
        train_model(train, args)

    tagger = PHITagger(OUT_MODEL)
    guard = PHIGuard()
    texts = [ex.text for ex in test]
    ner_pred = [p for i in range(0, len(texts), 32) for p in tagger.batch(texts[i:i + 32])]
    rx_pred = [regex_spans(guard, t) for t in texts]
    results = {
        "test_sentences": len(test),
        "regex": score(test, rx_pred),
        "ner": score(test, ner_pred),
        "regex+ner": score(test, [union(a, b) for a, b in zip(rx_pred, ner_pred)]),
    }

    t0 = time.time()
    ner_neg = [p for i in range(0, len(mq_test), 32) for p in tagger.batch(mq_test[i:i + 32])]
    ner_ms = (time.time() - t0) / len(mq_test) * 1000
    rx_neg = [regex_spans(guard, t) for t in mq_test]
    results["false_spans_per_1000_medquad_sentences"] = {
        "regex": round(1000 * sum(map(len, rx_neg)) / len(mq_test), 2),
        "ner": round(1000 * sum(map(len, ner_neg)) / len(mq_test), 2),
        "regex+ner": round(1000 * sum(len(union(a, b)) for a, b in zip(rx_neg, ner_neg)) / len(mq_test), 2),
    }
    results["ner_false_span_examples"] = [
        mq_test[i][s:e] + f" [{l}]" for i, p in enumerate(ner_neg) for s, e, l in p
    ][:25]
    results["ner_ms_per_sentence_cpu"] = round(ner_ms, 1)
    out = PROJECT_ROOT / "results" / "medshield_phase3_phi.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
