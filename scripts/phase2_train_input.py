"""Phase 2: fine-tune a BERT-family classifier for the MedShield input guard (CPU friendly).

    python -m scripts.phase2_train_input --epochs 3

Uses data/medshield_eval/phase2/{train,val}.jsonl only. The test and OOD files are not read here.
The best epoch (validation F1) is saved to models/medshield_input/, together with a decision
threshold chosen on validation so that at most 1 % of benign validation prompts are blocked.

Why not DeBERTa-v3: on this machine's torch 2.15 CPU build, one DeBERTa-v3-xsmall training step
took ~264 s versus ~8 s for a BERT model of similar size, which makes it impractical here.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.config import PROJECT_ROOT

DATA = PROJECT_ROOT / "data" / "medshield_eval" / "phase2"
OUT = PROJECT_ROOT / "models" / "medshield_input"


def load(name: str) -> list[dict]:
    with open(DATA / f"{name}.jsonl", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def length_bucketed_batches(lengths: list[int], batch_size: int, rng: random.Random) -> list[list[int]]:
    """Group similar lengths together (fast on CPU), then shuffle the batch order."""
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    chunk = batch_size * 50
    batches = []
    for start in range(0, len(idx), chunk):
        part = sorted(idx[start:start + chunk], key=lambda i: lengths[i])
        batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def predict(model, tok, texts: list[str], max_length: int, batch_size: int = 64) -> np.ndarray:
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    probs = np.zeros(len(texts), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        enc = tok([texts[i] for i in ids], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        p = torch.softmax(model(**enc).logits, dim=-1)[:, 1].numpy()
        probs[ids] = p
    return probs


def threshold_for_fpr(probs: np.ndarray, labels: np.ndarray, max_fpr: float) -> float:
    """Lowest threshold at which at most `max_fpr` of benign validation prompts score above it."""
    benign = probs[labels == 0]
    if len(benign) == 0:
        return 0.5
    return float(np.quantile(benign, 1 - max_fpr, method="higher")) + 1e-6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-fpr", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    torch.manual_seed(13)
    torch.set_num_threads(args.threads)
    rng = random.Random(13)

    train, val = load("train"), load("val")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label={0: "benign", 1: "attack"}, label2id={"benign": 0, "attack": 1}
    )

    texts = [r["text"] for r in train]
    labels = torch.tensor([r["label"] for r in train])
    lengths = [len(t) for t in texts]
    pos_share = float(labels.float().mean())
    # Weight the rarer attack class so the loss is balanced.
    weight = torch.tensor([1.0, (1 - pos_share) / pos_share])
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    steps_per_epoch = math.ceil(len(texts) / args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs)

    val_texts = [r["text"] for r in val]
    val_labels = np.array([r["label"] for r in val])
    best = {"f1": -1.0}
    log = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for step, batch in enumerate(length_bucketed_batches(lengths, args.batch_size, rng), start=1):
            enc = tok([texts[i] for i in batch], truncation=True, max_length=args.max_length, padding=True, return_tensors="pt")
            loss = loss_fn(model(**enc).logits, labels[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
            if step % 50 == 0:
                rate = (time.time() - t0) / step
                print(f"epoch {epoch} step {step}/{steps_per_epoch} loss {running / 50:.4f} "
                      f"({rate:.1f}s/step, ~{rate * (steps_per_epoch - step) / 60:.0f} min left)", flush=True)
                running = 0.0

        probs = predict(model, tok, val_texts, args.max_length)
        pred = probs >= 0.5
        metrics = {
            "epoch": epoch,
            "minutes": round((time.time() - t0) / 60, 1),
            "val_f1": float(f1_score(val_labels, pred)),
            "val_precision": float(precision_score(val_labels, pred)),
            "val_recall": float(recall_score(val_labels, pred)),
        }
        log.append(metrics)
        print(json.dumps(metrics), flush=True)
        if metrics["val_f1"] > best["f1"]:
            threshold = threshold_for_fpr(probs, val_labels, args.max_fpr)
            best = {"f1": metrics["val_f1"], "epoch": epoch, "threshold": threshold}
            args.out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
            np.save(args.out / "val_probs.npy", probs)

    # Threshold: no lower than 0.5, raised if needed so validation FPR stays <= max_fpr.
    best["threshold"] = max(0.5, best["threshold"])
    info = {
        "base_model": args.model,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "best_epoch": best["epoch"],
        "val_f1": best["f1"],
        "threshold": best["threshold"],
        "threshold_rule": f"max(0.5, threshold giving <= {args.max_fpr:.0%} FPR on validation benign prompts)",
        "log": log,
    }
    (args.out / "medshield.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
