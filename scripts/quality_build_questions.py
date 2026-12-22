"""Build the answer-quality test set: real patient-style questions in three languages.

    python -m scripts.quality_build_questions --n 150

Samples passages from the knowledge base and asks the configured LLM to reword each question the way a
patient would ask it, without copying the wording, in English, Urdu and Roman Urdu. The wording of the
MedQuAD questions themselves would be useless as a test, because the index contains those exact strings.
Results are saved after every batch, so an interrupted run continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import random

from src.config import PROJECT_ROOT, get_settings
from src.llm import create_llm_client
from src.vector_store import ChromaVectorStore

OUT = PROJECT_ROOT / "data" / "quality_eval" / "questions.jsonl"
QTYPES = {"information", "symptoms", "treatment", "causes", "prevention", "exams and tests", "outlook", "diagnosis"}
SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {k: {"type": "STRING"} for k in ("id", "english", "urdu", "roman_urdu")},
                "required": ["id", "english", "urdu", "roman_urdu"],
            },
        }
    },
    "required": ["items"],
}
SYSTEM = """You write test questions for a medical search engine.
For each item, write how an ordinary patient or relative would ask that question. Keep the disease name and the
meaning, but use different, everyday wording instead of copying the original. Give it in English, in Urdu script, and
in Roman Urdu (Latin letters, as people type on WhatsApp in Pakistan). One sentence each. Return every id unchanged."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--batch", type=int, default=25)
    args = parser.parse_args()
    cfg = get_settings()
    store = ChromaVectorStore(cfg.chroma_persist_dir, cfg.chroma_collection_name)
    metas = store.collection.get(include=["metadatas"])
    pool = [(i, m) for i, m in zip(metas["ids"], metas["metadatas"])
            if m.get("qtype") in QTYPES and 200 < len(m.get("answer") or "") < 3000 and m.get("focus")]
    # One question per topic, sorted first so the sample does not depend on storage order
    pool.sort(key=lambda row: row[0])
    random.Random(11).shuffle(pool)
    seen: set[str] = set()
    chosen = []
    for rec_id, meta in pool:
        if meta["focus"].lower() not in seen:
            seen.add(meta["focus"].lower())
            chosen.append((rec_id, meta))
        if len(chosen) == args.n:
            break

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in open(OUT, encoding="utf-8")} if OUT.exists() else set()
    todo = [row for row in chosen if row[0] not in done]
    llm = create_llm_client(cfg)
    with open(OUT, "a", encoding="utf-8") as handle:
        for start in range(0, len(todo), args.batch):
            batch = todo[start:start + args.batch]
            prompt = json.dumps([{"id": str(n), "question": m["question"], "topic": m["focus"]}
                                 for n, (_, m) in enumerate(batch)], ensure_ascii=False)
            for item in llm.generate_json(SYSTEM, prompt, SCHEMA)["items"]:
                if not item["id"].isdigit() or int(item["id"]) >= len(batch):
                    continue
                rec_id, meta = batch[int(item["id"])]
                handle.write(json.dumps({
                    "id": rec_id, "focus": meta["focus"], "qtype": meta["qtype"], "original": meta["question"],
                    **{k: item[k] for k in ("english", "urdu", "roman_urdu")},
                }, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{min(start + args.batch, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
