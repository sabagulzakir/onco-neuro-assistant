"""Look at the documents the knowledge gate held back, and approve or reject them.

    python -m scripts.review_documents                    # list
    python -m scripts.review_documents --approve ID ...   # index them (stop the backend first)
    python -m scripts.review_documents --reject ID ...    # never ask about this text again
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from src.config import get_settings
from src.dataset import MedQuADRecord
from src.kb_gate import KnowledgeGate, load_held, waiting_documents, write_held


def reject(ids: set[str], path) -> int:
    rows, count = load_held(path), 0
    for row in rows:
        if row["record"]["record_id"] in ids and not row.get("rejected_utc"):
            row["rejected_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            count += 1
    write_held(rows, path)
    return count


def approve(ids: set[str], path, gate: KnowledgeGate, manifest_path, lexical=None) -> int:
    chosen = [r for r in waiting_documents(path) if r["record"]["record_id"] in ids]
    if not chosen:
        return 0
    count = gate.index([MedQuADRecord(**r["record"]) for r in chosen], manifest_path, lexical)
    write_held([r for r in load_held(path) if r not in chosen], path)
    return count


def main() -> None:
    cfg = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--approve", nargs="+", metavar="ID")
    group.add_argument("--reject", nargs="+", metavar="ID")
    args = parser.parse_args()

    if args.reject:
        print(f"Rejected: {reject(set(args.reject), cfg.kb_review_path)}")
    elif args.approve:
        from src.embeddings import create_embedder
        from src.lexical import LexicalIndex
        from src.medshield import InputGuard, MedShield, PHIGuard
        from src.medshield.rag_guard import RAGGuard, load_manifest
        from src.vector_store import ChromaVectorStore

        store = ChromaVectorStore(cfg.chroma_persist_dir, cfg.chroma_collection_name)
        embedder = create_embedder(
            cfg.embedding_backend, cfg.embedding_model_name, cfg.embedding_device, cfg.embedding_batch_size
        )
        manifest = (load_manifest(cfg.medshield_kb_manifest_path) or {}).get("records")
        gate = KnowledgeGate(store, embedder, MedShield(InputGuard(), RAGGuard(manifest=manifest), PHIGuard()))
        done = approve(set(args.approve), cfg.kb_review_path, gate, cfg.medshield_kb_manifest_path,
                       LexicalIndex(cfg.lexical_index_path))
        print(f"Approved and indexed: {done}. Run scripts.build_multilingual_index too if you use Urdu search.")
    else:
        rows = waiting_documents(cfg.kb_review_path)
        for row in rows:
            rec = row["record"]
            print(f"\n{rec['record_id']}  [{', '.join(row['reasons'])}]\n  {rec['source']}  {rec['url']}\n  {rec['answer'][:500]}")
        print(f"\n{len(rows)} documents are waiting for review.")


if __name__ == "__main__":
    main()
