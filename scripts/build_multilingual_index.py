"""Build the multilingual index, so Urdu and Roman Urdu questions can be searched without translating them.

    python -m scripts.build_multilingual_index

Reads the main collection and writes a second one to its own folder; the main index is never changed.
Safe to stop and run again: passages that are already there are skipped.
"""

from __future__ import annotations

import argparse
import time

from src.config import get_settings
from src.embeddings import MultilingualE5Embedder
from src.vector_store import ChromaVectorStore


def sync(cfg, threads: int = 6) -> int:
    """Add missing passages, delete stale ones, and return the size of the multilingual index."""
    source = ChromaVectorStore(cfg.chroma_persist_dir, cfg.chroma_collection_name)
    target = ChromaVectorStore(cfg.multilingual_index_dir, "multilingual")
    embedder = MultilingualE5Embedder(threads=threads)
    total, page, done, started = source.count(), 256, 0, time.time()
    for offset in range(0, total, page):
        batch = source.collection.get(offset=offset, limit=page, include=["metadatas", "documents"])
        have = set(target.collection.get(ids=batch["ids"], include=[])["ids"])
        rows = [r for r in zip(batch["ids"], batch["metadatas"], batch["documents"]) if r[0] not in have]
        if rows:
            ids, metas, docs = map(list, zip(*rows))
            target.collection.upsert(
                ids=ids, metadatas=metas, documents=docs, embeddings=embedder.embed_documents([d[:1200] for d in docs])
            )
            done += len(rows)
        if (offset // page) % 5 == 0 and done:
            left = (total - offset - page) * (time.time() - started) / done / 60
            print(f"{offset + page}/{total} (about {max(0, left):.0f} min left)", flush=True)
    stale = set(target.collection.get(include=[])["ids"]) - set(source.collection.get(include=[])["ids"])
    if stale:
        target.collection.delete(ids=list(stale))
    return target.count()


def main() -> None:
    cfg = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    print(f"Done: {sync(cfg, args.threads)} passages in {cfg.multilingual_index_dir}")


if __name__ == "__main__":
    main()
