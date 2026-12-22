"""CLI script to fetch, clean, chunk, and upsert WHO, NHS, and MedlinePlus documents into ChromaDB."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.config import get_settings
from src.embeddings import BAAIEmbedder
from src.lexical import LexicalIndex
from src.trusted_sources import fetch_and_extract_trusted_sources, save_trusted_records_jsonl
from src.vector_store import ChromaVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Fetch and index WHO, NHS, and MedlinePlus documents into ChromaDB."
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=settings.processed_data_path.parent / "trusted_who_nhs_medlineplus.jsonl",
        help="Path to save extracted trusted-source JSONL chunks.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=900,
        help="Maximum characters per chunk.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=150,
        help="Overlap characters between adjacent chunks.",
    )
    args = parser.parse_args()

    records = fetch_and_extract_trusted_sources(
        max_chunk_chars=args.chunk_size,
        overlap_chars=args.overlap,
    )
    if not records:
        raise RuntimeError("No trusted-source records were extracted.")

    save_trusted_records_jsonl(records, args.output_jsonl)

    embedder = BAAIEmbedder(
        model_name=settings.embedding_model_name,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )
    store = ChromaVectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
    )
    upserted = store.upsert_records(
        records,
        embedder=embedder,
        batch_size=settings.embedding_batch_size,
    )
    LexicalIndex(settings.lexical_index_path).rebuild_from_store(store)
    logger.info("Later updates: python -m scripts.refresh_sources (checks every change before it is indexed)")
    logger.info(
        "Trusted sources ingestion complete: upserted=%d chunks | total_collection=%d",
        upserted,
        store.count(),
    )


if __name__ == "__main__":
    main()
