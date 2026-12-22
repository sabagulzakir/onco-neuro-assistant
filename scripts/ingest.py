"""CLI script to parse MedQuAD XML files, generate BAAI embeddings, and populate ChromaDB."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

from src.config import get_settings
from src.dataset import process_medquad_directory, save_records_jsonl
from src.embeddings import BAAIEmbedder
from src.lexical import LexicalIndex
from src.vector_store import ChromaVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def run_ingestion(
    input_dir: Path,
    processed_output: Path,
    chroma_dir: Path,
    collection_name: str,
    model_name: str,
    batch_size: int,
    device: str,
    max_records: Optional[int] = None,
    reset: bool = False,
) -> int:
    """Process XML files, save JSONL, and index vectors into ChromaDB."""
    records = process_medquad_directory(input_dir, deduplicate=True, max_records=max_records)
    save_records_jsonl(records, processed_output)

    embedder = BAAIEmbedder(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
    )
    store = ChromaVectorStore(persist_dir=chroma_dir, collection_name=collection_name)
    if reset:
        logger.info("Resetting existing collection '%s'...", collection_name)
        store.reset_collection()

    count = store.upsert_records(records, embedder=embedder, batch_size=batch_size)
    LexicalIndex(get_settings().lexical_index_path).rebuild_from_store(store)
    logger.info("Check the documents, then run: python -m scripts.build_kb_manifest")
    return count


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ingest MedQuAD XML corpus into ChromaDB.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Path to directory containing MedQuAD XML files.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Ingest bundled sample XML files instead of the full MedQuAD directory.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Optional cap on number of QA pairs to ingest.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear and rebuild the ChromaDB collection before indexing.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir or (
        settings.sample_data_dir if args.sample else settings.medquad_data_dir
    )
    indexed = run_ingestion(
        input_dir=input_dir,
        processed_output=settings.processed_data_path,
        chroma_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        model_name=settings.embedding_model_name,
        batch_size=settings.embedding_batch_size,
        device=settings.embedding_device,
        max_records=args.max_records,
        reset=args.reset,
    )
    logger.info("Ingestion complete. Indexed %d MedQuAD QA pairs.", indexed)


if __name__ == "__main__":
    main()
