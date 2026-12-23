"""ChromaDB persistent vector database integration for MedQuAD records."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.dataset import MedQuADRecord
from src.embeddings import EmbeddingProvider

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """Wrapper around ChromaDB collection for storing and querying MedQuAD QA pairs."""

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: str = "medquad_qa",
        client: Optional[Any] = None,
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        if client is not None:
            self.client = client
        elif persist_dir is not None:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=str(persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        else:
            self.client = chromadb.EphemeralClient(
                settings=ChromaSettings(anonymized_telemetry=False)
            )

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return total number of indexed records in the collection."""
        return self.collection.count()

    def question_types(self, focus: str) -> set[str]:
        """Kinds of question the knowledge base can answer about one topic, for example causes and treatment."""
        found = self.collection.get(where={"focus": focus}, include=["metadatas"], limit=300)
        return {str(m.get("qtype") or "") for m in found.get("metadatas") or []}

    def reset_collection(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_records(
        self,
        records: Sequence[MedQuADRecord],
        embedder: EmbeddingProvider,
        batch_size: int = 64,
    ) -> int:
        """Embed and upsert MedQuADRecord items into ChromaDB in batches."""
        if not records:
            return 0

        total_upserted = 0
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            ids = [rec.record_id for rec in batch]
            documents = [rec.to_embedding_text() for rec in batch]
            metadatas = [rec.to_metadata() for rec in batch]
            embeddings = embedder.embed_documents(documents)

            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            total_upserted += len(batch)
            logger.debug("Upserted %d / %d records", total_upserted, len(records))

        logger.info(
            "Upserted %d records into Chroma collection '%s' (total=%d).",
            total_upserted,
            self.collection_name,
            self.count(),
        )
        return total_upserted

    def query(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        where: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Query the ChromaDB collection with a precomputed query embedding."""
        available = self.count()
        if available == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        n_results = min(max(1, top_k), available)
        kwargs: dict[str, Any] = {
            "query_embeddings": [list(query_embedding)],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        return self.collection.query(**kwargs)
