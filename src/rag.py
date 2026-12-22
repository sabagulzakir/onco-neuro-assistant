"""RAG retrieval pipeline: query embedding, ChromaDB search, relevance filtering, and source formatting."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol, Sequence

from src.embeddings import EmbeddingProvider
from src.lexical import LexicalIndex, open_synced_index
from src.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

CANDIDATE_POOL = 25  # results taken from each search before merging
RERANK_POOL = 15
RRF_K = 60  # usual constant for reciprocal rank fusion


@dataclass(slots=True)
class RetrievedSource:
    """Single retrieved medical knowledge item with relevance score and metadata."""

    record_id: str
    question: str
    answer: str
    focus: str
    source: str
    url: str
    qtype: str
    semantic_group: str
    similarity_score: float
    document_text: str
    title: str = ""

    def resolved_title(self) -> str:
        """Return document title, falling back to focus or question."""
        return (self.title or self.focus or self.question).strip()

    def supporting_excerpt(self, max_chars: int = 280) -> str:
        """Return a concise supporting excerpt from the retrieved passage."""
        text = (self.answer or "").strip()
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."

    def to_dict(self) -> dict[str, object]:
        """Serialize source metadata for API responses and UI rendering."""
        return {
            "record_id": self.record_id,
            "title": self.resolved_title(),
            "question": self.question,
            "answer": self.answer,
            "snippet": self.supporting_excerpt(),
            "focus": self.focus,
            "source": self.source,
            "url": self.url,
            "qtype": self.qtype,
            "semantic_group": self.semantic_group,
            "similarity_score": round(self.similarity_score, 4),
        }


@dataclass(slots=True)
class RAGResult:
    """Output of the retrieval stage before LLM response generation."""

    query: str
    sources: list[RetrievedSource] = field(default_factory=list)
    has_relevant_context: bool = False
    context_block: str = ""
    top_score: float = 0.0


class Reranker(Protocol):
    def scores(self, query: str, passages: Sequence[str]) -> list[float]: ...


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(float(y) * float(y) for y in b))
    return max(0.0, min(1.0, float(dot / norm))) if norm else 0.0


def _to_source(rec_id: str, document: Optional[str], meta: Optional[dict], score: float) -> RetrievedSource:
    meta = meta or {}
    return RetrievedSource(
        record_id=str(meta.get("record_id") or rec_id),
        question=str(meta.get("question") or ""),
        answer=str(meta.get("answer") or ""),
        focus=str(meta.get("focus") or ""),
        source=str(meta.get("source") or "MedQuAD"),
        url=str(meta.get("url") or ""),
        qtype=str(meta.get("qtype") or "general"),
        semantic_group=str(meta.get("semantic_group") or ""),
        similarity_score=score,
        document_text=str(document or ""),
        title=str(meta.get("title") or meta.get("focus") or ""),
    )


class RAGPipeline:
    """Coordinates query embedding, vector retrieval, relevance checking, and context assembly."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedder: EmbeddingProvider,
        top_k: int = 5,
        relevance_threshold: float = 0.45,
        lexical: Optional[LexicalIndex] = None,
        reranker: Optional[Reranker] = None,
        multilingual: Optional[tuple[ChromaVectorStore, EmbeddingProvider]] = None,
        multilingual_threshold: float = 0.8,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
        self.lexical = lexical
        self.reranker = reranker
        self.multilingual = multilingual
        self.multilingual_threshold = multilingual_threshold

    @staticmethod
    def distance_to_similarity(distance: float) -> float:
        """Convert Chroma cosine distance (0=identical, 2=opposite) to [0, 1] similarity."""
        similarity = 1.0 - float(distance)
        return max(0.0, min(1.0, similarity))

    @staticmethod
    def format_context_block(sources: list[RetrievedSource]) -> str:
        """Format retrieved MedQuAD passages into numbered citations for the LLM."""
        if not sources:
            return ""

        sections: list[str] = []
        for idx, src in enumerate(sources, start=1):
            header = f"[Source {idx}] Title: {src.resolved_title()} | Organization: {src.source or 'MedQuAD'}"
            if src.focus:
                header += f" | Topic: {src.focus}"
            if src.qtype:
                header += f" | Type: {src.qtype}"
            header += f" | Relevance: {src.similarity_score:.2f}"

            lines = [
                header,
                f"Matched Question: {src.question}",
                f"Reference Answer: {src.answer}",
            ]
            if src.url:
                lines.append(f"URL: {src.url}")
            sections.append("\n".join(lines))

        return "\n\n---\n\n".join(sections)

    def _add_keyword_matches(
        self,
        query: str,
        query_embedding: list[float],
        dense: list[RetrievedSource],
        pool: int,
        qtype_filter: Optional[str],
    ) -> list[RetrievedSource]:
        """Merge vector and keyword results with reciprocal rank fusion."""
        try:
            keyword_ids = self.lexical.search(query, top_k=pool, qtype=qtype_filter)
        except Exception as exc:  # search must keep working if the keyword file is locked or damaged
            logger.warning("Keyword search failed, using vector search only: %s", exc)
            return dense
        by_id = {s.record_id: s for s in dense}
        missing = [i for i in keyword_ids if i not in by_id]
        if missing:
            batch = self.vector_store.collection.get(ids=missing, include=["documents", "metadatas", "embeddings"])
            for rec_id, doc, meta, emb in zip(batch["ids"], batch["documents"], batch["metadatas"], batch["embeddings"]):
                by_id[rec_id] = _to_source(rec_id, doc, meta, _cosine(query_embedding, emb))
        rank: dict[str, float] = {}
        for ids in ([s.record_id for s in dense], keyword_ids):
            for position, rec_id in enumerate(ids):
                rank[rec_id] = rank.get(rec_id, 0.0) + 1.0 / (RRF_K + position)
        return [by_id[i] for i in sorted(rank, key=rank.get, reverse=True) if i in by_id]

    def _retrieve_multilingual(self, query: str, original: str, k: int, qtype_filter: Optional[str]) -> RAGResult:
        store, embedder = self.multilingual
        where = {"qtype": qtype_filter.lower()} if qtype_filter else None
        raw = store.query(query_embedding=embedder.embed_query(original), top_k=k, where=where)
        rows = zip(*((raw.get(name) or [[]])[0] for name in ("ids", "documents", "metadatas", "distances")))
        found = [_to_source(i, d, m, self.distance_to_similarity(dist)) for i, d, m, dist in rows]
        kept = [s for s in found if s.similarity_score >= self.multilingual_threshold]
        return RAGResult(
            query=query,
            sources=kept,
            has_relevant_context=bool(kept),
            context_block=self.format_context_block(kept),
            top_score=round(max((s.similarity_score for s in found), default=0.0), 4),
        )

    def _rerank(self, query: str, sources: list[RetrievedSource]) -> list[RetrievedSource]:
        try:
            scores = self.reranker.scores(query, [f"{s.question} {s.answer}"[:1500] for s in sources])
        except Exception as exc:
            logger.warning("Reranker failed, keeping the search order: %s", exc)
            return sources
        return [s for _, s in sorted(zip(scores, sources), key=lambda pair: pair[0], reverse=True)]

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        relevance_threshold: Optional[float] = None,
        qtype_filter: Optional[str] = None,
        original: Optional[str] = None,
    ) -> RAGResult:
        """Retrieve relevant records. With `original` (Urdu / Roman Urdu text), search the multilingual index."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must not be empty.")

        k = top_k if top_k is not None else self.top_k
        threshold = (
            relevance_threshold
            if relevance_threshold is not None
            else self.relevance_threshold
        )

        if original and self.multilingual is not None:
            return self._retrieve_multilingual(cleaned_query, original, k, qtype_filter)

        query_embedding = self.embedder.embed_query(cleaned_query)
        hybrid = self.lexical is not None or self.reranker is not None
        pool = max(CANDIDATE_POOL, k) if hybrid else k
        where = {"qtype": qtype_filter.lower()} if qtype_filter else None
        raw = self.vector_store.query(query_embedding=query_embedding, top_k=pool, where=where)
        rows = zip(*((raw.get(name) or [[]])[0] for name in ("ids", "documents", "metadatas", "distances")))
        found = [_to_source(i, d, m, self.distance_to_similarity(dist)) for i, d, m, dist in rows]
        top_score = max((s.similarity_score for s in found), default=0.0)

        if self.lexical is not None:
            found = self._add_keyword_matches(cleaned_query, query_embedding, found, pool, qtype_filter)
        # The meaning threshold applies to every candidate, so keywords alone cannot let an off-topic passage in
        candidates = [s for s in found if s.similarity_score >= threshold]
        if self.reranker is not None and len(candidates) > 1:
            candidates = self._rerank(cleaned_query, candidates[:RERANK_POOL])
        candidates = candidates[:k]
        context_block = self.format_context_block(candidates)

        return RAGResult(
            query=cleaned_query,
            sources=candidates,
            has_relevant_context=len(candidates) > 0,
            context_block=context_block,
            top_score=round(top_score, 4),
        )


def build_rag_pipeline(cfg, store: ChromaVectorStore, embedder: EmbeddingProvider) -> RAGPipeline:
    """Build the pipeline from Settings. A search upgrade that cannot start is skipped, not fatal."""
    lexical = reranker = multilingual = None
    if cfg.hybrid_search:
        try:
            lexical = open_synced_index(cfg.lexical_index_path, store)
        except Exception as exc:
            logger.warning("Keyword search is off: %s", exc)
    if cfg.rerank:
        from src.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
    if cfg.multilingual_search and (Path(cfg.multilingual_index_dir) / "chroma.sqlite3").exists():
        from src.embeddings import shared_multilingual_embedder

        index = ChromaVectorStore(cfg.multilingual_index_dir, "multilingual")
        if index.count():
            multilingual = (index, shared_multilingual_embedder())
    return RAGPipeline(
        vector_store=store,
        embedder=embedder,
        top_k=cfg.rag_top_k,
        relevance_threshold=cfg.rag_relevance_threshold,
        lexical=lexical,
        reranker=reranker,
        multilingual=multilingual,
        multilingual_threshold=cfg.multilingual_threshold,
    )
