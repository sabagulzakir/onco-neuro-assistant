"""BAAI BGE embedding wrapper with normalized query and document encoding."""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from typing import Protocol, Sequence

logger = logging.getLogger(__name__)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def cached_hub_file(repo: str, filename: str) -> str:
    """Path of a Hugging Face file. Uses the local copy when there is one (fast, and works offline)."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, filename, local_files_only=True)
    except (OSError, ValueError):
        return hf_hub_download(repo, filename)


def onnx_session(path: str, threads: int = 4):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.enable_cpu_mem_arena = False  # keeps memory low between requests
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers used by the vector store and RAG pipeline."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of passage texts."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        ...


class BAAIEmbedder:
    """Lazy-loading wrapper around SentenceTransformer for BAAI BGE models."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str = "cpu",
        batch_size: int = 64,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model = None
        self._load_lock = threading.Lock()

    @property
    def model(self):
        """Lazily load the SentenceTransformer model on first use."""
        with self._load_lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model %s on device=%s", self.model_name, self.device)
                try:
                    # A cached copy loads without dozens of slow Hugging Face lookups (and works offline)
                    self._model = SentenceTransformer(self.model_name, device=self.device, local_files_only=True)
                except (OSError, ValueError):
                    self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def warm_up(self) -> None:
        """Load the model ahead of the first question. Failures are logged; the first question retries."""
        try:
            self.embed_query("warm up")
        except Exception as exc:
            logger.warning("Could not preload the embedding model: %s", exc)

    def _format_query(self, query: str) -> str:
        """Apply the BGE retrieval instruction prefix for BAAI BGE models."""
        cleaned = query.strip()
        if "bge" in self.model_name.lower() and not cleaned.startswith(BGE_QUERY_INSTRUCTION):
            return f"{BGE_QUERY_INSTRUCTION}{cleaned}"
        return cleaned

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized embeddings for a sequence of document strings."""
        if not texts:
            return []

        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding for a user query."""
        formatted = self._format_query(query)
        vector = self.model.encode(
            formatted,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)


class OnnxBGEEmbedder(BAAIEmbedder):
    """Torch-free BGE embedder using the model's official ONNX export.

    Produces the same CLS-pooled, L2-normalized vectors as SentenceTransformer, at a
    fraction of the memory, which lets the app run on small free hosting tiers.
    """

    MAX_LENGTH = 512

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64, **_: object) -> None:
        super().__init__(model_name=model_name, device="cpu", batch_size=batch_size)
        self._session = None
        self._tokenizer = None

    def _load(self) -> None:
        with self._load_lock:
            if self._session is None:
                self._load_session()

    def _load_session(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        logger.info("Loading ONNX embedding model %s", self.model_name)
        model_path = cached_hub_file(self.model_name, "onnx/model.onnx")
        tokenizer_path = cached_hub_file(self.model_name, "tokenizer.json")
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer.enable_truncation(max_length=self.MAX_LENGTH)
        self._tokenizer.enable_padding()
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        import numpy as np

        self._load()
        input_names = {i.name for i in self._session.get_inputs()}
        results: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            encodings = self._tokenizer.encode_batch(list(texts[start : start + self.batch_size]))
            feeds = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            }
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
            hidden = self._session.run(None, feeds)[0]
            cls = hidden[:, 0]
            if self.normalize_embeddings:
                cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)
            results.extend(cls.astype(float).tolist())
        return results

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts) if texts else []

    def embed_query(self, query: str) -> list[float]:
        return self._encode([self._format_query(query)])[0]


class MultilingualE5Embedder:
    """multilingual-e5-small, int8 ONNX (about 120 MB): understands Urdu, Roman Urdu and English.

    Used for direct Urdu search and by the multilingual input classifier.
    """

    def __init__(self, model_name: str = "Xenova/multilingual-e5-small", batch_size: int = 16, threads: int = 4) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.threads = threads
        self._session = None
        self._load_lock = threading.Lock()

    def _load(self) -> None:
        with self._load_lock:
            if self._session is not None:
                return
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(cached_hub_file(self.model_name, "tokenizer.json"))
            tokenizer.enable_truncation(max_length=256)
            tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
            self._tokenizer = tokenizer
            self._session = onnx_session(cached_hub_file(self.model_name, "onnx/model_quantized.onnx"), self.threads)

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        import numpy as np

        self._load()
        names = {i.name for i in self._session.get_inputs()}
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
        out: list = [None] * len(texts)
        for start in range(0, len(order), self.batch_size):
            batch = order[start : start + self.batch_size]
            enc = self._tokenizer.encode_batch([texts[i] for i in batch])
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64), "attention_mask": mask}
            if "token_type_ids" in names:
                feeds["token_type_ids"] = np.zeros_like(mask)
            hidden = self._session.run(None, feeds)[0]
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
            for i, vec in zip(batch, pooled):
                out[i] = vec.astype(float).tolist()
        return out

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([f"passage: {t}" for t in texts]) if texts else []

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        return self._encode([f"query: {q.strip()}" for q in queries]) if queries else []

    def embed_query(self, query: str) -> list[float]:
        return self.embed_queries([query])[0]


@lru_cache(maxsize=1)
def shared_multilingual_embedder() -> MultilingualE5Embedder:
    """One copy in memory for both Urdu search and the input guard."""
    return MultilingualE5Embedder()


def create_embedder(backend: str, model_name: str, device: str = "cpu", batch_size: int = 64) -> BAAIEmbedder:
    """Build the embedder selected by EMBEDDING_BACKEND."""
    if backend.strip().lower() == "onnx":
        return OnnxBGEEmbedder(model_name=model_name, batch_size=batch_size)
    return BAAIEmbedder(model_name=model_name, device=device, batch_size=batch_size)
