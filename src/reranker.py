"""Cross-encoder reranker: reads the question and a passage together, which is slower but more exact."""

from __future__ import annotations

import logging
import threading
from typing import Sequence

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Small ONNX cross-encoder (int8, about 23 MB)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        onnx_file: str = "onnx/model_quint8_avx2.onnx",
        max_length: int = 256,
        threads: int = 4,
    ) -> None:
        self.model_name = model_name
        self.onnx_file = onnx_file
        self.max_length = max_length
        self.threads = threads
        self._session = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            from tokenizers import Tokenizer

            from src.embeddings import cached_hub_file, onnx_session

            tokenizer = Tokenizer.from_file(cached_hub_file(self.model_name, "tokenizer.json"))
            tokenizer.enable_truncation(max_length=self.max_length, strategy="only_second")
            tokenizer.enable_padding()
            self._tokenizer = tokenizer
            self._session = onnx_session(cached_hub_file(self.model_name, self.onnx_file), self.threads)

    def scores(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance score per passage (higher is better, not a probability)."""
        if not passages:
            return []
        import numpy as np

        self._load()
        encodings = self._tokenizer.encode_batch([(query[:500], p) for p in passages])
        feeds = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        names = {i.name for i in self._session.get_inputs()}
        logits = self._session.run(None, {k: v for k, v in feeds.items() if k in names})[0]
        return [float(x) for x in np.asarray(logits).reshape(-1)]
