"""Runs the small int8 ONNX copies of the trained firewall models, without torch.

The copies are made by scripts/export_firewall_onnx.py. The free cloud uses them.
"""

from __future__ import annotations

import json
from pathlib import Path


class SmallModel:
    def __init__(self, folder: str | Path, max_length: int = 256, threads: int = 2) -> None:
        from tokenizers import Tokenizer

        from src.embeddings import onnx_session

        folder = Path(folder)
        labels = json.loads((folder / "config.json").read_text(encoding="utf-8"))["id2label"]
        self.id2label = {int(k): v for k, v in labels.items()}
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding()
        self.session = onnx_session(str(folder / "model.onnx"), threads)

    def __call__(self, texts: list[str]):
        """Returns the logits and the character offsets of every word piece."""
        import numpy as np

        encoded = self.tokenizer.encode_batch(list(texts))
        logits = self.session.run(None, {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        })[0]
        return logits, [e.offsets for e in encoded]


def is_small(folder: str | Path) -> bool:
    return (Path(folder) / "model.onnx").exists()


def pick_folder(folder: str, prefer_small: bool) -> str | None:
    """The trained model, or its small copy ("<folder>_onnx"). None when neither exists."""
    choices = [folder, f"{folder}_onnx"]
    if prefer_small:
        choices.reverse()
    return next((c for c in choices if (Path(c) / "config.json").exists()), None)
