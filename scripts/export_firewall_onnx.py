"""Make small copies of the two trained firewall models that run without torch.

    python -m scripts.export_firewall_onnx

Each model becomes an int8 ONNX file of about 34 MB, small enough for GitHub and for the free cloud.
Needs: pip install onnx onnxscript
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification

MODELS = Path(__file__).resolve().parents[1] / "models"
JOBS = {"medshield_input": AutoModelForSequenceClassification, "medshield_phi": AutoModelForTokenClassification}


class Logits(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def export(name: str, model_class) -> None:
    source, target = MODELS / name, MODELS / f"{name}_onnx"
    target.mkdir(exist_ok=True)
    model = Logits(model_class.from_pretrained(str(source), attn_implementation="eager").eval())
    ids = torch.ones((2, 16), dtype=torch.long)
    names = ["input_ids", "attention_mask", "token_type_ids"]
    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "full.onnx"
        torch.onnx.export(
            model, (ids, ids, torch.zeros_like(ids)), str(full), input_names=names, output_names=["logits"],
            dynamic_axes={n: {0: "batch", 1: "length"} for n in names}, opset_version=17, dynamo=False,
        )
        quantize_dynamic(str(full), str(target / "model.onnx"), weight_type=QuantType.QInt8, per_channel=True)
    for extra in ("config.json", "tokenizer.json", "medshield.json"):
        if (source / extra).exists():
            shutil.copy(source / extra, target / extra)
    print(f"{target}: {(target / 'model.onnx').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    for job in JOBS.items():
        export(*job)
