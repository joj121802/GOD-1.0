"""Export a validated Nexus 1.0 checkpoint to ONNX for mobile inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.model.train import sha256_file

import torch

from training.model.inference import load_model
from training.model.identity import MODEL_ID, MODEL_NAME, MODEL_VERSION


class _LogitsOnly(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(input_ids)
        return logits


def export_onnx(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    output_path: str | Path,
    *,
    opset: int = 18,
) -> Path:
    if opset < 18:
        raise ValueError("GOD ONNX export requires opset 18 or newer")
    model, tokenizer = load_model(checkpoint_path, tokenizer_path, torch.device("cpu"))
    model.eval()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    sample_length = min(4, model.config.max_seq_len)
    sample_ids = torch.ones((1, sample_length), dtype=torch.long)

    export_model = _LogitsOnly(model).eval()
    torch.onnx.export(
        export_model,
        (sample_ids,),
        str(output),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "logits": {0: "batch", 1: "sequence"},
        },
        opset_version=opset,
        export_params=True,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx

    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)

    manifest = {
        "format": "god-onnx-model",
        "version": 1,
        "model_id": MODEL_ID,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "input_name": "input_ids",
        "output_name": "logits",
        "vocab_size": tokenizer.vocab_size,
        "max_seq_len": model.config.max_seq_len,
        "tokenizer_sha256": sha256_file(Path(tokenizer_path)),
        "onnx_sha256": sha256_file(output),
        "model_config": model.config.to_dict(),
    }
    manifest_path = output.with_suffix(output.suffix + ".json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta um checkpoint Nexus 1.0 validado para ONNX.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()
    try:
        output = export_onnx(args.checkpoint, args.tokenizer, args.output, opset=args.opset)
    except ImportError as error:
        parser.error("Instale as dependências de treinamento, incluindo onnx: " + str(error))
    print(f"Modelo ONNX validado: {output}")
    print("O arquivo exportado ainda precisa de teste de paridade e otimização no Android.")


if __name__ == "__main__":
    main()
