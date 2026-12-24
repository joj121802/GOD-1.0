"""ONNX export tests for the GOD mobile model path."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from training.model.config import TransformerConfig
from training.model.export_onnx import export_onnx
from training.model.transformer import GODTransformer
from training.tokenizer.bpe import train_bpe


class OnnxExportTests(unittest.TestCase):
    def test_exports_valid_dynamic_sequence_model(self):
        import onnx

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            checkpoint_path = root / "model.pt"
            output_path = root / "model.onnx"
            tokenizer = train_bpe(["hello world", "hello GOD"], vocab_size=270)
            tokenizer.save(tokenizer_path)
            config = TransformerConfig(
                vocab_size=tokenizer.vocab_size,
                d_model=32,
                n_heads=4,
                n_layers=1,
                d_ff=64,
                max_seq_len=16,
                dropout=0.0,
            )
            model = GODTransformer(config)
            torch.save(
                {
                    "format": "god-transformer",
                    "format_version": 1,
                    "model_config": config.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                },
                checkpoint_path,
            )

            result = export_onnx(checkpoint_path, tokenizer_path, output_path)
            self.assertTrue(result.is_file())
            manifest_path = result.with_suffix(result.suffix + ".json")
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual("god-onnx-model", manifest["format"])
            self.assertEqual(tokenizer.vocab_size, manifest["vocab_size"])
            self.assertEqual(64, len(manifest["onnx_sha256"]))
            graph = onnx.load(str(result))
            onnx.checker.check_model(graph)
            self.assertEqual("input_ids", graph.graph.input[0].name)
            self.assertEqual("logits", graph.graph.output[0].name)


if __name__ == "__main__":
    unittest.main()
