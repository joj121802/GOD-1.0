"""Tests for safe local checkpoint loading."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

from training.model.config import TransformerConfig
from training.model.inference import load_model
from training.model.transformer import NexusTransformer
from training.model.identity import MODEL_ID, MODEL_NAME, MODEL_VERSION
from training.tokenizer.bpe import train_bpe


class InferenceLoadingTests(unittest.TestCase):
    def test_loads_checkpoint_when_tokenizer_hash_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            checkpoint_path = root / "model.pt"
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
            model = NexusTransformer(config)
            digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
            torch.save(
                {
                    "format": "god-transformer",
                    "format_version": 1,
                    "model_id": MODEL_ID,
                    "model_name": MODEL_NAME,
                    "model_version": MODEL_VERSION,
                    "model_config": config.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "tokenizer_sha256": digest,
                },
                checkpoint_path,
            )

            loaded, loaded_tokenizer = load_model(
                checkpoint_path, tokenizer_path, torch.device("cpu")
            )
            self.assertEqual(tokenizer.vocab_size, loaded_tokenizer.vocab_size)
            self.assertFalse(loaded.training)

    def test_rejects_tokenizer_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            checkpoint_path = root / "model.pt"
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
            model = NexusTransformer(config)
            torch.save(
                {
                    "format": "god-transformer",
                    "format_version": 1,
                    "model_id": MODEL_ID,
                    "model_name": MODEL_NAME,
                    "model_version": MODEL_VERSION,
                    "model_config": config.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "tokenizer_sha256": "0" * 64,
                },
                checkpoint_path,
            )
            with self.assertRaisesRegex(ValueError, "Tokenizer hash"):
                load_model(checkpoint_path, tokenizer_path, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
