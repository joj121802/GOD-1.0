"""Tests for held-out evaluation metrics."""

import unittest

import torch

from training.model.config import TransformerConfig
from training.model.evaluate import evaluate_sequences
from training.model.transformer import GODTransformer


class EvaluationTests(unittest.TestCase):
    def test_counts_every_next_token_without_crossing_documents(self):
        config = TransformerConfig(
            vocab_size=300,
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            max_seq_len=2,
            dropout=0.0,
        )
        model = GODTransformer(config)
        metrics = evaluate_sequences(
            model,
            [[1, 10, 11, 2], [1, 12, 13, 2]],
            torch.device("cpu"),
        )
        self.assertEqual(6, metrics["tokens_evaluated"])
        self.assertTrue(torch.isfinite(torch.tensor(metrics["average_loss"])).item())
        self.assertGreater(metrics["perplexity"], 0)

    def test_rejects_empty_evaluation_data(self):
        config = TransformerConfig(
            vocab_size=300,
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            max_seq_len=8,
            dropout=0.0,
        )
        model = GODTransformer(config)
        with self.assertRaises(ValueError):
            evaluate_sequences(model, [], torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
