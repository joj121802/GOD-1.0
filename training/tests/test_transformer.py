"""Unit tests for the GOD decoder-only Transformer."""

import unittest
from unittest.mock import patch

import torch

from training.model import GODTransformer, TransformerConfig


class TransformerConfigTests(unittest.TestCase):
    def test_rejects_invalid_head_dimensions(self):
        with self.assertRaises(ValueError):
            TransformerConfig(vocab_size=300, d_model=30, n_heads=8)

    def test_config_round_trip(self):
        config = TransformerConfig(vocab_size=300, d_model=32, n_heads=4, n_layers=2)
        self.assertEqual(TransformerConfig.from_dict(config.to_dict()), config)

    def test_rejects_unknown_config_fields(self):
        with self.assertRaises(ValueError):
            TransformerConfig.from_dict({"vocab_size": 300, "unexpected": True})


class GODTransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = TransformerConfig(
            vocab_size=300,
            d_model=32,
            n_heads=4,
            n_layers=2,
            d_ff=64,
            max_seq_len=16,
            dropout=0.0,
        )
        self.model = GODTransformer(self.config)

    def test_forward_shape(self):
        tokens = torch.randint(0, 300, (2, 7))
        logits, loss = self.model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 7, 300))
        self.assertIsNone(loss)

    def test_loss_and_gradients_are_finite(self):
        tokens = torch.randint(0, 300, (2, 7))
        logits, loss = self.model(tokens, targets=tokens)
        self.assertEqual(tuple(logits.shape), (2, 7, 300))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(grad).all().item() for grad in gradients))

    def test_future_tokens_cannot_change_previous_logits(self):
        self.model.eval()
        first = torch.tensor([[10, 11, 12, 13]])
        changed_future = torch.tensor([[10, 11, 99, 98]])
        with torch.no_grad():
            first_logits, _ = self.model(first)
            changed_logits, _ = self.model(changed_future)
        torch.testing.assert_close(first_logits[:, :2, :], changed_logits[:, :2, :])

    def test_generation_appends_requested_number_of_tokens(self):
        prompt = torch.tensor([[1, 7, 9]])
        generated = self.model.generate(prompt, max_new_tokens=4, temperature=1.0, top_k=20)
        self.assertEqual(tuple(generated.shape), (1, 7))
        self.assertTrue(torch.equal(generated[:, :3], prompt))
        self.assertTrue(torch.all((generated >= 0) & (generated < 300)).item())

    def test_generation_never_samples_pad_or_bos(self):
        prompt = torch.tensor([[1, 7, 9]])

        def checked_sample(probabilities, num_samples):
            self.assertEqual(1, num_samples)
            self.assertTrue(torch.all(probabilities[:, 0] == 0).item())
            self.assertTrue(torch.all(probabilities[:, 1] == 0).item())
            return torch.tensor([[2]])

        with patch("torch.multinomial", side_effect=checked_sample):
            generated = self.model.generate(
                prompt, max_new_tokens=1, eos_token_id=2
            )
        self.assertEqual(2, generated[0, -1].item())

    def test_generation_stops_after_eos(self):
        prompt = torch.tensor([[1, 7, 9]])
        with patch("torch.multinomial", return_value=torch.tensor([[2]])):
            generated = self.model.generate(
                prompt, max_new_tokens=5, eos_token_id=2
            )
        self.assertEqual((1, 4), tuple(generated.shape))
        self.assertEqual(2, generated[0, -1].item())

    def test_rejects_invalid_eos_id(self):
        with self.assertRaises(ValueError):
            self.model.generate(torch.tensor([[1]]), max_new_tokens=1, eos_token_id=300)

    def test_rejects_context_overflow(self):
        tokens = torch.randint(0, 300, (1, 17))
        with self.assertRaises(ValueError):
            self.model(tokens)

    def test_rejects_invalid_token_ids(self):
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[0, 300]]))


if __name__ == "__main__":
    unittest.main()
