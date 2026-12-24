"""Tests for corpus preparation and next-token batch sampling."""

import random
import unittest

import torch

from training.model.data import encode_documents, sample_batch
from training.tokenizer.bpe import train_bpe


class ModelDataTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = train_bpe(["abc abc", "def def"], vocab_size=270)

    def test_encode_adds_bos_and_eos(self):
        sequences = encode_documents(["abc abc"], self.tokenizer, block_size=2)
        self.assertEqual(1, sequences[0][0])
        self.assertEqual(2, sequences[0][-1])

    def test_sample_batch_shifts_targets_by_one(self):
        source = [1, 10, 11, 12, 2]
        inputs, targets = sample_batch(
            [source], batch_size=4, block_size=3, rng=random.Random(4)
        )
        self.assertEqual((4, 3), tuple(inputs.shape))
        self.assertEqual((4, 3), tuple(targets.shape))
        for row in range(4):
            combined = torch.cat((inputs[row], targets[row, -1:]))
            self.assertTrue(torch.equal(combined[1:], targets[row]))

    def test_rejects_too_short_sequences(self):
        with self.assertRaises(ValueError):
            sample_batch([[1, 2]], batch_size=1, block_size=4, rng=random.Random(1))

    def test_rejects_empty_documents_after_encoding(self):
        with self.assertRaises(ValueError):
            encode_documents([""], self.tokenizer, block_size=2)


if __name__ == "__main__":
    unittest.main()
