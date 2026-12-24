from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from training.tokenizer.bpe import BASE_VOCAB_SIZE, ByteBPETokenizer, train_bpe


class ByteBPETokenizerTests(unittest.TestCase):
    def test_unicode_round_trip_including_portuguese_and_emoji(self) -> None:
        tokenizer = train_bpe(
            ["O GOD aprende português.", "Ação, coração, ciência e informação!", "Emoji: 😀 🚀 🏀"],
            vocab_size=300,
        )
        text = "Olá! Ação, coração, ciência, UTF-8 e emoji 😀🚀🏀"
        self.assertEqual(text, tokenizer.decode(tokenizer.encode(text)))

    def test_empty_text_and_empty_corpus(self) -> None:
        tokenizer = train_bpe([], vocab_size=BASE_VOCAB_SIZE)
        self.assertEqual([], tokenizer.encode(""))
        self.assertEqual("", tokenizer.decode([]))
        self.assertEqual("", tokenizer.decode(tokenizer.encode("")))

    def test_frequent_pair_is_merged_and_reduces_token_count(self) -> None:
        tokenizer = train_bpe(["aaaa", "aaaa", "aaaa"], vocab_size=BASE_VOCAB_SIZE + 1)
        self.assertEqual(1, len(tokenizer.merges))
        self.assertEqual(2, len(tokenizer.encode("aaaa")))
        self.assertEqual("aaaa", tokenizer.decode(tokenizer.encode("aaaa")))

    def test_document_boundaries_are_not_merged(self) -> None:
        tokenizer = train_bpe(["a", "b"], vocab_size=BASE_VOCAB_SIZE + 1)
        self.assertEqual([], list(tokenizer.merges))

    def test_training_is_deterministic(self) -> None:
        corpus = ["banana banana", "banana", "maçã e banana", "GOD 1.0"]
        first = train_bpe(corpus, vocab_size=320).to_dict()
        second = train_bpe(corpus, vocab_size=320).to_dict()
        self.assertEqual(first, second)

    def test_bos_and_eos_are_optional_and_skipped_by_default(self) -> None:
        tokenizer = train_bpe(["GOD"], vocab_size=BASE_VOCAB_SIZE)
        ids = tokenizer.encode("GOD", add_bos=True, add_eos=True)
        self.assertEqual(1, ids[0])
        self.assertEqual(2, ids[-1])
        self.assertEqual("GOD", tokenizer.decode(ids))
        self.assertIn("<|bos|>", tokenizer.decode([1], skip_special_tokens=False))

    def test_save_and_load_preserve_model(self) -> None:
        tokenizer = train_bpe(["português", "tokenizador", "GOD"], vocab_size=290)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "tokenizer.json"
            tokenizer.save(path)
            loaded = ByteBPETokenizer.load(path)
            self.assertEqual(tokenizer.to_dict(), loaded.to_dict())
            self.assertEqual("português 😀", loaded.decode(loaded.encode("português 😀")))

    def test_invalid_ids_are_rejected(self) -> None:
        tokenizer = train_bpe([], vocab_size=BASE_VOCAB_SIZE)
        with self.assertRaises(ValueError):
            tokenizer.decode([BASE_VOCAB_SIZE])
        with self.assertRaises(TypeError):
            tokenizer.decode([True])

    def test_invalid_model_merge_is_rejected(self) -> None:
        tokenizer = train_bpe([], vocab_size=BASE_VOCAB_SIZE)
        data = tokenizer.to_dict()
        data["vocab"] = list(data["vocab"]) + ["zz"]
        data["merges"] = [[4, 5, BASE_VOCAB_SIZE]]
        with self.assertRaises(ValueError):
            ByteBPETokenizer.from_dict(data)

    def test_invalid_training_arguments_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            train_bpe(["texto"], vocab_size=100)
        with self.assertRaises(ValueError):
            train_bpe(["texto"], vocab_size=261, min_frequency=1)


if __name__ == "__main__":
    unittest.main()
