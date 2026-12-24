"""Tests for GOD conversation corpus formatting."""

import json
import tempfile
import unittest
from pathlib import Path

from training.data.format_chat_jsonl import convert_jsonl, format_conversation


class ChatFormattingTests(unittest.TestCase):
    def test_formats_user_assistant_turns(self):
        record = {
            "messages": [
                {"role": "system", "content": "Seja claro."},
                {"role": "user", "content": "Oi!"},
                {"role": "assistant", "content": "Olá!"},
                {"role": "user", "content": "Tudo bem?"},
                {"role": "assistant", "content": "Tudo certo."},
            ]
        }
        self.assertEqual(
            "Instruções: Seja claro.\nVocê: Oi!\nGOD: Olá!\nVocê: Tudo bem?\nGOD: Tudo certo.",
            format_conversation(record),
        )

    def test_rejects_unanswered_user_message(self):
        with self.assertRaisesRegex(ValueError, "unanswered user"):
            format_conversation({"messages": [{"role": "user", "content": "Oi"}]})

    def test_rejects_assistant_without_user(self):
        with self.assertRaisesRegex(ValueError, "must follow a user"):
            format_conversation({"messages": [{"role": "assistant", "content": "Olá"}]})

    def test_rejects_system_only_record(self):
        with self.assertRaisesRegex(ValueError, "no user/assistant exchange"):
            format_conversation({"messages": [{"role": "system", "content": "Seja claro"}]})

    def test_rejects_non_object_record(self):
        with self.assertRaisesRegex(ValueError, "JSON object"):
            format_conversation(["not", "an", "object"])

    def test_converts_jsonl_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            output = root / "corpus.txt"
            record = {"messages": [
                {"role": "user", "content": "Oi"},
                {"role": "assistant", "content": "Olá"},
            ]}
            source.write_text(json.dumps(record) + "\n", encoding="utf-8")
            self.assertEqual(1, convert_jsonl(source, output))
            self.assertEqual("Você: Oi\nGOD: Olá\n", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
