"""Convert message-based JSONL conversations to GOD's training text format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def format_conversation(record: dict[str, Any]) -> str:
    if not isinstance(record, dict):
        raise ValueError("Each JSONL line must be a JSON object.")
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Each JSONL record must contain a non-empty messages array.")

    lines: list[str] = []
    pending_user: str | None = None
    exchange_count = 0
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Every message must be a JSON object.")
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Every message must have non-empty string content.")
        content = content.strip()

        if role == "system":
            if pending_user is not None or lines:
                raise ValueError("System messages are only supported at the start of a conversation.")
            lines.append(f"Instruções: {content}")
        elif role == "user":
            if pending_user is not None:
                raise ValueError("A user message must be followed by an assistant response.")
            pending_user = content
        elif role == "assistant":
            if pending_user is None:
                raise ValueError("An assistant response must follow a user message.")
            lines.append(f"Você: {pending_user}\nGOD: {content}")
            pending_user = None
            exchange_count += 1
        else:
            raise ValueError(f"Unsupported message role: {role!r}")

    if pending_user is not None:
        raise ValueError("Conversation ends with an unanswered user message.")
    if exchange_count == 0:
        raise ValueError("Conversation contains no user/assistant exchange.")
    return "\n".join(lines)


def convert_jsonl(input_path: Path, output_path: Path) -> int:
    conversations: list[str] = []
    with input_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                conversations.append(format_conversation(record))
            except (json.JSONDecodeError, ValueError) as error:
                raise ValueError(f"Invalid conversation at line {line_number}: {error}") from error

    if not conversations:
        raise ValueError("Input JSONL contains no conversations.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(conversations) + "\n", encoding="utf-8")
    return len(conversations)


def main() -> None:
    parser = argparse.ArgumentParser(description="Converte conversas JSONL para corpus de texto do GOD.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("Arquivo JSONL não encontrado.")
    try:
        count = convert_jsonl(args.input, args.output)
    except ValueError as error:
        parser.error(str(error))
    print(f"Conversas convertidas: {count}")
    print(f"Corpus salvo em: {args.output}")


if __name__ == "__main__":
    main()
