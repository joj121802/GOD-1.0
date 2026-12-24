"""Build a small, reproducible Portuguese SFT subset from GigaVerbo-v2.

The upstream dataset is licensed Apache-2.0 according to its Hugging Face card.
This script streams selected subsets, filters by the publisher's quality scores,
validates chat roles, de-duplicates records, and creates a deterministic holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset

DATASET_ID = "Polygl0t/gigaverbo-v2-sft"
DATASET_LICENSE = "Apache-2.0 (as declared by the dataset card)"
QUOTAS = {
    "general": 8000,
    "code": 2000,
    "math": 1000,
    "rewriting": 1000,
    "summarization": 1000,
    "structured": 1000,
    "translation": 1000,
    "system_prompts": 1000,
}


def clean_messages(value: Any) -> list[dict[str, str]] | None:
    if not isinstance(value, list):
        return None
    cleaned: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            return None
        role, content = item.get("role"), item.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            return None
        content = content.strip()
        if not content:
            return None
        if role == "system" and cleaned:
            return None
        if role == "user" and cleaned and cleaned[-1]["role"] == "user":
            return None
        if role == "assistant" and (not cleaned or cleaned[-1]["role"] not in {"user", "assistant"}):
            return None
        cleaned.append({"role": role, "content": content})
    if not any(m["role"] == "user" for m in cleaned) or not any(m["role"] == "assistant" for m in cleaned):
        return None
    if cleaned[-1]["role"] != "assistant":
        return None
    return cleaned


def record_id(messages: list[dict[str, str]]) -> str:
    canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qwen-sft"))
    parser.add_argument("--min-score", type=float, default=4.0)
    parser.add_argument("--max-per-category", type=int, default=0,
                        help="Optional cap applied to each category quota.")
    parser.add_argument("--validation-percent", type=int, default=5)
    args = parser.parse_args()
    if not 0 <= args.validation_percent < 50:
        parser.error("--validation-percent must be between 0 and 49")
    if args.min_score < 1 or args.min_score > 5:
        parser.error("--min-score must be between 1 and 5")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.jsonl"
    valid_path = args.output_dir / "validation.jsonl"
    seen: set[str] = set()
    counts: dict[str, int] = {}
    total_train = total_valid = 0

    with train_path.open("w", encoding="utf-8") as train_out, valid_path.open("w", encoding="utf-8") as valid_out:
        for subset, quota in QUOTAS.items():
            target = min(quota, args.max_per_category) if args.max_per_category else quota
            accepted = 0
            stream = load_dataset(DATASET_ID, name=subset, split="train", streaming=True)
            for row in stream:
                if float(row.get("instruct_score", 0) or 0) < args.min_score:
                    continue
                if int(row.get("instruct_int_score", 0) or 0) < 4:
                    continue
                messages = clean_messages(row.get("messages"))
                if messages is None:
                    continue
                digest = record_id(messages)
                if digest in seen:
                    continue
                seen.add(digest)
                record = {
                    "messages": messages,
                    "source": DATASET_ID,
                    "subset": subset,
                    "source_record_sha256": digest,
                }
                line = json.dumps(record, ensure_ascii=False)
                # Stable split independent of iteration order.
                bucket = int(digest[:8], 16) % 100
                if bucket < args.validation_percent:
                    valid_out.write(line + "\n")
                    total_valid += 1
                else:
                    train_out.write(line + "\n")
                    total_train += 1
                accepted += 1
                if accepted >= target:
                    break
            counts[subset] = accepted
            print(f"{subset}: {accepted}/{target} exemplos aceitos")

    if total_train == 0 or total_valid == 0:
        raise SystemExit("Dataset vazio ou sem exemplos suficientes para treino/validação.")

    manifest = {
        "dataset": DATASET_ID,
        "license_declared_by_dataset_card": DATASET_LICENSE,
        "quality_filter": {"instruct_score_gte": args.min_score, "instruct_int_score_gte": 4},
        "quotas": QUOTAS,
        "accepted_by_subset": counts,
        "train_examples": total_train,
        "validation_examples": total_valid,
        "validation_percent_target": args.validation_percent,
        "deduplication": "SHA-256 of canonical messages JSON",
        "note": (
            "The dataset card describes synthetic assistant responses derived from prompts "
            "collected from multiple public sources. Review upstream provenance and applicable "
            "third-party rights before redistributing derived weights or dataset copies."
        ),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Concluído: {total_train} treino, {total_valid} validação.")
    print(f"Manifesto: {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
