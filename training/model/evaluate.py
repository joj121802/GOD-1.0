"""Evaluate a trained GOD checkpoint on a separate held-out corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import torch

from training.model.inference import load_model
from training.tokenizer.bpe import ByteBPETokenizer
from training.model.data import read_documents


@torch.no_grad()
def evaluate_sequences(
    model: torch.nn.Module,
    sequences: list[list[int]],
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    block_size = model.config.max_seq_len

    for sequence in sequences:
        for start in range(0, len(sequence) - 1, block_size):
            window = sequence[start : start + block_size + 1]
            if len(window) < 2:
                continue
            inputs = torch.tensor([window[:-1]], dtype=torch.long, device=device)
            targets = torch.tensor([window[1:]], dtype=torch.long, device=device)
            _, loss = model(inputs, targets)
            assert loss is not None
            token_count = targets.numel()
            total_loss += float(loss.item()) * token_count
            total_tokens += token_count

    if total_tokens == 0:
        raise ValueError("Evaluation corpus contains no next-token targets.")
    average_loss = total_loss / total_tokens
    try:
        perplexity = math.exp(average_loss)
    except OverflowError:
        perplexity = float("inf")
    return {
        "tokens_evaluated": total_tokens,
        "average_loss": average_loss,
        "perplexity": perplexity,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia um checkpoint GOD em corpus separado.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--corpus-source", required=True)
    parser.add_argument("--corpus-license", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if not args.corpus_source.strip() or not args.corpus_license.strip():
        parser.error("--corpus-source e --corpus-license não podem ficar vazios.")
    if not args.corpus.is_file():
        parser.error("Arquivo de avaliação não encontrado.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA foi solicitada, mas não está disponível.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    model, tokenizer = load_model(args.checkpoint, args.tokenizer, device)
    documents = read_documents(args.corpus)
    sequences = [
        tokenizer.encode(document, add_bos=True, add_eos=True)
        for document in documents
    ]
    metrics = evaluate_sequences(model, sequences, device)
    report = {
        "format": "god-evaluation-report",
        "version": 1,
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "corpus_sha256": sha256_file(args.corpus),
        "corpus_source": args.corpus_source,
        "corpus_license": args.corpus_license,
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Tokens avaliados: {metrics['tokens_evaluated']}")
    print(f"Loss média: {metrics['average_loss']:.4f}")
    print(f"Perplexity: {metrics['perplexity']:.4f}")
    print(f"Relatório: {args.output}")


if __name__ == "__main__":
    main()
