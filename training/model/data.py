"""Corpus loading and next-token batch sampling for GOD training."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Sequence

import torch

from training.tokenizer.bpe import ByteBPETokenizer


def read_documents(path: str | Path) -> list[str]:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    documents = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if len(documents) < 2:
        raise ValueError("Corpus must contain at least two non-empty documents separated by blank lines.")
    return documents


def encode_documents(
    documents: Sequence[str],
    tokenizer: ByteBPETokenizer,
    block_size: int,
) -> list[list[int]]:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    encoded = [
        tokenizer.encode(document, add_bos=True, add_eos=True)
        for document in documents
    ]
    usable = [tokens for tokens in encoded if len(tokens) >= 2]
    if not usable:
        raise ValueError("Corpus produced no trainable token sequences.")
    if not any(len(tokens) >= block_size + 1 for tokens in usable):
        raise ValueError(
            f"No document contains at least {block_size + 1} tokens. "
            "Use a smaller block size or longer documents."
        )
    return usable


def sample_batch(
    sequences: Sequence[Sequence[int]],
    batch_size: int,
    block_size: int,
    *,
    rng: random.Random,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample independent windows; targets are inputs shifted by one token."""
    if batch_size <= 0 or block_size <= 0:
        raise ValueError("batch_size and block_size must be positive")
    eligible = [sequence for sequence in sequences if len(sequence) >= block_size + 1]
    if not eligible:
        raise ValueError("No sequence is long enough for the requested block size")

    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    for _ in range(batch_size):
        sequence = rng.choice(eligible)
        start = rng.randrange(0, len(sequence) - block_size)
        window = sequence[start : start + block_size + 1]
        inputs.append(window[:-1])
        targets.append(window[1:])

    return (
        torch.tensor(inputs, dtype=torch.long, device=device),
        torch.tensor(targets, dtype=torch.long, device=device),
    )
