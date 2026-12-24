"""Command-line trainer for the GOD 1.0 byte-level BPE vocabulary."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from .bpe import train_bpe


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina um vocabulário BPE em bytes para o GOD 1.0.")
    parser.add_argument("--input", required=True, type=Path, help="Arquivo TXT UTF-8 com o corpus.")
    parser.add_argument("--output", required=True, type=Path, help="Caminho do JSON do tokenizador.")
    parser.add_argument("--vocab-size", type=int, default=512, help="Tamanho-alvo do vocabulário (mínimo 260).")
    parser.add_argument("--min-frequency", type=int, default=2, help="Frequência mínima para criar um merge.")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Arquivo de entrada não encontrado: {args.input}")
    text = args.input.read_text(encoding="utf-8")
    documents = [part for part in re.split(r"\n\s*\n", text) if part]
    if not documents:
        parser.error("O corpus está vazio.")

    tokenizer = train_bpe(documents, args.vocab_size, min_frequency=args.min_frequency)
    tokenizer.save(args.output)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"Tokenizador salvo: {args.output}")
    print(f"Vocabulário: {tokenizer.vocab_size} tokens")
    print(f"Merges aprendidos: {len(tokenizer.merges)}")
    print(f"SHA-256: {digest}")
    print("Observação: isso treina somente o tokenizador, não o modelo de linguagem.")


if __name__ == "__main__":
    main()
