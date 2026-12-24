"""Deterministic byte-level BPE tokenizer for GOD 1.0.

The first 4 IDs are reserved special tokens. IDs 4..259 represent every
possible byte. Learned tokens are appended in merge order, making the model
portable and fully reversible for valid UTF-8 input.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

FORMAT_NAME = "god-byte-bpe"
FORMAT_VERSION = 1
SPECIAL_TOKENS = ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")
SPECIAL_IDS = {name: index for index, name in enumerate(SPECIAL_TOKENS)}
BYTE_OFFSET = len(SPECIAL_TOKENS)
BASE_VOCAB_SIZE = BYTE_OFFSET + 256
MAX_VOCAB_SIZE = 1_000_000


def _merge_pair(sequence: list[int], pair: tuple[int, int], result_id: int) -> list[int]:
    """Replace all non-overlapping occurrences of pair from left to right."""
    merged: list[int] = []
    index = 0
    while index < len(sequence):
        if (
            index + 1 < len(sequence)
            and sequence[index] == pair[0]
            and sequence[index + 1] == pair[1]
        ):
            merged.append(result_id)
            index += 2
        else:
            merged.append(sequence[index])
            index += 1
    return merged


def _token_bytes(token: str) -> bytes:
    if not isinstance(token, str) or not token or len(token) % 2:
        raise ValueError("Cada token de bytes deve ser um hexadecimal não vazio e de tamanho par.")
    try:
        value = bytes.fromhex(token)
    except ValueError as error:
        raise ValueError(f"Token hexadecimal inválido: {token!r}") from error
    if value.hex() != token:
        raise ValueError("Tokens hexadecimais devem usar letras minúsculas e formato canônico.")
    return value


class ByteBPETokenizer:
    """Portable byte-level BPE encoder/decoder."""

    def __init__(self, vocab: Sequence[str], merges: Sequence[Sequence[int]]) -> None:
        self.vocab = tuple(vocab)
        self.merges = tuple(tuple(rule) for rule in merges)
        self._validate()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _validate(self) -> None:
        if len(self.vocab) < BASE_VOCAB_SIZE:
            raise ValueError(f"O vocabulário precisa ter pelo menos {BASE_VOCAB_SIZE} entradas.")
        if len(self.vocab) > MAX_VOCAB_SIZE:
            raise ValueError("Vocabulário excede o limite de segurança.")
        if self.vocab[:BYTE_OFFSET] != SPECIAL_TOKENS:
            raise ValueError("Os quatro tokens especiais precisam ocupar os IDs 0 a 3, nesta ordem.")
        expected_bytes = tuple(f"{value:02x}" for value in range(256))
        if self.vocab[BYTE_OFFSET:BASE_VOCAB_SIZE] != expected_bytes:
            raise ValueError("Os IDs 4 a 259 precisam representar os bytes 00 a ff, em ordem.")
        for token in self.vocab[BASE_VOCAB_SIZE:]:
            _token_bytes(token)
        if len(self.vocab) != BASE_VOCAB_SIZE + len(self.merges):
            raise ValueError("Cada regra BPE precisa corresponder a exatamente uma entrada do vocabulário.")

        seen_pairs: set[tuple[int, int]] = set()
        for index, rule in enumerate(self.merges):
            if len(rule) != 3 or any(type(value) is not int for value in rule):
                raise ValueError("Cada merge deve conter três IDs inteiros: esquerdo, direito e resultado.")
            left_id, right_id, result_id = rule
            expected_result_id = BASE_VOCAB_SIZE + index
            if result_id != expected_result_id:
                raise ValueError("IDs de resultado dos merges precisam seguir a ordem do vocabulário.")
            if not (BYTE_OFFSET <= left_id < result_id and BYTE_OFFSET <= right_id < result_id):
                raise ValueError("Um merge só pode combinar tokens de bytes já existentes.")
            if self.vocab[result_id] != self.vocab[left_id] + self.vocab[right_id]:
                raise ValueError("O token resultante não corresponde à concatenação dos tokens de origem.")
            pair = (left_id, right_id)
            if pair in seen_pairs:
                raise ValueError("A mesma dupla de tokens não pode aparecer duas vezes na lista de merges.")
            seen_pairs.add(pair)

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Encode text into token IDs. All Unicode text is covered by UTF-8 bytes."""
        if not isinstance(text, str):
            raise TypeError("encode espera uma string.")
        if not isinstance(add_bos, bool) or not isinstance(add_eos, bool):
            raise TypeError("add_bos e add_eos precisam ser booleanos.")

        tokens = [value + BYTE_OFFSET for value in text.encode("utf-8")]
        for left_id, right_id, result_id in self.merges:
            tokens = _merge_pair(tokens, (left_id, right_id), result_id)
        if add_bos:
            tokens.insert(0, SPECIAL_IDS["<|bos|>"])
        if add_eos:
            tokens.append(SPECIAL_IDS["<|eos|>"])
        return tokens

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        """Decode IDs back to text; malformed UTF-8 sequences raise ValueError."""
        if not isinstance(skip_special_tokens, bool):
            raise TypeError("skip_special_tokens precisa ser booleano.")
        output = bytearray()
        for token_id in token_ids:
            if type(token_id) is not int:
                raise TypeError("IDs de token precisam ser inteiros.")
            if token_id < 0 or token_id >= len(self.vocab):
                raise ValueError(f"ID de token fora do vocabulário: {token_id}")
            if token_id < BYTE_OFFSET:
                if not skip_special_tokens:
                    output.extend(self.vocab[token_id].encode("utf-8"))
            else:
                output.extend(_token_bytes(self.vocab[token_id]))
        try:
            return output.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise ValueError("A sequência de tokens não forma texto UTF-8 válido.") from error

    def to_dict(self) -> dict[str, object]:
        return {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "special_tokens": {
                "<|pad|>": 0,
                "<|bos|>": 1,
                "<|eos|>": 2,
                "<|unk|>": 3,
            },
            "vocab": list(self.vocab),
            "merges": [list(rule) for rule in self.merges],
        }

    @classmethod
    def from_dict(cls, data: object) -> "ByteBPETokenizer":
        if not isinstance(data, dict):
            raise ValueError("O arquivo do tokenizador precisa conter um objeto JSON.")
        if data.get("format") != FORMAT_NAME or data.get("version") != FORMAT_VERSION:
            raise ValueError("Formato ou versão de tokenizador não suportados.")
        expected_special = {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2, "<|unk|>": 3}
        if data.get("special_tokens") != expected_special:
            raise ValueError("Mapa de tokens especiais incompatível.")
        vocab = data.get("vocab")
        merges = data.get("merges")
        if not isinstance(vocab, list) or not isinstance(merges, list):
            raise ValueError("O JSON precisa conter listas 'vocab' e 'merges'.")
        return cls(vocab, merges)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def train_bpe(
    corpus: Sequence[str],
    vocab_size: int = 512,
    *,
    min_frequency: int = 2,
) -> ByteBPETokenizer:
    """Train deterministic BPE merges from independent text documents.

    Ties are resolved by the numeric (left_id, right_id) pair. Documents are
    never concatenated, so a merge cannot be learned across document borders.
    """
    if isinstance(corpus, (str, bytes)) or not isinstance(corpus, Sequence):
        raise TypeError("corpus precisa ser uma sequência de documentos em texto.")
    if any(not isinstance(document, str) for document in corpus):
        raise TypeError("Todos os documentos do corpus precisam ser strings.")
    if type(vocab_size) is not int or not BASE_VOCAB_SIZE <= vocab_size <= MAX_VOCAB_SIZE:
        raise ValueError(f"vocab_size precisa estar entre {BASE_VOCAB_SIZE} e {MAX_VOCAB_SIZE}.")
    if type(min_frequency) is not int or min_frequency < 2:
        raise ValueError("min_frequency precisa ser um inteiro maior ou igual a 2.")

    sequences = [
        [value + BYTE_OFFSET for value in document.encode("utf-8")]
        for document in corpus
        if document
    ]
    vocab = list(SPECIAL_TOKENS) + [f"{value:02x}" for value in range(256)]
    merges: list[list[int]] = []

    while len(vocab) < vocab_size:
        pair_counts: Counter[tuple[int, int]] = Counter()
        for sequence in sequences:
            pair_counts.update(zip(sequence, sequence[1:]))
        eligible = [pair for pair, count in pair_counts.items() if count >= min_frequency]
        if not eligible:
            break
        best_pair = min(eligible, key=lambda pair: (-pair_counts[pair], pair[0], pair[1]))
        result_id = len(vocab)
        vocab.append(vocab[best_pair[0]] + vocab[best_pair[1]])
        merges.append([best_pair[0], best_pair[1], result_id])
        sequences = [_merge_pair(sequence, best_pair, result_id) for sequence in sequences]

    return ByteBPETokenizer(vocab, merges)
