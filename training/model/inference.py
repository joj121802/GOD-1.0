"""Run a trained Nexus 1.0 checkpoint locally with no network access."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from training.model.config import TransformerConfig
from training.model.transformer import NexusTransformer
from training.model.identity import MODEL_ID, MODEL_NAME, MODEL_VERSION
from training.model.train import sha256_file
from training.tokenizer.bpe import ByteBPETokenizer


def load_model(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    device: torch.device,
) -> tuple[NexusTransformer, ByteBPETokenizer]:
    checkpoint_file = Path(checkpoint_path)
    tokenizer_file = Path(tokenizer_path)
    tokenizer = ByteBPETokenizer.load(tokenizer_file)
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=True)

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid GOD checkpoint: expected a dictionary")
    if checkpoint.get("format") != "god-transformer" or checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported Nexus checkpoint format or version")
    if (checkpoint.get("model_id"), checkpoint.get("model_name"), checkpoint.get("model_version")) != (MODEL_ID, MODEL_NAME, MODEL_VERSION):
        raise ValueError("Checkpoint is not a Nexus 1.0 model")
    if checkpoint.get("tokenizer_sha256") != sha256_file(tokenizer_file):
        raise ValueError("Tokenizer hash does not match the checkpoint")
    config = TransformerConfig.from_dict(checkpoint["model_config"])
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Checkpoint vocabulary size does not match tokenizer")
    model = NexusTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera texto localmente com um checkpoint Nexus 1.0 treinado.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.max_new_tokens < 0 or args.temperature <= 0 or args.top_k <= 0:
        parser.error("max-new-tokens deve ser >= 0; temperature e top-k devem ser positivos.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA foi solicitada, mas não está disponível.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    model, tokenizer = load_model(args.checkpoint, args.tokenizer, device)
    prompt_ids = tokenizer.encode(args.prompt, add_bos=True)
    if not prompt_ids:
        prompt_ids = [ByteBPETokenizer.SPECIAL_IDS["<|bos|>"]]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=ByteBPETokenizer.SPECIAL_IDS["<|eos|>"],
    )
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
