"""Resumable training loop for the original Nexus 1.0 Transformer."""

from __future__ import annotations

import argparse
import hashlib
import os
import random
from pathlib import Path

import torch

from training.model.config import TransformerConfig
from training.model.data import encode_documents, read_documents, sample_batch
from training.model.identity import MODEL_ID, MODEL_NAME, MODEL_VERSION
from training.model.transformer import NexusTransformer
from training.tokenizer.bpe import ByteBPETokenizer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def evaluate(model, sequences, *, batch_size, block_size, batches, rng, device):
    model.eval()
    losses = []
    for _ in range(batches):
        inputs, targets = sample_batch(
            sequences, batch_size, block_size, rng=rng, device=device
        )
        _, loss = model(inputs, targets)
        assert loss is not None
        losses.append(float(loss.item()))
    return sum(losses) / len(losses)


def atomic_save(payload: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina e retoma o Nexus 1.0.")
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--corpus-source", required=True)
    parser.add_argument("--corpus-license", required=True)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Checkpoint mais recente.")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint anterior para continuar.")
    parser.add_argument("--steps", type=int, default=1000, help="Passos se --target-tokens=0.")
    parser.add_argument("--target-tokens", type=int, default=0, help="Meta TOTAL acumulada de tokens.")
    parser.add_argument("--max-steps", type=int, default=0, help="Limite desta execução; 0 vai até a meta.")
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    positive = ("steps", "checkpoint_interval", "batch_size", "block_size", "eval_interval", "eval_batches")
    for name in positive:
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} precisa ser positivo.")
    if args.max_steps < 0 or args.target_tokens < 0:
        parser.error("--max-steps e --target-tokens não podem ser negativos.")
    if args.learning_rate <= 0 or not 0 < args.validation_fraction < 0.5:
        parser.error("Taxa de aprendizado ou fração de validação inválida.")
    if not args.corpus_source.strip() or not args.corpus_license.strip():
        parser.error("Origem e licença do corpus são obrigatórias.")
    if not args.corpus.is_file() or not args.tokenizer.is_file():
        parser.error("Corpus e tokenizador precisam existir.")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA foi solicitada, mas não está disponível.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    corpus_hash = sha256_file(args.corpus)
    tokenizer_hash = sha256_file(args.tokenizer)
    documents = read_documents(args.corpus)
    split_rng = random.Random(args.seed)
    split_rng.shuffle(documents)
    validation_count = max(1, int(len(documents) * args.validation_fraction))
    if validation_count >= len(documents):
        parser.error("Corpus precisa ter documentos suficientes para treino e validação.")
    validation_documents = documents[:validation_count]
    training_documents = documents[validation_count:]

    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    training_sequences = encode_documents(training_documents, tokenizer, block_size=1)
    validation_sequences = encode_documents(validation_documents, tokenizer, block_size=1)
    longest_training = max(len(sequence) - 1 for sequence in training_sequences)
    longest_validation = max(len(sequence) - 1 for sequence in validation_sequences)
    block_size = min(args.block_size, longest_training, longest_validation)
    if block_size < 1:
        parser.error("Corpus insuficiente para prever o próximo token.")

    config = TransformerConfig(
        vocab_size=tokenizer.vocab_size, d_model=args.d_model, n_heads=args.heads,
        n_layers=args.layers, d_ff=args.d_ff, max_seq_len=block_size, dropout=args.dropout,
    )
    model = NexusTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    batch_rng = random.Random(args.seed + 1)
    eval_rng = random.Random(args.seed + 2)
    start_step = 0
    tokens_seen = 0
    best_validation_loss = float("inf")

    if args.resume:
        if not args.resume.is_file():
            parser.error(f"Checkpoint para retomada não encontrado: {args.resume}")
        state = torch.load(args.resume, map_location=device, weights_only=False)
        if state.get("model_id") != MODEL_ID:
            parser.error("O checkpoint não pertence ao Nexus esperado.")
        if state.get("corpus_sha256") != corpus_hash or state.get("tokenizer_sha256") != tokenizer_hash:
            parser.error("Corpus/tokenizador mudou desde o checkpoint. Retomada bloqueada para evitar mistura de dados.")
        if state.get("model_config") != config.to_dict():
            parser.error("Configuração do modelo mudou desde o checkpoint.")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_step = int(state.get("step", 0))
        tokens_seen = int(state.get("tokens_seen", 0))
        best_validation_loss = float(state.get("best_validation_loss", float("inf")))
        if "batch_rng_state" in state:
            batch_rng.setstate(state["batch_rng_state"])
        if "eval_rng_state" in state:
            eval_rng.setstate(state["eval_rng_state"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda" and state.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
        print(f"Retomando do passo {start_step:,}, tokens acumulados {tokens_seen:,}.")

    tokens_per_step = args.batch_size * block_size
    if args.target_tokens:
        remaining = max(0, args.target_tokens - tokens_seen)
        steps_to_goal = (remaining + tokens_per_step - 1) // tokens_per_step
    else:
        steps_to_goal = args.steps
    run_steps = min(steps_to_goal, args.max_steps) if args.max_steps else steps_to_goal
    if run_steps == 0:
        print(f"Meta já alcançada: {tokens_seen:,}/{args.target_tokens:,} tokens.")
        return

    print(f"Dispositivo: {device}; contexto: {block_size}; tokens/passo: {tokens_per_step}.")
    print(f"Esta execução: {run_steps:,} passos; acumulado inicial: {tokens_seen:,} tokens.")

    def checkpoint(current_step: int) -> None:
        payload = {
            "format": "god-transformer", "format_version": 1,
            "model_id": MODEL_ID, "model_name": MODEL_NAME, "model_version": MODEL_VERSION,
            "model_config": config.to_dict(), "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "step": current_step,
            "tokens_seen": tokens_seen, "tokens_per_step": tokens_per_step,
            "target_tokens": args.target_tokens, "best_validation_loss": best_validation_loss,
            "tokenizer_sha256": tokenizer_hash, "corpus_sha256": corpus_hash,
            "corpus_source": args.corpus_source, "corpus_license": args.corpus_license,
            "training_seed": args.seed, "batch_rng_state": batch_rng.getstate(),
            "eval_rng_state": eval_rng.getstate(), "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        atomic_save(payload, args.output)
        print(f"Checkpoint recuperável salvo: {args.output} | {tokens_seen:,} tokens.")

    for local_step in range(1, run_steps + 1):
        global_step = start_step + local_step
        model.train()
        inputs, targets = sample_batch(
            training_sequences, args.batch_size, block_size, rng=batch_rng, device=device
        )
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        tokens_seen += tokens_per_step

        if global_step % args.eval_interval == 0 or local_step == run_steps:
            train_loss = evaluate(
                model, training_sequences, batch_size=args.batch_size, block_size=block_size,
                batches=args.eval_batches, rng=eval_rng, device=device,
            )
            validation_loss = evaluate(
                model, validation_sequences, batch_size=args.batch_size, block_size=block_size,
                batches=args.eval_batches, rng=eval_rng, device=device,
            )
            best_validation_loss = min(best_validation_loss, validation_loss)
            print(
                f"step {global_step:,} | tokens {tokens_seen:,}/{args.target_tokens or 'sem meta'} "
                f"| train loss {train_loss:.4f} | validation loss {validation_loss:.4f}"
            )
        if global_step % args.checkpoint_interval == 0 or local_step == run_steps:
            checkpoint(global_step)

    print(f"Etapa encerrada. Total acumulado: {tokens_seen:,} tokens.")
    if args.target_tokens and tokens_seen < args.target_tokens:
        print("Meta ainda não alcançada; execute novamente com --resume apontando para este checkpoint.")
    else:
        print("Orçamento de treinamento alcançado. Avalie a qualidade antes de publicar o modelo.")


if __name__ == "__main__":
    main()
