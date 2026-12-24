"""Train Nexus 1.0 on a user-supplied, properly licensed text corpus."""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import torch

from training.model.config import TransformerConfig
from training.model.data import encode_documents, read_documents, sample_batch
from training.model.transformer import NexusTransformer
from training.model.identity import MODEL_ID, MODEL_NAME, MODEL_VERSION
from training.tokenizer.bpe import ByteBPETokenizer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def evaluate(
    model: NexusTransformer,
    sequences: list[list[int]],
    *,
    batch_size: int,
    block_size: int,
    batches: int,
    rng: random.Random,
    device: torch.device,
) -> float:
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Treina localmente o modelo neural Nexus 1.0."
    )
    parser.add_argument("--corpus", required=True, type=Path, help="TXT UTF-8 próprio/licenciado, documentos separados por linha em branco.")
    parser.add_argument("--corpus-source", required=True, help="Origem/documentação do corpus.")
    parser.add_argument("--corpus-license", required=True, help="Licença ou base de autorização do corpus.")
    parser.add_argument("--tokenizer", required=True, type=Path, help="JSON BPE produzido pelo GOD.")
    parser.add_argument("--output", required=True, type=Path, help="Arquivo .pt do checkpoint.")
    parser.add_argument("--steps", type=int, default=1000, help="Número de passos quando --target-tokens não for informado.")
    parser.add_argument("--target-tokens", type=int, default=0, help="Orçamento de tokens processados; 0 usa --steps.")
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

    for name in ("steps", "batch_size", "block_size", "eval_interval", "eval_batches"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} precisa ser positivo.")
    if not args.corpus_source.strip() or not args.corpus_license.strip():
        parser.error("--corpus-source e --corpus-license não podem ficar vazios.")
    if args.target_tokens < 0:
        parser.error("--target-tokens não pode ser negativo.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate precisa ser positivo.")
    if not 0.0 < args.validation_fraction < 0.5:
        parser.error("--validation-fraction precisa estar entre 0 e 0.5.")
    if not args.corpus.is_file() or not args.tokenizer.is_file():
        parser.error("Os arquivos de corpus e tokenizador precisam existir.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA foi solicitada, mas não está disponível.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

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
        parser.error("Treino e validação precisam conter tokens suficientes para prever o próximo token.")
    print(f"Contexto efetivo: {block_size} tokens (limite solicitado: {args.block_size})")

    config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_heads=args.heads,
        n_layers=args.layers,
        d_ff=args.d_ff,
        max_seq_len=block_size,
        dropout=args.dropout,
    )
    model = NexusTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    batch_rng = random.Random(args.seed + 1)
    eval_rng = random.Random(args.seed + 2)

    best_validation_loss = float("inf")
    tokens_per_step = args.batch_size * block_size
    total_steps = ((args.target_tokens + tokens_per_step - 1) // tokens_per_step) if args.target_tokens else args.steps
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Dispositivo: {device}")
    print(f"Orçamento: {args.target_tokens:,} tokens, aproximadamente {total_steps:,} passos." if args.target_tokens else f"Orçamento: {total_steps:,} passos, {tokens_per_step:,} tokens por passo.")
    print(f"Documentos: treino={len(training_documents)}, validação={len(validation_documents)}")
    print(f"Tokens no vocabulário: {tokenizer.vocab_size}")
    print(f"Origem do corpus: {args.corpus_source}")
    print(f"Licença/autorização declarada: {args.corpus_license}")
    print(f"Parâmetros treináveis: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    tokens_seen = 0
    for step in range(1, total_steps + 1):
        model.train()
        inputs, targets = sample_batch(
            training_sequences, args.batch_size, block_size,
            rng=batch_rng, device=device
        )
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        tokens_seen += tokens_per_step

        if step == 1 or step % args.eval_interval == 0 or step == total_steps:
            train_loss = evaluate(
                model, training_sequences, batch_size=args.batch_size,
                block_size=block_size, batches=args.eval_batches,
                rng=eval_rng, device=device
            )
            validation_loss = evaluate(
                model, validation_sequences, batch_size=args.batch_size,
                block_size=block_size, batches=args.eval_batches,
                rng=eval_rng, device=device
            )
            print(
                f"step {step}/{total_steps} | tokens {tokens_seen:,} | "
                f"train loss {train_loss:.4f} | validation loss {validation_loss:.4f}"
            )
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                checkpoint = {
                    "format": "god-transformer",
                    "format_version": 1,
                    "model_id": MODEL_ID,
                    "model_name": MODEL_NAME,
                    "model_version": MODEL_VERSION,
                    "model_config": config.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "tokens_per_step": tokens_per_step,
                    "target_tokens": args.target_tokens,
                    "best_validation_loss": best_validation_loss,
                    "tokenizer_sha256": sha256_file(args.tokenizer),
                    "corpus_sha256": sha256_file(args.corpus),
                    "corpus_source": args.corpus_source,
                    "corpus_license": args.corpus_license,
                    "training_seed": args.seed,
                }
                torch.save(checkpoint, args.output)
                print(f"Melhor checkpoint salvo: {args.output}")

    print(f"Treinamento encerrado: {tokens_seen:,} tokens processados em {total_steps:,} passos.")
    print("Avalie a qualidade antes de considerar o modelo pronto.")
    print("O checkpoint contém pesos treinados neste corpus; não é garantia de qualidade conversacional.")


if __name__ == "__main__":
    main()
