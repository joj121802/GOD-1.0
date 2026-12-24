"""LoRA supervised fine-tuning for Qwen2.5-0.5B-Instruct.

Consumes the JSONL files produced by prepare_sft_dataset.py. The base model
is downloaded unchanged; only the adapter is written to the output directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: JSON inválido") from error
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                continue
            if messages[-1].get("role") != "assistant":
                continue
            rows.append(row)
    if not rows:
        raise ValueError(f"Nenhum exemplo válido encontrado em {path}")
    return rows


def build_dataset(rows, tokenizer, max_length: int) -> Dataset:
    encoded: list[dict[str, list[int]]] = []
    skipped = 0
    for row in rows:
        messages = row["messages"]
        if not messages or messages[-1].get("role") != "assistant":
            skipped += 1
            continue
        try:
            full_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                truncation=True,
                max_length=max_length,
            )
            # Mask system/user/prompt tokens: only the final assistant answer
            # contributes to the supervised loss.
            prompt_messages = messages[:-1]
            prompt_ids = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=True,
                truncation=True,
                max_length=max_length,
            )
        except Exception:
            skipped += 1
            continue
        if not isinstance(full_ids, list) or not isinstance(prompt_ids, list):
            skipped += 1
            continue
        answer_start = len(prompt_ids)
        if answer_start >= len(full_ids):
            skipped += 1
            continue
        labels = [-100] * answer_start + full_ids[answer_start:]
        if len(labels) != len(full_ids) or all(token == -100 for token in labels):
            skipped += 1
            continue
        encoded.append({
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        })
    if not encoded:
        raise ValueError("Nenhum diálogo pôde ser convertido pelo chat template do modelo.")
    print(f"Exemplos tokenizados: {len(encoded)}; ignorados: {skipped}")
    return Dataset.from_list(encoded)

class CausalPaddingCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        labels = [feature["labels"] for feature in features]
        model_features = [
            {"input_ids": feature["input_ids"], "attention_mask": feature["attention_mask"]}
            for feature in features
        ]
        batch = self.tokenizer.pad(model_features, padding=True, return_tensors="pt")
        max_length = batch["input_ids"].shape[1]
        padded_labels = [
            label + [-100] * (max_length - len(label)) for label in labels
        ]
        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
        return batch

def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning LoRA do Qwen em português.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qwen-lora"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    if args.max_length < 128 or args.max_steps < 0 or args.epochs <= 0:
        parser.error("Comprimento, passos ou épocas inválidos.")
    if args.batch_size <= 0 or args.gradient_accumulation <= 0 or args.learning_rate <= 0:
        parser.error("Batch, acumulação e learning rate devem ser positivos.")
    if not args.train.is_file() or not args.validation.is_file():
        parser.error("Arquivos JSONL de treino e validação não encontrados.")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, use_fast=True, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_rows = load_jsonl(args.train)
    validation_rows = load_jsonl(args.validation)
    train_dataset = build_dataset(train_rows, tokenizer, args.max_length)
    validation_dataset = build_dataset(validation_rows, tokenizer, args.max_length)

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else (
        torch.float16 if use_cuda else torch.float32
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    adapter_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(model, adapter_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        num_train_epochs=args.epochs,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=use_cuda and dtype == torch.float16,
        bf16=use_cuda and dtype == torch.bfloat16,
        gradient_checkpointing=True,
        optim="adamw_torch",
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=CausalPaddingCollator(tokenizer),
    )
    result = trainer.train()
    evaluation = trainer.evaluate()
    trainer.save_model(str(args.output_dir / "adapter"))
    tokenizer.save_pretrained(args.output_dir / "adapter")
    summary = {
        "base_model": args.model,
        "method": "LoRA supervised fine-tuning",
        "adapter_only": True,
        "max_length": args.max_length,
        "max_steps": args.max_steps,
        "train_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "train_metrics": result.metrics,
        "evaluation_metrics": evaluation,
        "note": "The base model is not merged or replaced. Validate generations and provenance before release.",
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
