# Nexus 1.0 Transformer

Nexus 1.0 is the original decoder-only autoregressive model developed for the GOD 1.0 Android application. It is implemented with PyTorch primitives in `training/model/`; PyTorch is the training framework, not a pretrained model. Android inference uses ONNX Runtime to execute the project's exported Nexus weights locally.

## Architecture

- Token embeddings and learned positional embeddings
- Pre-LayerNorm residual blocks
- Explicit causal multi-head self-attention
- GELU feed-forward network
- Final LayerNorm and vocabulary projection
- Tied token-embedding and output-projection weights
- Next-token cross-entropy objective
- Autoregressive sampling with temperature and optional top-k filtering

The attention mask blocks all future positions. The model returns logits with
shape `[batch, sequence, vocabulary]` and an optional loss when targets are
provided.

## Training pipeline

`training/model/data.py` reads UTF-8 documents separated by blank lines,
encodes each with the Nexus BPE tokenizer, and samples independent next-token
windows. `training/model/train.py` provides a local training CLI with an
explicit train/validation split, AdamW, gradient clipping, periodic evaluation,
and best-validation checkpoint saving.

Example:

```bash
python -m pip install -r training/requirements.txt
python -m training.tokenizer.train --input corpus.txt --output tokenizer.json --vocab-size 8000
python -m training.model.train --corpus corpus.txt --tokenizer tokenizer.json --output nexus-1.0-checkpoint.pt --corpus-source "source name" --corpus-license "verified license"
```

Use only a corpus you are authorized to use and whose license permits this
training use. The included demo corpus is synthetic and is not a useful
conversational training dataset.

## Held-out evaluation

Use a separate corpus that was not used for training or validation:

```bash
python -m training.model.evaluate \\
  --checkpoint god-checkpoint.pt \\
  --tokenizer tokenizer.json \\
  --corpus heldout.txt \\
  --corpus-source "source name" \\
  --corpus-license "verified license" \\
  --output evaluation.json
```

The report includes token-weighted cross-entropy, perplexity, corpus provenance
and SHA-256 hashes. Perplexity is a language-model metric, not proof of
instruction-following or conversational quality.

## Local generation and ONNX export

After a real training run, the checkpoint can be tested locally:

```bash
python -m training.model.inference \
  --checkpoint god-checkpoint.pt \
  --tokenizer tokenizer.json \
  --prompt "Olá, Nexus!"
```

Export the same checkpoint for Android:

```bash
python -m training.model.export_onnx \
  --checkpoint god-checkpoint.pt \
  --tokenizer tokenizer.json \
  --output nexus-1.0.onnx
```

The exporter checks the ONNX graph and creates a companion
`god-model.onnx.json` manifest. It records model dimensions and SHA-256
hashes for both the ONNX file and tokenizer. Android verifies these hashes
before opening a local inference session.

## Android runtime

The Android module uses
`com.microsoft.onnxruntime:onnxruntime-android:1.32.0`. The Kotlin runtime
loads local model, manifest and tokenizer files, checks their hashes and
vocabulary compatibility, and generates tokens without a network connection.
The Android session enables XNNPACK when available and keeps the CPU execution
provider as a fallback.

The app includes a three-file import flow. It copies the ONNX model, manifest
and tokenizer into app-private storage, validates the bundle before replacing
an existing installation, and then enables the local chat screen. No trained
ONNX model or production tokenizer is currently included in the repository.

## Development tests

```bash
python -m unittest discover -s training/tests -v
```

Tests cover tensor shapes, causal isolation, finite loss and gradients,
generation, data encoding, next-token batch sampling, checkpoint integrity
and ONNX graph export.

## Checkpoint contents

The checkpoint stores the Nexus 1.0 identity and version, format marker, model config, model and
optimizer state, training step, best validation loss, SHA-256 hashes of the
tokenizer and corpus, corpus source/license metadata, and the training seed.
It is a PyTorch checkpoint for the training environment, not the Android
runtime format.

## Current limitation

No production corpus has been selected, no training run has been completed,
and no trained Nexus 1.0 checkpoint is included. Its parameters currently
start from random initialization. Passing unit tests validates implementation mechanics,
not language ability or conversational quality.
