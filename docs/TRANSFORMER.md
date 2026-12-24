# GOD 1.0 Transformer

The model is a decoder-only, autoregressive Transformer implemented with
PyTorch modules in `training/model/`.

## Architecture

- Token embeddings and learned positional embeddings
- Pre-LayerNorm residual blocks
- Causal multi-head self-attention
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
encodes each with the GOD BPE tokenizer, and samples independent next-token
windows. `training/model/train.py` provides a local training CLI with an
explicit train/validation split, AdamW, gradient clipping, periodic evaluation,
and best-validation checkpoint saving.

Example:

```bash
python -m pip install -r training/requirements.txt
python -m training.tokenizer.train --input corpus.txt --output tokenizer.json --vocab-size 8000
python -m training.model.train --corpus corpus.txt --tokenizer tokenizer.json --output god-checkpoint.pt --corpus-source "source name" --corpus-license "verified license"
```

Use only a corpus you are authorized to use and whose license permits this
training use. The included demo corpus is synthetic and is not a useful
conversational training dataset.

## Local generation

After a real training run, the checkpoint can be loaded without network access:

```bash
python -m training.model.inference \
  --checkpoint god-checkpoint.pt \
  --tokenizer tokenizer.json \
  --prompt "Olá, GOD!"
```

The loader verifies the checkpoint format, tokenizer SHA-256 and vocabulary
size before loading model weights. Randomly initialized or untrained weights
will not provide useful conversation.

## Development tests

```bash
python -m unittest discover -s training/tests -v
```

Tests cover tensor shapes, causal isolation, finite loss and gradients,
generation, data encoding, and next-token batch sampling.

## Checkpoint contents

The checkpoint stores a format/version marker, model config, model and
optimizer state, training step, best validation loss, SHA-256 hashes of the
tokenizer and corpus, and the training seed. It is a PyTorch checkpoint for
the training environment, not yet an Android runtime format.

## Current limitation

No production corpus has been selected, no training run has been completed,
and no trained checkpoint is included. The model starts with randomly
initialized weights. Passing unit tests validates implementation mechanics,
not language ability or conversational quality.
