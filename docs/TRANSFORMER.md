# GOD 1.0 Transformer

The first model implementation is a decoder-only, autoregressive Transformer
implemented with PyTorch modules in `training/model/`.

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

## Development tests

Install the training dependency and run:

```bash
python -m pip install -r training/requirements.txt
python -m unittest training.tests.test_transformer -v
```

The default test configuration is intentionally small. It verifies tensor
shapes, causal isolation, finite loss and gradients, and token generation.
Passing these tests validates the implementation mechanics only. It does not
mean GOD has learned language or has trained weights.

## Current limitation

No production corpus has been selected, no training run has been completed,
and no trained checkpoint is included. The model starts with randomly
initialized weights. Do not use it as a conversational assistant until a
properly licensed corpus has been prepared, training has completed, and
quality has been evaluated.
