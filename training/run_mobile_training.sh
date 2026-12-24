#!/usr/bin/env bash
# Executa uma etapa grande, mas limitada, do Nexus no Android/Termux.
# Uso:
#   bash training/run_mobile_training.sh CORPUS.txt tokenizer.json /caminho/nexus-last.pt
#
# Requer Python, PyTorch funcional no ambiente Android e os arquivos de entrada.
# Não mantém o processo em loop infinito: salva e encerra para permitir resfriamento.

set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Uso: bash training/run_mobile_training.sh CORPUS.txt tokenizer.json CHECKPOINT.pt"
  exit 2
fi

CORPUS="$1"
TOKENIZER="$2"
CHECKPOINT="$3"

if [ ! -s "$CORPUS" ]; then
  echo "ERRO: corpus não encontrado ou vazio: $CORPUS"
  exit 2
fi
if [ ! -s "$TOKENIZER" ]; then
  echo "ERRO: tokenizador não encontrado ou vazio: $TOKENIZER"
  exit 2
fi
: "${NEXUS_CORPUS_SOURCE:?Defina NEXUS_CORPUS_SOURCE com a origem do corpus}"
: "${NEXUS_CORPUS_LICENSE:?Defina NEXUS_CORPUS_LICENSE com a licença/autorização verificada}"

mkdir -p "$(dirname "$CHECKPOINT")"
RESUME_ARGS=()
if [ -s "$CHECKPOINT" ]; then
  RESUME_ARGS=(--resume "$CHECKPOINT")
  echo "Checkpoint encontrado. O Nexus continuará do estado salvo."
else
  echo "Nenhum checkpoint anterior. Esta será a primeira etapa."
fi

python -m training.model.train \
  --corpus "$CORPUS" \
  --corpus-source "${NEXUS_CORPUS_SOURCE:-Corpus local fornecido pelo usuário}" \
  --corpus-license "${NEXUS_CORPUS_LICENSE:-Autorização de uso declarada pelo usuário; verificar antes de treinar}" \
  --tokenizer "$TOKENIZER" \
  --output "$CHECKPOINT" \
  "${RESUME_ARGS[@]}" \
  --target-tokens "${NEXUS_TARGET_TOKENS:-1000000000}" \
  --max-steps "${NEXUS_STAGE_STEPS:-1000}" \
  --checkpoint-interval "${NEXUS_CHECKPOINT_INTERVAL:-100}" \
  --eval-interval "${NEXUS_EVAL_INTERVAL:-250}" \
  --eval-batches "${NEXUS_EVAL_BATCHES:-2}" \
  --batch-size "${NEXUS_BATCH_SIZE:-1}" \
  --block-size "${NEXUS_BLOCK_SIZE:-128}" \
  --learning-rate "${NEXUS_LEARNING_RATE:-0.0003}" \
  --d-model "${NEXUS_D_MODEL:-128}" \
  --heads "${NEXUS_HEADS:-4}" \
  --layers "${NEXUS_LAYERS:-2}" \
  --d-ff "${NEXUS_D_FF:-512}" \
  --dropout 0.1 \
  --device cpu

echo
echo "Etapa encerrada. O checkpoint está em: $CHECKPOINT"
echo "Deixe o aparelho esfriar antes de iniciar outra etapa."
