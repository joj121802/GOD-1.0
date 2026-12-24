#!/usr/bin/env bash
# Treinamento contínuo do Nexus 1.0 em etapas recuperáveis.
# Interrompa com Ctrl+C. Cada etapa salva checkpoints e há uma pausa
# entre etapas para reduzir a carga térmica no aparelho.

set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Uso: bash training/run_continuous_mobile_training.sh CORPUS.txt tokenizer.json CHECKPOINT.pt"
  exit 2
fi

CORPUS="$1"
TOKENIZER="$2"
CHECKPOINT="$3"

: "${NEXUS_CORPUS_SOURCE:?Defina NEXUS_CORPUS_SOURCE}"
: "${NEXUS_CORPUS_LICENSE:?Defina NEXUS_CORPUS_LICENSE}"
[ -s "$CORPUS" ] || { echo "ERRO: corpus ausente/vazio: $CORPUS"; exit 2; }
[ -s "$TOKENIZER" ] || { echo "ERRO: tokenizador ausente/vazio: $TOKENIZER"; exit 2; }

STAGE_STEPS="${NEXUS_STAGE_STEPS:-250}"
CHECKPOINT_INTERVAL="${NEXUS_CHECKPOINT_INTERVAL:-25}"
EVAL_INTERVAL="${NEXUS_EVAL_INTERVAL:-50}"
EVAL_BATCHES="${NEXUS_EVAL_BATCHES:-1}"
BATCH_SIZE="${NEXUS_BATCH_SIZE:-1}"
BLOCK_SIZE="${NEXUS_BLOCK_SIZE:-64}"
LEARNING_RATE="${NEXUS_LEARNING_RATE:-0.0003}"
D_MODEL="${NEXUS_D_MODEL:-64}"
HEADS="${NEXUS_HEADS:-4}"
LAYERS="${NEXUS_LAYERS:-2}"
D_FF="${NEXUS_D_FF:-128}"
PAUSE_SECONDS="${NEXUS_PAUSE_SECONDS:-3660}"

case "$STAGE_STEPS:$CHECKPOINT_INTERVAL:$EVAL_INTERVAL:$PAUSE_SECONDS" in
  *[!0-9:]*|:*|*::*|*:) echo "ERRO: passos, intervalos e pausa devem ser números inteiros."; exit 2 ;;
esac
[ "$STAGE_STEPS" -gt 0 ] && [ "$CHECKPOINT_INTERVAL" -gt 0 ] && [ "$EVAL_INTERVAL" -gt 0 ] && [ "$PAUSE_SECONDS" -ge 0 ] || {
  echo "ERRO: passos e intervalos devem ser positivos; pausa não pode ser negativa."; exit 2;
}

mkdir -p "$(dirname "$CHECKPOINT")"
stage=0
echo "Nexus em modo contínuo por etapas. Checkpoint: $CHECKPOINT"
echo "Etapas de $STAGE_STEPS passos; pausa de $((PAUSE_SECONDS / 60)) minuto(s) e $((PAUSE_SECONDS % 60)) segundo(s)."
echo "Para interromper, pressione Ctrl+C. Não deixe o aparelho sem supervisão."

while true; do
  stage=$((stage + 1))
  echo
  echo "========== ETAPA CONTÍNUA $stage =========="
  RESUME_ARGS=()
  if [ -s "$CHECKPOINT" ]; then
    RESUME_ARGS=(--resume "$CHECKPOINT")
  fi

  python -m training.model.train \
    --corpus "$CORPUS" \
    --corpus-source "$NEXUS_CORPUS_SOURCE" \
    --corpus-license "$NEXUS_CORPUS_LICENSE" \
    --tokenizer "$TOKENIZER" \
    --output "$CHECKPOINT" \
    "${RESUME_ARGS[@]}" \
    --steps "$STAGE_STEPS" \
    --target-tokens 0 \
    --max-steps "$STAGE_STEPS" \
    --checkpoint-interval "$CHECKPOINT_INTERVAL" \
    --eval-interval "$EVAL_INTERVAL" \
    --eval-batches "$EVAL_BATCHES" \
    --batch-size "$BATCH_SIZE" \
    --block-size "$BLOCK_SIZE" \
    --learning-rate "$LEARNING_RATE" \
    --d-model "$D_MODEL" \
    --heads "$HEADS" \
    --layers "$LAYERS" \
    --d-ff "$D_FF" \
    --dropout 0.1 \
    --device cpu

  echo "Etapa $stage concluída. Checkpoint atualizado: $CHECKPOINT"
  echo "Pausa de $PAUSE_SECONDS segundos antes da próxima etapa."
  sleep "$PAUSE_SECONDS"
done
