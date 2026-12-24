#!/usr/bin/env bash
# Preparação local do Nexus. Não instala pacotes nem baixa corpus automaticamente.
# Uso:
#   NEXUS_CORPUS_SOURCE="fonte" NEXUS_CORPUS_LICENSE="licença verificada" \
#   bash training/prepare_mobile_training.sh corpus.txt build/tokenizer.json build/nexus-last.pt

set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Uso: bash training/prepare_mobile_training.sh CORPUS.txt TOKENIZER.json CHECKPOINT.pt"
  exit 2
fi

CORPUS="$1"
TOKENIZER="$2"
CHECKPOINT="$3"

: "${NEXUS_CORPUS_SOURCE:?Informe a origem real do corpus em NEXUS_CORPUS_SOURCE}"
: "${NEXUS_CORPUS_LICENSE:?Informe a licença/autorização verificada em NEXUS_CORPUS_LICENSE}"

if [ ! -s "$CORPUS" ]; then
  echo "ERRO: corpus ausente ou vazio: $CORPUS"
  exit 2
fi

if ! command -v python >/dev/null 2>&1; then
  echo "ERRO: este ambiente não oferece o comando python."
  exit 3
fi

echo "[1/4] Verificando Python..."
python --version

echo "[2/4] Treinando o tokenizador BPE a partir do corpus informado..."
mkdir -p "$(dirname "$TOKENIZER")"
python -m training.tokenizer.train --input "$CORPUS" --output "$TOKENIZER" --vocab-size "${NEXUS_VOCAB_SIZE:-800}"

echo "[3/4] Verificando PyTorch..."
if ! python -c 'import torch; print("PyTorch", torch.__version__)'; then
  echo
  echo "BLOQUEIO: o tokenizador foi preparado, mas PyTorch não está disponível."
  echo "O treinamento do Transformer não foi iniciado e nenhum token de treino foi contabilizado."
  echo "O GOD Android atual usa ONNX para inferência; isso não inclui o motor PyTorch de treinamento."
  exit 4
fi

echo "[4/4] Iniciando uma etapa limitada e retomável do Nexus..."
export NEXUS_CORPUS_SOURCE NEXUS_CORPUS_LICENSE
bash training/run_mobile_training.sh "$CORPUS" "$TOKENIZER" "$CHECKPOINT"
