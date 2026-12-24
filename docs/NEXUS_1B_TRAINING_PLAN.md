# Plano de treinamento do Nexus 1.0: 1 bilhão de tokens

## Meta

A meta é processar 1.000.000.000 de tokens de entrada durante o pré-treinamento do Transformer original do Nexus, com pesos inicializados aleatoriamente.

Tokens processados não significam 1 bilhão de tokens únicos. O projeto deve acompanhar tokens processados, tamanho do corpus, épocas aproximadas, origem/licença e validação.

## Treinamento recuperável

O script `training/model/train.py` agora oferece:
- `--target-tokens`: meta total acumulada;
- `--max-steps`: limita o tamanho de cada etapa;
- `--checkpoint-interval`: salva checkpoints periodicamente;
- `--resume`: restaura pesos, otimizador e estados aleatórios para continuar;
- verificação de hashes do corpus e tokenizador, bloqueando retomadas com dados diferentes;
- gravação atômica do checkpoint para reduzir risco de arquivo incompleto.

Exemplo de uma etapa:

```bash
python -m training.model.train \
  --corpus /dados/corpus.txt \
  --corpus-source "Origem documentada" \
  --corpus-license "Licença/autorização verificada" \
  --tokenizer /dados/tokenizer.json \
  --output /dados/estado/nexus-last.pt \
  --target-tokens 1000000000 \
  --max-steps 1000 \
  --checkpoint-interval 50 \
  --resume /dados/estado/nexus-last.pt \
  --device cuda
```

Na primeira execução, omita `--resume`. Nas seguintes, mantenha o mesmo checkpoint, corpus, tokenizador e configuração.

## Execução automática agendada

O workflow `.github/workflows/nexus-continuous-training.yml` foi adicionado. Ele:
- pode ser iniciado manualmente em Actions;
- agenda uma etapa a cada seis horas;
- executa até 1.000 passos por etapa;
- retoma do checkpoint persistente;
- exige um runner próprio com etiquetas `self-hosted`, `linux`, `x64`, `gpu`, CUDA e armazenamento persistente.

### Configuração obrigatória no GitHub

Em **Settings → Secrets and variables → Actions → Variables**, configure:

| Variável | Conteúdo |
|---|---|
| `NEXUS_CORPUS_PATH` | Caminho absoluto para corpus TXT UTF-8 licenciado, no runner |
| `NEXUS_TOKENIZER_PATH` | Caminho absoluto para o tokenizador BPE congelado |
| `NEXUS_CORPUS_SOURCE` | Origem documentada do corpus |
| `NEXUS_CORPUS_LICENSE` | Licença ou autorização de uso |
| `NEXUS_STATE_DIR` | (Opcional) pasta persistente para checkpoints |

O runner precisa permanecer ligado e conectado ao GitHub. O diretório de estado padrão é `$HOME/nexus-state/GOD-1.0`, fora da pasta temporária do checkout. O disco desse runner deve ter espaço e backup adequados.

## Limites e estado real

**A automação foi preparada no repositório, mas o treinamento contínuo ainda não começou.** Não há runner GPU, corpus de produção ou tokenizador de produção configurados por este commit. O workflow falhará de forma explícita até que esses pré-requisitos existam.

O workflow Android CI não é a máquina de pré-treinamento. O celular pode executar inferência local otimizada, mas não é uma infraestrutura realista para treinar essa escala.

## Portões de qualidade

Antes de iniciar a meta:
1. validar a licença e autorização do corpus;
2. deduplicar e filtrar idioma/qualidade;
3. separar treino, validação e teste sem vazamento;
4. congelar o tokenizador;
5. monitorar perda, gradientes, uso de GPU, armazenamento e checkpoints;
6. avaliar qualidade em português e exportação/execução Android antes de publicar.


## Etapas locais grandes no Android

Foi adicionado `training/run_mobile_training.sh` para executar uma etapa limitada e retomar pelo checkpoint no armazenamento local. Configuração padrão por etapa:
- até 1.000 passos;
- batch 1 e contexto máximo 128;
- arquitetura compacta de treino: 128 dimensões, 4 cabeças e 2 camadas;
- checkpoint a cada 100 passos;
- CPU, sem exigir CUDA.

Exemplo:

```bash
bash training/run_mobile_training.sh /caminho/corpus.txt /caminho/tokenizer.json /caminho/nexus-last.pt
```

A cada nova execução, o script detecta o checkpoint e retoma. É possível ajustar o tamanho da etapa com a variável `NEXUS_STAGE_STEPS`, por exemplo `NEXUS_STAGE_STEPS=1500`, mas etapas maiores aumentam o tempo e o aquecimento.

**Compatibilidade importante:** o script requer que o ambiente Python no Android consiga importar PyTorch. O APK GOD/ONNX é para inferência e não fornece, por si só, PyTorch para treinamento. Se o ambiente Android não tiver PyTorch funcional, a etapa não começa; não há treinamento em segundo plano mágico.

Não executar por horas sem supervisão, não treinar enquanto o aparelho estiver quente, e interromper se houver aquecimento desconfortável ou alertas térmicos. O corpus-semente atual continua pequeno demais para treino de qualidade ou para representar 1 bilhão de tokens únicos.


## Preparação em um único comando no Android

O script `training/prepare_mobile_training.sh` verifica Python, cria o tokenizador BPE a partir do corpus indicado e verifica se PyTorch está realmente disponível antes de iniciar o treino. Ele não baixa dados nem inventa licença.

Exemplo (substitua os caminhos, a fonte e a licença por dados verdadeiros):

```bash
NEXUS_CORPUS_SOURCE="nome e endereço da fonte" \
NEXUS_CORPUS_LICENSE="licença ou autorização confirmada" \
bash training/prepare_mobile_training.sh corpus.txt build/tokenizer.json build/nexus-last.pt
```

Se PyTorch não puder ser importado no ambiente Python do Android, o script para antes do treinamento. O tokenizador pode ter sido criado, mas nenhum passo nem token de treinamento será contado. O aplicativo Android atual usa ONNX somente para inferência, não para treinar.
