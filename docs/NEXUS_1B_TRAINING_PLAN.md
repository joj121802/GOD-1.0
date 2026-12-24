# Plano de treinamento do Nexus 1.0: 1 bilhão de tokens

## Meta

A meta de escala é processar 1.000.000.000 de tokens de entrada durante o pré-treinamento do Nexus, mantendo os pesos inicializados aleatoriamente e a arquitetura Transformer desenvolvida neste repositório.

"Tokens processados" não significa 1 bilhão de tokens únicos. O relatório de cada execução deve distinguir:
- tokens processados pelo otimizador;
- tokens únicos disponíveis no corpus;
- número de épocas aproximadas sobre o corpus;
- tokens reservados para validação e avaliação.

## Contabilidade

O script `training/model/train.py` aceita `--target-tokens`. Cada passo processa aproximadamente:

`batch_size × contexto_efetivo`

O número de passos é arredondado para cima para alcançar ou ultrapassar o orçamento solicitado. O checkpoint registra `tokens_seen`, `tokens_per_step` e `target_tokens`. Sem `--target-tokens`, o comportamento antigo baseado em `--steps` permanece.

Exemplo: batch 8 e contexto 512 processam 4.096 tokens por passo. Um orçamento de 1.000.000.000 exige aproximadamente 244.141 passos. Isso é apenas contabilidade, não uma estimativa de tempo garantida.

## Portões obrigatórios antes do treino de escala

1. Adicionar um corpus de produção com origem, licença e autorização verificáveis.
2. Medir tamanho, idioma, duplicatas, qualidade e distribuição do corpus.
3. Manter conjuntos de treino, validação e teste sem vazamento entre eles.
4. Congelar e versionar o tokenizer antes do treino principal.
5. Usar infraestrutura de treinamento adequada, preferencialmente GPU com memória suficiente e armazenamento persistente.
6. Salvar checkpoints recuperáveis e registrar hashes dos dados, tokenizer, código e configuração.
7. Avaliar perplexidade e qualidade em português em um conjunto de teste separado.
8. Validar exportação ONNX e execução real no Android antes de publicar o modelo.

## Limitação atual

O corpus-semente do projeto é pequeno e serve apenas para testes técnicos. Repeti-lo até contar 1 bilhão de tokens causaria sobreajuste e não produziria conhecimento linguístico amplo. O workflow Android CI também é uma rotina de build/teste, não uma infraestrutura de pré-treinamento em escala.

**Estado: meta definida; pré-requisitos de dados e infraestrutura ainda não atendidos.** Nenhum treinamento de 1 bilhão de tokens foi iniciado ou concluído por este documento.
