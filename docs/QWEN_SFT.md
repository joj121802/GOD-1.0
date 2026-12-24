# Qwen SFT: preparação de dados

## Modelo-base

- Modelo: `Qwen/Qwen2.5-0.5B-Instruct`
- Formato de treino: Transformers/Safetensors; ajuste fino separado do Nexus.
- Licença declarada pelo repositório do modelo: Apache-2.0.
- O modelo já é pré-treinado e ajustado para seguir instruções. O projeto não reivindica ter criado seus pesos.

## Dataset inicial

- Fonte: `Polygl0t/gigaverbo-v2-sft`
- Licença declarada no cartão do dataset: Apache-2.0.
- Idioma: português.
- O cartão declara aproximadamente 4,09 milhões de exemplos e 2,15 bilhões de tokens, em torno de 4,4 GB.
- O conjunto é descrito pelos mantenedores como dados de respostas sintéticas, criadas a partir de prompts coletados de fontes públicas e contribuições comunitárias.
- Preparação: streaming, filtro de qualidade (score >= 4), validação das mensagens, deduplicação e divisão determinística de validação.
- Categorias iniciais: geral, código, matemática, reescrita, resumo, dados estruturados, tradução e instruções de sistema.
- Limite inicial: até 16 mil exemplos, evitando baixar os 4,4 GB completos.

## Atenção à proveniência

A licença Apache-2.0 é a licença declarada pelo publicador do dataset. O próprio cartão descreve prompts agregados de múltiplas fontes públicas; isso não equivale a uma auditoria jurídica individual de cada fonte original. Portanto, o artefato de dados deve ser usado como corpus de pesquisa/treino e sua proveniência deve ser revisada antes de redistribuir cópias ou pesos derivados em um produto.

## Separação de modelos

- Qwen: recebe SFT/LoRA em seu próprio pipeline e mantém sua identidade/licença de modelo-base.
- Nexus 1.0: continua no pipeline autoral atual, com arquitetura e checkpoints separados.
- Não se misturam pesos, tokenizadores ou checkpoints entre os dois modelos.

## Limitação de infraestrutura

O workflow de preparação de dados não significa que o ajuste fino já ocorreu. O runner padrão do GitHub Actions é CPU e não oferece GPU dedicada; treino útil de um modelo de 0,5B exige avaliar tempo, memória e hardware. A etapa de fine-tuning será habilitada separadamente e só será considerada concluída após salvar checkpoint, avaliar em holdout e testar inferência. O APK Android também precisa do runtime compatível com o formato do Qwen (por exemplo, GGUF/llama.cpp); o runtime ONNX atual do Nexus não executa GGUF.
## Execução já realizada

- Workflow de preparação: execução GitHub Actions `51623632948`.
- Resultado: sucesso.
- Exemplos aceitos: 16.000 no total, com 15.212 em treino e 788 em validação.
- Artefato: `GOD-Qwen-Portuguese-SFT-Data` (ID `17784095234`), disponível por 14 dias a partir de 24/12/2026.

## Fine-tuning LoRA

- Script: `training/qwen/train_lora.py`.
- Workflow manual: `.github/workflows/qwen-lora.yml`.
- Ajusta adaptadores LoRA nos módulos de projeção Q/V, preservando o modelo-base separado.
- O cálculo de loss é mascarado para considerar a resposta final do assistente, não os tokens de pergunta/sistema.
- O workflow recebe o ID da execução que gerou o artefato de dados e publica o adaptador e métricas como artefato separado.
- O fine-tuning ainda não foi executado. A etapa manual exige iniciar o workflow em GitHub Actions e informar o ID da execução de dados acima. Os 200 passos padrão são apenas um experimento inicial, não uma versão final de produção.
