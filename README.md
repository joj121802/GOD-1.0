# GOD 1.0

**Aplicativo Android próprio para executar o Nexus 1.0, modelo neural autoral desenvolvido e treinado do zero.**

## Identidade do projeto

- **GOD 1.0:** aplicativo Android e ambiente de execução.
- **Nexus 1.0:** modelo neural próprio, com arquitetura, inicialização de parâmetros e pesos treinados no projeto.
- **PyTorch:** framework usado para implementar e treinar o Nexus; não é um modelo pré-treinado.
- **ONNX:** formato de exportação para executar os pesos do Nexus no Android; não é um modelo de terceiros.

> Estado atual: Fase 3 em andamento. A estrutura Android, o tokenizador BPE, o Transformer decoder-only, o pipeline de treinamento, o exportador ONNX e o runtime Android estão implementados. Ainda não existe um checkpoint treinado em corpus de produção nem um pacote de modelo validado.

## Especificação do Nexus

A identidade, arquitetura, processo de treinamento e critérios para declarar uma versão pronta estão documentados em [docs/NEXUS_1.0.md](docs/NEXUS_1.0.md).

## O que existe

- Aplicativo Android em Kotlin + Jetpack Compose, com navegação Conversa, Modelo e Ajustes.
- Tokenizador byte-level BPE em Python e Kotlin, com vocabulário JSON compartilhado.
- Nexus 1.0, Transformer decoder-only implementado no projeto usando primitivas do PyTorch: embeddings, atenção causal multi-head, blocos residuais Pre-LN, FFN GELU e projeção de vocabulário.
- Pipeline inicial de treinamento com corpus local, divisão treino/validação, AdamW, clipping de gradiente e checkpoint com hashes.
- Avaliação independente em corpus separado, com loss média, perplexity e relatório de hashes/proveniência.
- Exportador ONNX com manifesto de integridade (hashes do modelo e do tokenizador).
- Runtime ONNX em Kotlin/Android com validação dos arquivos, inferência local e amostragem autoregressiva.
- Testes automatizados para tokenizador, arquitetura, causalidade, perda, gradientes, geração e amostragem de dados.
- GitHub Actions para testes Python, testes Android e compilação do APK Debug.
- Aplicativo sem permissão INTERNET nesta fase.

## O que ainda não existe

- Corpus de produção selecionado, auditado e licenciado.
- Pesos treinados e avaliados em corpus adequado.
- Arquivo ONNX treinado, exportado e instalado no Android.
- Pacote de modelo treinado instalado no aplicativo.

A interface Android mantém a geração bloqueada até que um vocabulário de produção, pesos treinados e arquivo ONNX validado sejam instalados. A aba Modelo já permite importar e validar esses três arquivos.

## Testes Python

Instale as dependências de treinamento:

~~~bash
python -m pip install -r training/requirements.txt
python -m unittest discover -s training/tests -v
~~~

## Preparar tokenizador

O corpus usado para treinar o vocabulário BPE deve ser escolhido com licença compatível. Exemplo de comando, usando um corpus local autorizado:

~~~bash
python -m training.tokenizer.train --input caminho/corpus.txt --output build/tokenizer.json --vocab-size 8000
~~~

O corpus sintético em `training/examples/demo_corpus.txt` serve apenas para testar o pipeline, não para treinar um modelo conversacional.

## Preparar conversas

Para dados em formato JSONL, converta conversas para o padrão de treino do app:

~~~bash
python -m training.data.format_chat_jsonl --input conversas.jsonl --output build/corpus-chat.txt
~~~

Cada linha JSONL deve conter um objeto com `messages`, e cada mensagem deve ter `role` e `content`. Os papéis aceitos são `system`, `user` e `assistant`; cada mensagem do usuário precisa de uma resposta do assistente. Use apenas conversas que você tenha autorização para usar no treinamento e remova dados pessoais desnecessários.

## Treinar o Transformer

Com tokenizador e corpus preparados:

~~~bash
python -m training.model.train \
  --corpus caminho/corpus.txt \
  --tokenizer build/tokenizer.json \
  --output build/nexus-1.0-checkpoint.pt \
  --corpus-source "identificação da fonte" \
  --corpus-license "licença/autorização verificada" \
  --steps 1000
~~~

O script registra perdas de treino/validação e salva o melhor checkpoint. Para geração local de teste após um treinamento real, use `python -m training.model.inference --checkpoint build/nexus-1.0-checkpoint.pt --tokenizer build/tokenizer.json --prompt "Olá, Nexus!"`. Para exportar o modelo validado para o runtime Android, use `python -m training.model.export_onnx --checkpoint build/nexus-1.0-checkpoint.pt --tokenizer build/tokenizer.json --output build/nexus-1.0.onnx`; isso também cria `build/nexus-1.0.onnx.json`. Para avaliar em um corpus separado, use `python -m training.model.evaluate --checkpoint build/nexus-1.0-checkpoint.pt --tokenizer build/tokenizer.json --corpus caminho/avaliacao.txt --corpus-source "fonte" --corpus-license "licença verificada" --output build/evaluation.json`. Os padrões de arquitetura são modestos para desenvolvimento; treinamento de qualidade exige dados adequados, avaliação e recursos computacionais suficientes.

## Requisitos Android

- JDK 17.
- Android SDK Platform 36 e Build Tools 36.0.0.
- Android Gradle Plugin 8.13.2.
- Kotlin 2.2.21.
- Gradle 8.13.
- Compose BOM 2025.12.00.
- ONNX Runtime Android 1.32.0.

Compile o app com:

~~~bash
./gradlew testDebugUnitTest assembleDebug
~~~

O APK Debug será gerado em `app/build/outputs/apk/debug/app-debug.apk`. Quando o CI estiver operacional, o workflow publicará o APK em uma prévia contínua do GitHub Releases para evitar a cota de armazenamento dos artefatos do Actions.

## Organização

- `app/`: aplicativo Android e tokenizador Kotlin.
- `training/tokenizer/`: BPE Python e exportação JSON.
- `training/model/`: arquitetura, preparação de dados e treinamento PyTorch.
- `training/tests/`: testes automatizados.
- `docs/`: arquitetura e decisões técnicas.
- `.github/workflows/android-ci.yml`: testes e compilação automatizada.

## Estado real

A arquitetura e o runtime têm testes técnicos planejados no CI, mas a execução remota do GitHub Actions está encerrando antes de criar qualquer job. Os pesos ainda começam aleatórios. Não há modelo treinado no repositório e nenhuma alegação de qualidade conversacional deve ser feita antes de treinamento real, avaliação independente e teste em aparelho.
