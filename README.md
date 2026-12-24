# GOD 1.0

**Projeto de IA própria, com inferência local como objetivo final.**

> Estado atual: Fase 2 em andamento. A estrutura Android da Fase 1 está pronta. O tokenizador byte-level BPE já tem implementação Python e Kotlin, com testes automatizados. Ainda não existe um vocabulário de produção escolhido, Transformer, pesos treinados ou geração neural.

## O que existe

- Aplicativo Android em Kotlin + Jetpack Compose, com navegação Conversa, Modelo e Ajustes.
- Implementação byte-level BPE em Python para treinamento/exportação JSON.
- Implementação Kotlin de encode/decode com a mesma convenção de IDs.
- Testes Python e Android para round-trip, português, acentos, emojis, tokens especiais e regras de merge.
- GitHub Actions para testar o tokenizador Python, executar testes Android e compilar o APK Debug.
- Documentação de arquitetura, tokenizador, roadmap e compilação.
- Aplicativo sem permissão INTERNET nesta fase.

## O que ainda não existe

- Vocabulário/tokenizador de produção treinado em corpus licenciado e incorporado ao APK.
- Modelo de linguagem, Transformer e pesos treinados.
- Runtime de inferência e geração autoregressiva.

A conversa permanece bloqueada enquanto os componentes reais de modelo e inferência não estiverem prontos. Isso evita confundir a interface com uma IA funcional.

## Rodar os testes do tokenizador

Requer Python 3.12 ou superior, sem instalar bibliotecas externas:

~~~bash
python -m unittest discover -s training/tests -v
~~~

Treinar um vocabulário de demonstração:

~~~bash
python -m training.tokenizer.train --input training/examples/demo_corpus.txt --output build/god-tokenizer-demo.json --vocab-size 320
~~~

O corpus de demonstração é sintético e serve somente para verificar o pipeline. Ele não treina o modelo de linguagem e não deve ser tratado como vocabulário de produção.

Consulte docs/TOKENIZER.md para a convenção de IDs, formato JSON, treinamento e limitações.

## Requisitos Android

- JDK 17.
- Android SDK Platform 36 e Build Tools 36.0.0.
- Android Gradle Plugin 8.13.2.
- Kotlin 2.2.21.
- Gradle 8.13.
- Compose BOM 2025.12.00.

Compile o app com:

~~~bash
./gradlew testDebugUnitTest assembleDebug
~~~

O APK Debug será gerado em app/build/outputs/apk/debug/app-debug.apk.

## Organização

- app/: aplicativo Android, interface e implementação Kotlin do tokenizador.
- training/: implementação Python, treinamento BPE e testes.
- docs/: arquitetura, tokenizador, roadmap e compilação.
- .github/workflows/android-ci.yml: testes e compilação automatizada.

## Validação

A Fase 1 teve os testes unitários e assembleDebug aprovados no GitHub Actions. O upload do APK naquele run não foi concluído porque a cota de armazenamento de artefatos do GitHub Actions estava esgotada. A Fase 2 adiciona testes Python e Kotlin ao mesmo workflow; o estado desta nova execução deve ser conferido em Actions.
