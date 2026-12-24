# GOD 1.0

**Projeto de IA própria, com inferência local como objetivo final.**

> Estado atual: Fase 1. O GOD 1.0 ainda não possui tokenizador, pesos treinados, Transformer implementado ou geração neural. A interface deixa essa condição explícita e não cria respostas simuladas.

## O que existe nesta entrega

- Aplicativo Android em Kotlin + Jetpack Compose.
- Navegação inicial entre Conversa, Modelo e Ajustes.
- Indicadores de disponibilidade do tokenizador, pesos e motor de inferência.
- Aplicativo sem permissão INTERNET nesta fase.
- Testes unitários e instrumentados.
- GitHub Actions para executar testes e compilar o APK Debug.
- Documentação de arquitetura, etapas e compilação.

## O que ainda não existe

- Modelo de linguagem treinado ou corpus incorporado.
- Tokenizador implementado.
- Operações Transformer em Kotlin/C++.
- Geração autoregressiva ativa.

A conversa fica bloqueada enquanto os componentes reais não estiverem prontos. Isso evita confundir uma interface demonstrativa com uma IA funcional.

## Requisitos

- JDK 17.
- Android SDK Platform 36 e Build Tools 36.0.0.
- Android Gradle Plugin 8.13.2.
- Kotlin 2.2.21.
- Gradle 8.13.
- Compose BOM 2025.12.00.

## Abrir e compilar

Abra a pasta do projeto no Android Studio e aguarde a sincronização do Gradle. Via terminal:

```bash
./gradlew testDebugUnitTest assembleDebug
```

O APK Debug será gerado em `app/build/outputs/apk/debug/app-debug.apk`.

## Organização

- `app/`: aplicativo Android e interface.
- `docs/`: arquitetura, roadmap e compilação.
- `.github/workflows/android-ci.yml`: testes e compilação automatizada.

## Validação

O workflow do GitHub Actions executou com sucesso os testes unitários e `assembleDebug`. O envio do APK como artefato não foi concluído porque a cota de armazenamento de artefatos do GitHub Actions está esgotada. Isso não invalida a compilação, mas impede baixar o APK desse run.
