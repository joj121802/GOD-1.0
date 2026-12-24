# GOD 1.0

**Projeto de IA própria, com inferência local como objetivo final.**

> Estado atual: Fase 1 (estrutura Android e interface inicial). O GOD 1.0 ainda **não possui tokenizador, pesos treinados, Transformer implementado ou geração neural**. A interface deixa essa condição explícita e não cria respostas simuladas.

## O que existe nesta entrega

- Aplicativo Android em Kotlin + Jetpack Compose.
- Navegação inicial entre Conversa, Modelo e Ajustes.
- Indicadores honestos de disponibilidade do tokenizador, pesos e motor de inferência.
- Aplicativo sem permissão `INTERNET` nesta fase.
- Testes unitários para a regra de prontidão do modelo.
- Teste instrumentado básico da interface.
- GitHub Actions para executar testes, gerar APK Debug e publicar o APK como artefato.
- Documentação de arquitetura, etapas e compilação.

## O que ainda não existe

- Nenhum modelo de linguagem treinado.
- Nenhum conjunto de dados incorporado.
- Nenhum tokenizador implementado.
- Nenhuma operação Transformer implementada em Kotlin/C++.
- Nenhuma geração autoregressiva ativa.

A área de conversa fica bloqueada enquanto os componentes reais não estiverem prontos. Isso evita confundir uma tela demonstrativa com uma IA funcional.

## Requisitos de desenvolvimento

- JDK 17.
- Android SDK Platform 36 e Build Tools 37.0.0.
- Gradle 9.9.3 (o script `gradlew` deste pacote consegue baixar a distribuição quando `gradle` não está instalado; requer `curl` e `unzip` em Linux/macOS/Termux ou PowerShell no Windows).
- Android Gradle Plugin 9.6.0.

## Abrir e compilar

1. Extraia o pacote.
2. Abra a pasta `god-1.0` no Android Studio atualizado.
3. Aguarde a sincronização do Gradle e instale o Android SDK 36 caso solicitado.
4. Execute `:app:assembleDebug`.

Via terminal:

```bash
./gradlew testDebugUnitTest assembleDebug
```

No Windows:

```bat
gradlew.bat testDebugUnitTest assembleDebug
```

O APK Debug, quando compilado, ficará em `app/build/outputs/apk/debug/app-debug.apk`.

### Nota sobre o Gradle Wrapper

Para manter este pacote sem binários baixados, `gradlew` e `gradlew.bat` são pequenos scripts de bootstrap que iniciam a distribuição Gradle 9.9.3; não são os scripts oficiais gerados com `gradle wrapper`. O workflow do GitHub Actions usa a distribuição fixada e gera o wrapper oficial no runner antes da compilação.

## Organização

```text
god-1.0/
├── .github/workflows/android-ci.yml
├── app/
│   ├── src/main/java/com/godai/app/
│   │   ├── MainActivity.kt
│   │   ├── GodApp.kt
│   │   ├── core/model/ModelReadiness.kt
│   │   └── ui/theme/
│   ├── src/test/...
│   └── src/androidTest/...
├── docs/
│   ├── ARCHITECTURE.md
│   ├── ROADMAP.md
│   └── BUILDING.md
├── gradle/wrapper/gradle-wrapper.properties
├── build.gradle.kts
├── settings.gradle.kts
└── README.md
```

## Próxima validação

A Fase 1 só deve ser marcada como validada depois de executar `testDebugUnitTest` e `assembleDebug` em um runner Android/Gradle. O ambiente em que este pacote foi montado não contém Android SDK nem Gradle instalado, então o APK não foi compilado aqui.
