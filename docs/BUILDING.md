# Compilação e CI

## Ambiente local

- JDK 17.
- Android SDK Platform 36.
- Android Build Tools 37.0.0.
- Gradle 9.9.3.

Comandos:

```bash
./gradlew --version
./gradlew testDebugUnitTest
./gradlew assembleDebug
```

O script `gradlew` é um bootstrap leve que procura `gradle` no PATH e, se não encontrar, baixa a distribuição 9.9.3. Não inclui o `gradle-wrapper.jar` oficial para evitar incluir um binário que não pôde ser verificado nesta sessão. O workflow gera o wrapper oficial no runner.

## GitHub Actions

O workflow `.github/workflows/android-ci.yml` executa testes unitários e cria o APK Debug em cada push/pull request. O APK aparece na seção **Actions → execução do workflow → Artifacts**.

## Falhas comuns

- **SDK 36 ausente:** instalar `platforms;android-36` e `build-tools;37.0.0` pelo SDK Manager.
- **JDK incompatível:** usar JDK 17.
- **Falha no download do Gradle/dependências:** verificar conectividade e tentar novamente; a primeira compilação baixa dependências.
- **Sem APK:** conferir primeiro o resultado de `testDebugUnitTest` e `assembleDebug` no workflow.

## Escopo de validação desta entrega

A pasta foi estruturada e os arquivos foram verificados estaticamente. O ambiente desta sessão tem Java 21, mas não tem Gradle nem Android SDK e não possui acesso de rede para baixar esses componentes. Portanto, nenhum APK foi produzido ou declarado como compilado nesta sessão.
