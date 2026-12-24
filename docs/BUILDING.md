# Compilação e CI

## Ambiente

- JDK 17.
- Android SDK Platform 36.
- Android Build Tools 36.0.0.
- Android Gradle Plugin 8.13.2.
- Kotlin 2.2.21.
- Gradle 8.13.

Comandos:

```bash
./gradlew testDebugUnitTest
./gradlew assembleDebug
```

O APK Debug fica em `app/build/outputs/apk/debug/app-debug.apk`.

## GitHub Actions

O workflow `.github/workflows/android-ci.yml` executa testes unitários e compila o APK Debug em cada push/pull request. A compilação e os testes foram concluídos com sucesso no run mais recente. O upload do artefato falhou porque a cota de armazenamento de artefatos do GitHub Actions está esgotada.

## Limitação da entrega

O APK foi compilado no runner do GitHub, mas não pôde ser anexado ao run devido à cota de armazenamento. Não declarar o APK como disponível para download até que o upload seja concluído.
