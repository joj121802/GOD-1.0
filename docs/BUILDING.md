# Compilação e CI

## Ambiente Android

- JDK 17.
- Android SDK Platform 36.
- Android Build Tools 36.0.0.
- Android Gradle Plugin 8.13.2.
- Kotlin 2.2.21.
- Gradle 8.13.

Comandos:

~~~bash
./gradlew testDebugUnitTest
./gradlew assembleDebug
~~~

O APK Debug fica em app/build/outputs/apk/debug/app-debug.apk.

## Ambiente Python

- Python 3.12 ou superior.
- Nenhuma dependência externa para treinar/testar o tokenizador.

~~~bash
python -m unittest discover -s training/tests -v
python -m training.tokenizer.train --input training/examples/demo_corpus.txt --output build/god-tokenizer-demo.json --vocab-size 320
~~~

## GitHub Actions

O workflow .github/workflows/android-ci.yml testa o tokenizador Python, executa testes unitários Android e compila o APK Debug em cada push/pull request.

O upload do APK é uma etapa separada. Em uma execução anterior, a compilação e os testes passaram, mas o upload foi bloqueado porque a cota de armazenamento de artefatos do GitHub Actions estava esgotada. Verifique o resultado de cada etapa em Actions, sem confundir falha de upload com falha de compilação.
