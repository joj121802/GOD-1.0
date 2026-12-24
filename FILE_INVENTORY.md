# File inventory

## Android
- app/src/main/java/com/godai/app/: aplicação Compose.
- app/src/main/java/com/godai/app/core/tokenizer/ByteBpeTokenizer.kt: encoder/decoder Kotlin byte-level BPE.
- app/src/test/java/com/godai/app/core/tokenizer/ByteBpeTokenizerTest.kt: testes Kotlin do tokenizador.

## Python
- training/tokenizer/bpe.py: BPE, encode/decode, validação e serialização JSON.
- training/tokenizer/train.py: CLI de treinamento do vocabulário.
- training/tests/test_bpe.py: testes unitários Python.
- training/examples/demo_corpus.txt: corpus sintético exclusivo para demonstração do pipeline.

## Documentação e automação
- docs/TOKENIZER.md: formato, IDs, comandos e limites.
- docs/ARCHITECTURE.md: arquitetura do projeto.
- docs/ROADMAP.md: fases e critérios de validação.
- .github/workflows/android-ci.yml: testes Python/Android e build Debug.
