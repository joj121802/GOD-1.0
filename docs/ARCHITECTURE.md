# Arquitetura GOD 1.0

## Princípios

1. O aplicativo Android é a camada de apresentação e gerenciamento.
2. O runtime deve expor estado verificável e uma interface de geração, sem respostas fixas como substituto de inferência.
3. O tokenizador, os pesos e o runtime são componentes independentes e versionados.
4. O aplicativo deve funcionar offline por padrão. Permissão de rede só será considerada quando houver recurso online explícito.
5. Treinamento e inferência são problemas distintos: o pipeline de treinamento será desenvolvido em Python; o celular será inicialmente alvo de inferência compacta.

## Camadas

- app: interface Android em Kotlin/Compose, histórico, configurações e implementação Kotlin de encode/decode BPE.
- training: treinamento/exportação do tokenizador, futuros experimentos PyTorch, preparação de dados, checkpoints e avaliação.
- engine: futuras operações numéricas, runtime de inferência e integração JNI/C++ quando benchmarks justificarem.
- model: configuração e artefatos versionados, sem pesos fictícios no repositório.

## Estado atual

Implementado:
- Navegação Android e estado explícito dos componentes.
- Tokenizador byte-level BPE em Python, com treinamento determinístico, serialização JSON e encode/decode.
- Encoder/decoder Kotlin com a mesma convenção de IDs.
- Testes para português, Unicode, emojis, caracteres especiais, fronteiras de documentos e validação de merges.

Pendente:
- Selecionar corpus de produção com licença compatível e congelar o vocabulário final.
- Adaptador de carregamento JSON e instalação do vocabulário no Android.
- Transformer, pesos, treino do modelo e runtime de inferência.

## Convenção do tokenizador

Quatro tokens especiais ocupam IDs 0 a 3; os IDs 4 a 259 mapeiam todos os bytes UTF-8 possíveis; merges aprendidos começam no ID 260. Python e Kotlin seguem essa convenção, documentada em docs/TOKENIZER.md.

## Decisões técnicas Android

- Android minSdk 26, compileSdk 36, targetSdk 36.
- Android Gradle Plugin 8.13.2.
- Kotlin 2.2.21 e Compose BOM 2025.12.00.
- Gradle 8.13 e JDK 17.
- Sem android.permission.INTERNET nesta fase.

## Nota de viabilidade

Um Transformer autorregressivo treinável é viável como projeto de pesquisa em escala pequena, mas o treinamento completo no telefone não deve ser o primeiro alvo. O Edge 60 Neo tem recursos limitados pela memória disponível ao sistema, largura de banda e temperatura. A estratégia é treinar e avaliar modelos pequenos em ambiente de desenvolvimento e depois otimizar inferência local. Os 12 GB de RAM nominais não ficam integralmente disponíveis ao aplicativo.
