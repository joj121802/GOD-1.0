# Arquitetura inicial

## Princípios

1. O aplicativo Android é a camada de apresentação e gerenciamento.
2. O runtime deve expor estado verificável e uma interface de geração, sem incluir respostas fixas como substituto de inferência.
3. O tokenizador, os pesos e o runtime são componentes independentes e versionados.
4. O aplicativo deve funcionar offline por padrão. Permissão de rede só será considerada quando houver recurso online explícito.
5. Treinamento e inferência são problemas distintos: o pipeline de treinamento será desenvolvido em ambiente Python/PyTorch; o celular será inicialmente alvo de inferência compacta.

## Camadas planejadas

- `app`: interface Android em Kotlin/Compose, histórico e configurações.
- `core/tokenizer`: codificação e decodificação de tokens, vocabulário e testes.
- `engine`: operações numéricas, runtime de inferência e futura integração JNI/C++.
- `training`: experimentos PyTorch, preparação de dados, checkpoint e avaliação.
- `model`: configuração e artefatos versionados do modelo, sem pesos falsos no repositório.

## Estado na Fase 1

Implementado: navegação da interface, estado explícito dos componentes, tema e testes da regra de prontidão.

Ainda não implementado: as camadas acima de `app` que executam ML. Não existe caminho de geração no aplicativo nesta entrega.

## Decisões técnicas iniciais

- Android `minSdk 26`, `compileSdk 36`, `targetSdk 36`.
- Kotlin 2.5.0 e Compose Compiler Gradle Plugin alinhado à versão do Kotlin.
- Android Gradle Plugin 9.6.0 / Gradle 9.9.3 / JDK 17.
- Compose BOM 2026.09.00 para manter bibliotecas Compose alinhadas.
- Sem `android.permission.INTERNET` enquanto não houver necessidade aprovada.

## Nota de viabilidade

Um Transformer autorregressivo treinável é viável como projeto de pesquisa em escala pequena, mas o treinamento completo no telefone não deve ser o primeiro alvo. O Edge 60 Neo tem recursos limitados por memória disponível ao sistema, largura de banda e temperatura. A estratégia recomendada é treinar e avaliar modelos pequenos em ambiente de desenvolvimento; depois converter pesos e otimizar inferência local. Os 12 GB de RAM nominais não ficam integralmente disponíveis ao aplicativo.
