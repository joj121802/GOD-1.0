# Roadmap e critérios de validação

## Fase 1 — Estrutura Android (concluída)

- [x] Criar a estrutura do módulo Android e documentação.
- [x] Configurar Kotlin, Compose e Gradle.
- [x] Criar interface inicial com navegação.
- [x] Expor estado do tokenizador, pesos e runtime sem simular uma IA.
- [x] Criar testes unitários e instrumentados.
- [x] Publicar o repositório e configurar GitHub Actions.
- [x] Validar testes unitários Android e assembleDebug.

**Critério atingido:** compilação Android e testes da base aprovados no CI. O upload do APK do primeiro run ficou bloqueado por cota de artefatos.

## Fase 2 — Tokenizador byte-level BPE (em validação)

- [x] Definir BPE em bytes UTF-8 para cobertura universal de caracteres.
- [x] Reservar tokens especiais e definir IDs estáveis/versionados.
- [x] Implementar treinamento determinístico, encode/decode e exportação JSON em Python.
- [x] Implementar encode/decode Kotlin com a mesma convenção de IDs.
- [x] Testar português, acentos, pontuação, espaços, emojis, vazio, round-trip e merges inválidos.
- [x] Incluir testes Python e Android no GitHub Actions.
- [ ] Executar o novo CI e confirmar todos os testes.
- [ ] Selecionar corpus licenciado de produção, gerar e revisar o vocabulário final, registrar SHA-256 e preparar o asset Android.

**Critério de saída:** CI verde; vocabulário de produção reproduzível, licenciado e versionado; testes de compatibilidade Python/Kotlin aprovados.

## Fase 3 — Transformer

- Definir dimensões pequenas para o primeiro experimento.
- Implementar embeddings, posição, causal mask, multi-head self-attention, MLP, normalização e residuals.
- Testar formas, causalidade, gradientes e comparação numérica com uma implementação de referência.
- Manter a implementação de pesquisa em PyTorch antes da otimização nativa.

**Critério de saída:** testes de arquitetura passam e o modelo consegue completar um forward pass reproduzível.

## Fase 4 — Treinamento

- Selecionar dados documentados com licença compatível e atribuição registrada.
- Remover dados pessoais e avaliar qualidade/duplicação do corpus.
- Implementar next-token prediction, cross-entropy, checkpoint e retomada.
- Medir perda de treino/validação e registrar hiperparâmetros.
- Publicar cartões de modelo e proveniência dos dados.

**Critério de saída:** checkpoint real, avaliação reproduzível e documentação de dados/licenças.

## Fase 5 — Runtime Android

- Definir formato de exportação com base em medições.
- Implementar carregamento de pesos, tokenização e geração incremental.
- Integrar C++/JNI somente onde benchmarks mostrarem benefício.
- Medir memória, tokens/s, aquecimento e bateria no dispositivo.
- Impor limites de contexto e geração para evitar pressão excessiva de memória.

**Critério de saída:** inferência real offline em aparelho físico, com logs e benchmarks.

## Fase 6 — Versão 1.0

- Integrar conversa/histórico com runtime real.
- Implementar controles de geração conectados aos parâmetros reais.
- Testar modo avião, persistência, cancelamento e recuperação após interrupção.
- Criar APK de release assinado pelo proprietário.

**Critério de saída:** testes de aceitação offline aprovados; sem respostas simuladas.
