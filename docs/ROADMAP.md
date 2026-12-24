# Roadmap e critérios de validação

## Fase 1 — Estrutura Android (atual)

- [x] Criar estrutura de módulos Android e documentação inicial.
- [x] Configurar Kotlin, Compose e Gradle.
- [x] Criar interface inicial com navegação.
- [x] Expor status de tokenizador, pesos e runtime sem simular uma IA.
- [x] Criar testes unitários e instrumentados.
- [x] Criar workflow de CI para APK Debug.
- [ ] Executar o workflow e confirmar `testDebugUnitTest` + `assembleDebug`.
- [ ] Criar o repositório GitHub remoto `GOD-1.0` e publicar esta estrutura.

**Critério de saída:** workflow verde e APK Debug gerado como artefato.

## Fase 2 — Tokenizador

- Definir algoritmo (comparar BPE e Unigram com foco em português).
- Construir vocabulário especial e versionado.
- Implementar encode/decode determinísticos.
- Testar acentos, pontuação, espaços, emojis, entradas vazias e round-trip.
- Fixar versão e hash do vocabulário.

**Critério de saída:** corpus de testes aprovado e vocabulário reproduzível.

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
