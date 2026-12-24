# Nexus 1.0: especificação técnica

## Identidade

- Nome: Nexus 1.0
- ID: `nexus-1.0`
- Versão do formato de checkpoint: `god-transformer/1`
- Aplicativo hospedeiro: GOD 1.0
- Família arquitetural: Transformer decoder-only autorregressivo
- Origem dos pesos: inicialização aleatória e treinamento executado neste projeto
- Dependências de inferência: ONNX Runtime no Android, sem chamadas de rede

PyTorch e ONNX são ferramentas e formatos de implementação. Não são modelos-base e não fornecem pesos pré-treinados ao Nexus. Nenhum checkpoint de GPT, Llama, Gemma ou outro modelo é importado.

## Arquitetura da versão inicial

A implementação está em `training/model/transformer.py` e é composta por:

1. Embedding de tokens BPE e embedding posicional aprendido.
2. Dropout de embeddings.
3. Blocos Transformer Pre-LayerNorm.
4. Atenção multi-head causal, com projeção conjunta Q/K/V e máscara triangular.
5. Conexões residuais.
6. Rede feed-forward com GELU.
7. LayerNorm final.
8. Projeção para o vocabulário com pesos compartilhados com o embedding de tokens.
9. Objetivo de treinamento: cross-entropy do próximo token.

A configuração é explícita em `training/model/config.py`. O perfil inicial do script de treino usa dimensão 256, 8 cabeças, 6 blocos e dimensão feed-forward 1024. O tamanho do vocabulário e o contexto são determinados pelo tokenizador e pelos dados usados no treinamento.

## Treinamento

O treinamento deve usar apenas um corpus que tenha licença ou autorização documentada. O pipeline:

- separa documentos em conjuntos de treino e validação;
- mantém documentos separados para evitar janelas cruzando fronteiras;
- otimiza com AdamW;
- limita a norma dos gradientes;
- acompanha loss de treino e validação;
- salva o melhor checkpoint por loss de validação;
- registra hashes do corpus e do tokenizador, origem, licença, configuração e seed.

O corpus demonstrativo do repositório é apenas para testes técnicos. Não é material suficiente para alegar capacidade conversacional.

## Portas de qualidade para declarar uma versão treinada

Uma versão não pode ser marcada como pronta apenas porque o script terminou. Antes disso, devem existir:

- corpus de produção com direitos de uso verificados;
- tokenizador final congelado e identificado por hash;
- checkpoint treinado e carregável;
- relatório de avaliação em conjunto separado, sem vazamento de treino;
- exportação ONNX validada pelo checker;
- teste de paridade numérica PyTorch/ONNX;
- teste do pacote no ONNX Runtime Android em aparelho real;
- testes qualitativos em português, com registro de falhas e limitações.

## Estado atual

A arquitetura, o pipeline e os formatos estão implementados. Isso não significa que o Nexus já foi treinado. O repositório ainda não contém um checkpoint de produção nem um ONNX treinado. O próximo marco é validar integralmente o pipeline e, depois, treinar com um corpus autorizado e adequado.
