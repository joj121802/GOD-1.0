# Tokenizador GOD 1.0

## Decisão

A Fase 2 usa **byte-level BPE**. O texto é convertido para UTF-8 e o algoritmo aprende pares frequentes de bytes/tokens. Como o vocabulário base contém todos os 256 valores de byte, acentos, pontuação, espaços, símbolos e emojis não dependem de uma lista fixa de caracteres.

A implementação existe em duas linguagens:

- **Python:** treinamento, serialização JSON e encode/decode em training/tokenizer/.
- **Kotlin:** encode/decode em app/src/main/java/com/godai/app/core/tokenizer/, com a mesma convenção de IDs e pronto para a futura integração do arquivo do modelo.

## Convenção de IDs

| IDs | Conteúdo |
|---|---|
| 0 | PAD |
| 1 | BOS |
| 2 | EOS |
| 3 | UNK |
| 4 a 259 | Bytes 00 a ff, nessa ordem |
| 260 em diante | Tokens aprendidos, na ordem dos merges |

Cada regra de merge tem três inteiros: [left_id, right_id, result_id]. O ID de resultado é sempre o próximo ID de vocabulário. Empates na frequência são resolvidos pela dupla numérica (left_id, right_id), tornando o treinamento determinístico. Documentos são processados separadamente para impedir merges atravessando fronteiras de documentos.

## Rodar o treinamento de demonstração

Na raiz do repositório, com Python 3.12 ou superior:

~~~bash
python -m training.tokenizer.train \\
  --input training/examples/demo_corpus.txt \\
  --output build/god-tokenizer-demo.json \\
  --vocab-size 320
~~~

O comando cria o JSON, informa o tamanho final, a quantidade de merges e o SHA-256 do arquivo. O JSON é gravado no diretório informado; o exemplo o coloca em build/, que não deve ser versionado como vocabulário de produção.

Testes:

~~~bash
python -m unittest discover -s training/tests -v
~~~

## Limites desta etapa

- O corpus em training/examples/demo_corpus.txt é sintético e serve somente para validar o pipeline. Não é um corpus de treinamento do modelo de linguagem.
- O tokenizador pode ser treinado e exportado, mas nenhum vocabulário de produção foi escolhido ou incorporado ao APK nesta etapa.
- A tela Android continua sem geração. O modelo de linguagem, os pesos, o runtime e o carregamento do arquivo JSON no app ainda estão pendentes.
- Treinar o tokenizador não treina o Transformer.

Antes de congelar o vocabulário de produção, será necessário escolher um corpus com licença compatível, registrar sua origem/licença, treinar uma versão, revisar o tamanho e guardar o SHA-256 do artefato aprovado.


## Android JSON loading

Android exposes `ByteBpeTokenizer.fromJson(json)` for the same schema emitted
by Python's `ByteBPETokenizer.save()`. The loader validates format/version,
special-token IDs, vocabulary strings and merge triples before constructing
the tokenizer. Production vocabulary selection, asset packaging and hash
pinning remain separate release steps.
