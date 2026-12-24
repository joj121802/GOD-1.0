package com.godai.app.core.tokenizer

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class ByteBpeTokenizerTest {
    private fun tokenizerWithThMerge(): ByteBpeTokenizer {
        val vocabulary = mutableListOf("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")
        vocabulary += (0..255).map { it.toString(16).padStart(2, '0') }
        vocabulary += "7468" // UTF-8 bytes for "th"
        return ByteBpeTokenizer(
            vocabulary = vocabulary,
            merges = listOf(BpeMerge(leftId = 4 + 0x74, rightId = 4 + 0x68, resultId = 260))
        )
    }

    @Test
    fun frequentPairUsesThePythonVocabularyIdConvention() {
        val tokenizer = tokenizerWithThMerge()
        assertEquals(listOf(260), tokenizer.encode("th"))
        assertEquals("th", tokenizer.decode(listOf(260)))
    }

    @Test
    fun portugueseAndEmojiRoundTripThroughUtf8Bytes() {
        val tokenizer = tokenizerWithThMerge()
        val text = "Olá, coração! 😀 🚀 🏀"
        assertEquals(text, tokenizer.decode(tokenizer.encode(text)))
    }

    @Test
    fun specialTokensAreOptional() {
        val tokenizer = tokenizerWithThMerge()
        val ids = tokenizer.encode("GOD", addBos = true, addEos = true)
        assertEquals(ByteBpeTokenizer.BOS_ID, ids.first())
        assertEquals(ByteBpeTokenizer.EOS_ID, ids.last())
        assertEquals("GOD", tokenizer.decode(ids))
        assertEquals("<|bos|>GOD<|eos|>", tokenizer.decode(ids, skipSpecialTokens = false))
    }

    @Test
    fun loadsPythonTokenizerJsonSchema() {
        val json = tokenizerVocabularyJson()
        val loaded = ByteBpeTokenizer.fromJson(json)
        assertEquals(261, loaded.vocabSize)
        assertEquals(listOf(260), loaded.encode("th"))
        assertEquals("Olá 😀", loaded.decode(loaded.encode("Olá 😀")))
    }

    @Test
    fun rejectsUnsupportedJsonVersion() {
        val json = tokenizerVocabularyJson().replace("\"version\":1", "\"version\":2")
        assertThrows(IllegalArgumentException::class.java) {
            ByteBpeTokenizer.fromJson(json)
        }
    }

    @Test
    fun rejectsFractionalJsonMergeIds() {
        val json = tokenizerVocabularyJson().replace("[120,108,260]", "[120.5,108,260]")
        assertThrows(IllegalArgumentException::class.java) {
            ByteBpeTokenizer.fromJson(json)
        }
    }

    @Test
    fun rejectsFractionalJsonVersions() {
        val json = tokenizerVocabularyJson().replace("\"version\":1", "\"version\":1.5")
        assertThrows(IllegalArgumentException::class.java) {
            ByteBpeTokenizer.fromJson(json)
        }
    }

    private fun tokenizerVocabularyJson(): String {
        val vocab = mutableListOf("\"<|pad|>\"", "\"<|bos|>\"", "\"<|eos|>\"", "\"<|unk|>\"")
        vocab += (0..255).map { "\"" + it.toString(16).padStart(2, '0') + "\"" }
        vocab += "\"7468\""
        return """{"format":"god-byte-bpe","version":1,"special_tokens":{"<|pad|>":0,"<|bos|>":1,"<|eos|>":2,"<|unk|>":3},"vocab":[${vocab.joinToString(",")}],"merges":[[120,108,260]]}"""
    }

    @Test
    fun invalidMergeIsRejected() {
        val vocabulary = mutableListOf("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")
        vocabulary += (0..255).map { it.toString(16).padStart(2, '0') }
        vocabulary += "ffff"
        assertThrows(IllegalArgumentException::class.java) {
            ByteBpeTokenizer(vocabulary, listOf(BpeMerge(4, 5, 260)))
        }
    }
}
