package com.godai.app.core.tokenizer

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets

/** A merge learned by the Python trainer, with the same token IDs and order. */
data class BpeMerge(
    val leftId: Int,
    val rightId: Int,
    val resultId: Int
)

/**
 * Byte-level BPE encoder/decoder for the GOD tokenizer JSON schema.
 * The JSON adapter and model-file loading are kept for the runtime integration phase.
 */
class ByteBpeTokenizer(
    vocabulary: List<String>,
    merges: List<BpeMerge>
) {
    private val vocabulary: List<String> = vocabulary.toList()
    private val merges: List<BpeMerge> = merges.toList()

    init {
        require(this.vocabulary.size >= BASE_VOCAB_SIZE) {
            "The vocabulary must contain the four special tokens and all 256 byte tokens."
        }
        require(this.vocabulary.take(BYTE_OFFSET) == SPECIAL_TOKENS) {
            "Special tokens must occupy IDs 0 through 3 in the expected order."
        }
        for (byteValue in 0..255) {
            require(this.vocabulary[BYTE_OFFSET + byteValue] == byteValue.toHex()) {
                "Byte token IDs must map to 00..ff in order."
            }
        }
        require(this.vocabulary.size == BASE_VOCAB_SIZE + this.merges.size) {
            "Every merge must add exactly one vocabulary entry."
        }
        val seenPairs = mutableSetOf<Pair<Int, Int>>()
        this.merges.forEachIndexed { index, merge ->
            require(merge.resultId == BASE_VOCAB_SIZE + index) {
                "Merge result IDs must follow vocabulary order."
            }
            require(merge.leftId in BYTE_OFFSET until merge.resultId) {
                "Left merge token must already exist and cannot be special."
            }
            require(merge.rightId in BYTE_OFFSET until merge.resultId) {
                "Right merge token must already exist and cannot be special."
            }
            require(this.vocabulary[merge.resultId] ==
                this.vocabulary[merge.leftId] + this.vocabulary[merge.rightId]
            ) {
                "Merge result must be the concatenation of its source tokens."
            }
            require(seenPairs.add(merge.leftId to merge.rightId)) {
                "A merge pair cannot be repeated."
            }
        }
        this.vocabulary.drop(BASE_VOCAB_SIZE).forEach(::hexToBytes)
    }

    val vocabSize: Int
        get() = vocabulary.size

    fun encode(text: String, addBos: Boolean = false, addEos: Boolean = false): List<Int> {
        val tokens = text.toByteArray(StandardCharsets.UTF_8)
            .map { (it.toInt() and 0xff) + BYTE_OFFSET }
            .toMutableList()

        merges.forEach { merge ->
            val merged = ArrayList<Int>(tokens.size)
            var index = 0
            while (index < tokens.size) {
                if (index + 1 < tokens.size &&
                    tokens[index] == merge.leftId &&
                    tokens[index + 1] == merge.rightId
                ) {
                    merged.add(merge.resultId)
                    index += 2
                } else {
                    merged.add(tokens[index])
                    index += 1
                }
            }
            tokens.clear()
            tokens.addAll(merged)
        }

        if (addBos) tokens.add(0, BOS_ID)
        if (addEos) tokens.add(EOS_ID)
        return tokens
    }

    fun decode(tokenIds: Iterable<Int>, skipSpecialTokens: Boolean = true): String {
        val output = ByteArrayOutputStream()
        tokenIds.forEach { tokenId ->
            require(tokenId in vocabulary.indices) { "Token ID is outside the vocabulary: " + tokenId }
            if (tokenId < BYTE_OFFSET) {
                if (!skipSpecialTokens) {
                    output.write(SPECIAL_TOKENS[tokenId].toByteArray(StandardCharsets.UTF_8))
                }
            } else {
                output.write(hexToBytes(vocabulary[tokenId]))
            }
        }

        val decoder = StandardCharsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
        return try {
            decoder.decode(ByteBuffer.wrap(output.toByteArray())).toString()
        } catch (error: Exception) {
            throw IllegalArgumentException("Token IDs do not form valid UTF-8 text.", error)
        }
    }

    private fun hexToBytes(hex: String): ByteArray {
        require(hex.isNotEmpty() && hex.length % 2 == 0) { "Token bytes must be non-empty even-length hex." }
        val bytes = ByteArray(hex.length / 2)
        for (index in bytes.indices) {
            val high = hex[index * 2].digitToIntOrNull(16)
            val low = hex[index * 2 + 1].digitToIntOrNull(16)
            require(high != null && low != null) { "Invalid hexadecimal token." }
            bytes[index] = ((high shl 4) or low).toByte()
        }
        require(bytes.joinToString("") { (it.toInt() and 0xff).toHex() } == hex) {
            "Token hex must use canonical lowercase form."
        }
        return bytes
    }

    private fun Int.toHex(): String = toString(16).padStart(2, '0')

    companion object {
        const val PAD_ID = 0
        const val BOS_ID = 1
        const val EOS_ID = 2
        const val UNK_ID = 3
        private const val BYTE_OFFSET = 4
        private const val BASE_VOCAB_SIZE = BYTE_OFFSET + 256
        private val SPECIAL_TOKENS = listOf("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")
    }
}
