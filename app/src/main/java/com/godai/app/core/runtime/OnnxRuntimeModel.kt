package com.godai.app.core.runtime

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.godai.app.core.tokenizer.ByteBpeTokenizer
import com.google.gson.JsonParser
import java.io.File
import java.io.FileInputStream
import java.nio.LongBuffer
import java.security.MessageDigest
import kotlin.math.exp
import kotlin.random.Random

/**
 * Local ONNX Runtime bridge for the GOD decoder-only Transformer.
 *
 * The model, manifest and tokenizer are loaded from local files. This class
 * never opens a network connection.
 */
class OnnxRuntimeModel private constructor(
    private val environment: OrtEnvironment,
    private val session: OrtSession,
    private val sessionOptions: OrtSession.SessionOptions,
    val tokenizer: ByteBpeTokenizer,
    private val maxSequenceLength: Int,
    private val inputName: String,
    private val outputName: String
) : AutoCloseable {

    fun nextTokenLogits(tokenIds: LongArray): FloatArray {
        check(tokenIds.isNotEmpty()) { "At least one input token is required." }
        require(tokenIds.size <= maxSequenceLength) { "Input exceeds the model context length." }
        require(tokenIds.all { it >= 0L && it < tokenizer.vocabSize.toLong() }) {
            "Input contains a token outside the tokenizer vocabulary."
        }

        val shape = longArrayOf(1L, tokenIds.size.toLong())
        OnnxTensor.createTensor(environment, LongBuffer.wrap(tokenIds), shape).use { input ->
            session.run(mapOf(inputName to input)).use { result ->
                val output = result.get(outputName).orElseThrow { IllegalStateException("Missing logits output.") } as? OnnxTensor
                    ?: throw IllegalStateException("The ONNX logits output is not a tensor.")
                @Suppress("UNCHECKED_CAST")
                val values = output.value as? Array<Array<FloatArray>>
                    ?: throw IllegalStateException("Unexpected ONNX logits tensor shape.")
                require(values.size == 1 && values[0].isNotEmpty()) {
                    "ONNX logits must have shape [1, sequence, vocabulary]."
                }
                val logits = values[0].last()
                require(logits.size == tokenizer.vocabSize) {
                    "Model output vocabulary does not match the tokenizer."
                }
                require(logits.all { it.isFinite() }) { "Model returned non-finite logits." }
                return logits.copyOf()
            }
        }
    }

    fun generate(
        prompt: String,
        maxNewTokens: Int = 64,
        temperature: Float = 0.8f,
        topK: Int = 40,
        seed: Int = 42
    ): String {
        require(maxNewTokens >= 0) { "maxNewTokens cannot be negative." }
        require(temperature.isFinite() && temperature > 0f) { "temperature must be finite and positive." }
        require(topK > 0) { "topK must be positive." }

        val generated = tokenizer.encode(prompt, addBos = true).toMutableList()
        if (generated.isEmpty()) generated.add(ByteBpeTokenizer.BOS_ID)
        val promptTokenCount = generated.size
        val random = Random(seed)

        var step = 0
        while (step < maxNewTokens) {
            val context = generated.takeLast(maxSequenceLength).map(Int::toLong).toLongArray()
            val logits = nextTokenLogits(context)
            val next = sampleToken(logits, temperature, topK, random)
            generated.add(next)
            if (next == ByteBpeTokenizer.EOS_ID) break
            step += 1
        }
        // The chat UI displays the prompt separately, so return only newly generated text.
        return tokenizer.decode(generated.drop(promptTokenCount))
    }

    private fun sampleToken(
        logits: FloatArray,
        temperature: Float,
        topK: Int,
        random: Random
    ): Int {
        // PAD and BOS are structural markers, not valid generated text.
        val candidates = logits.indices
            .asSequence()
            .filter { it != ByteBpeTokenizer.PAD_ID && it != ByteBpeTokenizer.BOS_ID }
            .sortedByDescending { logits[it] }
            .take(topK)
            .toList()
        require(candidates.isNotEmpty()) { "Model returned no generatable token candidates." }
        val scaled = candidates.map { logits[it].toDouble() / temperature.toDouble() }
        val maximum = scaled.maxOrNull() ?: error("No output candidates.")
        val weights = scaled.map { exp((it - maximum).toDouble()) }
        val total = weights.sum()
        var draw = random.nextDouble() * total
        for (index in candidates.indices) {
            draw -= weights[index]
            if (draw <= 0.0) return candidates[index]
        }
        return candidates.last()
    }

    override fun close() {
        try {
            session.close()
        } finally {
            sessionOptions.close()
        }
    }

    companion object {
        private const val MANIFEST_FORMAT = "god-onnx-model"
        private const val MANIFEST_VERSION = 1

        fun load(
            modelFile: File,
            manifestFile: File,
            tokenizerFile: File
        ): OnnxRuntimeModel {
            require(modelFile.isFile) { "ONNX model file was not found." }
            require(manifestFile.isFile) { "ONNX manifest file was not found." }
            require(tokenizerFile.isFile) { "Tokenizer file was not found." }

            val manifest = try {
                JsonParser.parseString(manifestFile.readText(Charsets.UTF_8)).asJsonObject
            } catch (error: Exception) {
                throw IllegalArgumentException("Invalid GOD model manifest.", error)
            }
            require(manifest.get("format")?.asString == MANIFEST_FORMAT) {
                "Unsupported GOD ONNX manifest format."
            }
            require(exactInt(manifest.get("version"), "version") == MANIFEST_VERSION) {
                "Unsupported GOD ONNX manifest version."
            }
            require(manifest.get("model_id")?.asString == "nexus-1.0" &&
                manifest.get("model_name")?.asString == "Nexus 1.0" &&
                manifest.get("model_version")?.asString == "1.0.0") {
                "This package is not a Nexus 1.0 model."
            }

            val inputName = requiredString(manifest, "input_name")
            val outputName = requiredString(manifest, "output_name")
            require(inputName == "input_ids" && outputName == "logits") {
                "Unexpected ONNX input/output names."
            }
            val vocabSize = exactInt(manifest.get("vocab_size"), "vocab_size")
            val maxSequenceLength = exactInt(manifest.get("max_seq_len"), "max_seq_len")
            require(vocabSize >= 260 && maxSequenceLength > 0) {
                "Invalid model dimensions in manifest."
            }
            val modelConfig = manifest.getAsJsonObject("model_config")
                ?: throw IllegalArgumentException("Missing model_config in manifest.")
            require(exactInt(modelConfig.get("vocab_size"), "model_config.vocab_size") == vocabSize) {
                "Model config vocabulary size does not match manifest."
            }
            require(exactInt(modelConfig.get("max_seq_len"), "model_config.max_seq_len") == maxSequenceLength) {
                "Model config context length does not match manifest."
            }

            val tokenizerHash = requiredString(manifest, "tokenizer_sha256")
            val modelHash = requiredString(manifest, "onnx_sha256")
            require(tokenizerHash.matches(Regex("[0-9a-f]{64}")) && modelHash.matches(Regex("[0-9a-f]{64}"))) {
                "Manifest contains an invalid SHA-256 value."
            }
            val tokenizer = ByteBpeTokenizer.fromJson(tokenizerFile.readText(Charsets.UTF_8))
            require(tokenizer.vocabSize == vocabSize) {
                "Tokenizer vocabulary size does not match model manifest."
            }
            require(sha256(tokenizerFile) == tokenizerHash) {
                "Tokenizer SHA-256 does not match model manifest."
            }
            require(sha256(modelFile) == modelHash) {
                "ONNX model SHA-256 does not match model manifest."
            }

            val environment = OrtEnvironment.getEnvironment()
            val sessionOptions = OrtSession.SessionOptions()
            try {
                // XNNPACK is available in the Android package; CPU remains the fallback.
                try {
                    sessionOptions.addXnnpack(mapOf("intra_op_num_threads" to "2"))
                } catch (_: Exception) {
                    // Keep the default CPU execution provider if XNNPACK cannot initialize.
                }
                val session = environment.createSession(modelFile.absolutePath, sessionOptions)
                try {
                    require(session.inputNames == setOf(inputName)) {
                        "ONNX model input names do not match the manifest."
                    }
                    require(session.outputNames == setOf(outputName)) {
                        "ONNX model output names do not match the manifest."
                    }
                } catch (error: Exception) {
                    session.close()
                    throw error
                }

                return OnnxRuntimeModel(
                    environment = environment,
                    session = session,
                    sessionOptions = sessionOptions,
                    tokenizer = tokenizer,
                    maxSequenceLength = maxSequenceLength,
                    inputName = inputName,
                    outputName = outputName
                )
            } catch (error: Exception) {
                sessionOptions.close()
                throw error
            }
        }

        private fun requiredString(json: com.google.gson.JsonObject, key: String): String {
            val value = json.get(key)
            require(value != null && value.isJsonPrimitive && value.asJsonPrimitive.isString) {
                "Manifest field '$key' must be a string."
            }
            return value.asString
        }

        private fun exactInt(value: com.google.gson.JsonElement?, label: String): Int {
            require(value != null && value.isJsonPrimitive && value.asJsonPrimitive.isNumber) {
                "Manifest field '$label' must be an integer."
            }
            return try {
                value.asBigDecimal.toBigIntegerExact().intValueExact()
            } catch (error: ArithmeticException) {
                throw IllegalArgumentException("Manifest field '$label' must be a 32-bit integer.", error)
            }
        }

        private fun sha256(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { input ->
                val buffer = ByteArray(64 * 1024)
                while (true) {
                    val count = input.read(buffer)
                    if (count < 0) break
                    digest.update(buffer, 0, count)
                }
            }
            return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
        }
    }
}
