package com.godai.app.core.model

/**
 * Readiness flags for real model components.
 *
 * The byte-level BPE implementation exists in Python and Kotlin, but production
 * vocabulary loading is not integrated into the app yet. Neural weights and the
 * inference runtime are also still pending.
 */
data class ModelReadiness(
    val tokenizerAvailable: Boolean = true,
    val weightsAvailable: Boolean = false,
    val runtimeAvailable: Boolean = false
) {
    val canGenerate: Boolean
        get() = tokenizerAvailable && weightsAvailable && runtimeAvailable

    val missingComponents: List<String>
        get() = buildList {
            if (!tokenizerAvailable) add("tokenizador")
            if (!weightsAvailable) add("pesos treinados")
            if (!runtimeAvailable) add("motor de inferência")
        }
}
