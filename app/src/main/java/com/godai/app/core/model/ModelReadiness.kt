package com.godai.app.core.model

/**
 * Readiness flags for real model components. All values start false because
 * Phase 1 does not ship a tokenizer, trained weights, or inference runtime.
 */
data class ModelReadiness(
    val tokenizerAvailable: Boolean = false,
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
