package com.godai.app.core.model

/** Readiness flags for actual model assets and runtime components. */
data class ModelReadiness(
    val tokenizerImplementationAvailable: Boolean = true,
    val productionTokenizerAvailable: Boolean = false,
    val architectureAvailable: Boolean = true,
    val weightsAvailable: Boolean = false,
    val runtimeAvailable: Boolean = false
) {
    val canGenerate: Boolean
        get() = productionTokenizerAvailable && architectureAvailable &&
            weightsAvailable && runtimeAvailable

    val missingComponents: List<String>
        get() = buildList {
            if (!tokenizerImplementationAvailable) add("implementação do tokenizador")
            if (!productionTokenizerAvailable) add("vocabulário de produção")
            if (!architectureAvailable) add("arquitetura do modelo")
            if (!weightsAvailable) add("pesos treinados")
            if (!runtimeAvailable) add("motor de inferência")
        }
}
