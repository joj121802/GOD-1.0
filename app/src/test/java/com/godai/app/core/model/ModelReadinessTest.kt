package com.godai.app.core.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelReadinessTest {
    @Test
    fun defaultStateDistinguishesImplementedCodeFromMissingModelAssets() {
        val readiness = ModelReadiness()

        assertTrue(readiness.tokenizerImplementationAvailable)
        assertTrue(readiness.architectureAvailable)
        assertTrue(readiness.runtimeImplementationAvailable)
        assertFalse(readiness.productionTokenizerAvailable)
        assertFalse(readiness.weightsAvailable)
        assertFalse(readiness.onnxModelAvailable)
        assertFalse(readiness.canGenerate)
        assertEquals(
            listOf(
                "vocabulário de produção",
                "pesos treinados",
                "modelo ONNX exportado e instalado"
            ),
            readiness.missingComponents
        )
    }

    @Test
    fun generationRequiresAllModelAssetsAndRuntime() {
        assertFalse(ModelReadiness().canGenerate)
        assertTrue(
            ModelReadiness(
                productionTokenizerAvailable = true,
                architectureAvailable = true,
                weightsAvailable = true,
                runtimeImplementationAvailable = true,
                onnxModelAvailable = true
            ).canGenerate
        )
        assertFalse(
            ModelReadiness(
                productionTokenizerAvailable = true,
                weightsAvailable = true,
                onnxModelAvailable = true,
                runtimeImplementationAvailable = false
            ).canGenerate
        )
    }

    @Test
    fun missingComponentsOnlyListsUnavailableParts() {
        val readiness = ModelReadiness(
            tokenizerImplementationAvailable = true,
            productionTokenizerAvailable = true,
            architectureAvailable = true,
            weightsAvailable = true,
            runtimeImplementationAvailable = true,
            onnxModelAvailable = false
        )

        assertEquals(listOf("modelo ONNX exportado e instalado"), readiness.missingComponents)
    }
}
