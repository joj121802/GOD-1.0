package com.godai.app.core.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelReadinessTest {
    @Test
    fun defaultStateDistinguishesTokenizerCodeFromProductionAssets() {
        val readiness = ModelReadiness()

        assertTrue(readiness.tokenizerImplementationAvailable)
        assertTrue(readiness.architectureAvailable)
        assertFalse(readiness.productionTokenizerAvailable)
        assertFalse(readiness.canGenerate)
        assertEquals(
            listOf("vocabulário de produção", "pesos treinados", "motor de inferência"),
            readiness.missingComponents
        )
    }

    @Test
    fun generationRequiresProductionTokenizerWeightsAndRuntime() {
        assertFalse(ModelReadiness().canGenerate)
        assertFalse(
            ModelReadiness(
                productionTokenizerAvailable = true,
                weightsAvailable = true
            ).canGenerate
        )
        assertTrue(
            ModelReadiness(
                productionTokenizerAvailable = true,
                architectureAvailable = true,
                weightsAvailable = true,
                runtimeAvailable = true
            ).canGenerate
        )
    }

    @Test
    fun missingComponentsOnlyListsUnavailableParts() {
        val readiness = ModelReadiness(
            tokenizerImplementationAvailable = true,
            productionTokenizerAvailable = true,
            architectureAvailable = true,
            weightsAvailable = false,
            runtimeAvailable = true
        )

        assertEquals(listOf("pesos treinados"), readiness.missingComponents)
    }
}
