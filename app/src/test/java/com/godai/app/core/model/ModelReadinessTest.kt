package com.godai.app.core.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelReadinessTest {
    @Test
    fun defaultStateReportsTokenizerImplementationButNotModelReadiness() {
        val readiness = ModelReadiness()

        assertTrue(readiness.tokenizerAvailable)
        assertFalse(readiness.canGenerate)
        assertEquals(
            listOf("pesos treinados", "motor de inferência"),
            readiness.missingComponents
        )
    }

    @Test
    fun generationRequiresAllThreeRealComponents() {
        assertFalse(ModelReadiness(tokenizerAvailable = true).canGenerate)
        assertFalse(ModelReadiness(tokenizerAvailable = true, weightsAvailable = true).canGenerate)
        assertTrue(
            ModelReadiness(
                tokenizerAvailable = true,
                weightsAvailable = true,
                runtimeAvailable = true
            ).canGenerate
        )
    }

    @Test
    fun missingComponentsOnlyListsUnavailableParts() {
        val readiness = ModelReadiness(
            tokenizerAvailable = true,
            weightsAvailable = false,
            runtimeAvailable = true
        )

        assertEquals(listOf("pesos treinados"), readiness.missingComponents)
    }
}
