package com.godai.app

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import org.junit.Rule
import org.junit.Test

class GODAppInstrumentedTest {
    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    @Test
    fun initialScreenClearlyShowsModelIsNotIntegrated() {
        composeRule.onNodeWithText("GOD 1.0").assertIsDisplayed()
        composeRule.onNodeWithText("MOTOR NÃO INTEGRADO").assertIsDisplayed()
    }

    @Test
    fun modelTabShowsRealComponentChecklist() {
        composeRule.onNodeWithText("Modelo").performClick()
        composeRule.onNodeWithText("Estado do modelo").assertIsDisplayed()
        composeRule.onNodeWithText("Tokenizador próprio").assertIsDisplayed()
    }
}
