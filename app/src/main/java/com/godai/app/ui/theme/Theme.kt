package com.godai.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable

private val GodColorScheme = darkColorScheme(
    primary = GodPrimary,
    onPrimary = GodBackground,
    secondary = GodSecondary,
    background = GodBackground,
    onBackground = GodPrimary,
    surface = GodSurface,
    onSurface = androidx.compose.ui.graphics.Color(0xFFF2F1F8),
    surfaceVariant = androidx.compose.ui.graphics.Color(0xFF202432),
    onSurfaceVariant = androidx.compose.ui.graphics.Color(0xFFB7B9C8),
    outlineVariant = GodOutline
)

@Composable
fun GODTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = GodColorScheme,
        content = content
    )
}
