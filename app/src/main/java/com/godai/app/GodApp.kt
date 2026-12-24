package com.godai.app

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ChatBubbleOutline
import androidx.compose.material.icons.outlined.CloudOff
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.godai.app.core.model.ModelReadiness

@Composable
fun GODApp() {
    var page by remember { mutableIntStateOf(0) }
    val readiness = remember { ModelReadiness() }
    val labels = listOf("Conversa", "Modelo", "Ajustes")
    val icons = listOf(Icons.Outlined.ChatBubbleOutline, Icons.Outlined.Memory, Icons.Outlined.Settings)

    Scaffold(bottomBar = {
        NavigationBar {
            labels.forEachIndexed { index, label ->
                NavigationBarItem(
                    selected = page == index,
                    onClick = { page = index },
                    icon = { Icon(icons[index], contentDescription = label) },
                    label = { Text(label) }
                )
            }
        }
    }) { insets ->
        Column(
            modifier = Modifier.fillMaxSize().padding(insets).verticalScroll(rememberScrollState()).padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Text("GOD 1.0", style = MaterialTheme.typography.headlineLarge)
            Text("INTELIGÊNCIA LOCAL EM CONSTRUÇÃO", color = MaterialTheme.colorScheme.primary)
            when (page) {
                0 -> {
                    Card(Modifier.fillMaxWidth()) {
                        Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                            Text("PESOS AINDA NÃO TREINADOS", style = MaterialTheme.typography.labelLarge)
                            Text("Arquitetura Transformer implementada", style = MaterialTheme.typography.titleLarge)
                            Text("O tokenizador BPE, a arquitetura Transformer e a integração do runtime ONNX no Android já existem. Ainda faltam um vocabulário de produção, pesos realmente treinados e o arquivo ONNX correspondente.")
                            OutlinedTextField(
                                value = "",
                                onValueChange = {},
                                enabled = false,
                                modifier = Modifier.fillMaxWidth(),
                                placeholder = { Text("Geração indisponível até instalar o vocabulário e o modelo ONNX treinado…") }
                            )
                            Button(onClick = { page = 1 }, modifier = Modifier.fillMaxWidth()) {
                                Icon(Icons.Outlined.Memory, contentDescription = null)
                                Spacer(Modifier.width(8.dp))
                                Text("Ver estado do modelo")
                            }
                        }
                    }
                    Row {
                        Icon(Icons.Outlined.CloudOff, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text("Offline por padrão. Nenhuma API externa é utilizada.")
                    }
                }
                1 -> {
                    Text("Estado do modelo", style = MaterialTheme.typography.titleLarge)
                    val components = listOf(
                        "Código do tokenizador BPE" to readiness.tokenizerImplementationAvailable,
                        "Vocabulário de produção" to readiness.productionTokenizerAvailable,
                        "Arquitetura Transformer" to readiness.architectureAvailable,
                        "Pesos treinados" to readiness.weightsAvailable,
                        "Runtime ONNX Android" to readiness.runtimeImplementationAvailable,
                        "Modelo ONNX treinado instalado" to readiness.onnxModelAvailable
                    )
                    components.forEach { (name, available) ->
                        Card(Modifier.fillMaxWidth()) {
                            Row(Modifier.padding(16.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                                Text(name)
                                Text(
                                    if (available) "IMPLEMENTADO" else "PENDENTE",
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        }
                    }
                    Text("Geração habilitada: ${if (readiness.canGenerate) "sim" else "não"}")
                    Text("O Transformer foi testado tecnicamente, mas seus pesos ainda começam aleatórios.")
                }
                else -> {
                    Text("Ajustes", style = MaterialTheme.typography.titleLarge)
                    Text("Temperatura e limite de tokens serão habilitados quando um modelo ONNX treinado e validado for instalado.")
                    HorizontalDivider()
                    Text("Privacidade", style = MaterialTheme.typography.titleMedium)
                    Text("Esta versão não declara permissão de internet. O uso de rede será opcional em uma fase futura.")
                    Spacer(Modifier.height(8.dp))
                    Text("GOD 1.0 • versão 1.0.0 • Fase 3")
                }
            }
        }
    }
}
