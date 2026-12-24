package com.godai.app

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.godai.app.core.model.ModelReadiness
import com.godai.app.core.runtime.ModelBundleInstaller
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun GODApp() {
    val context = LocalContext.current
    val installer = remember(context) { ModelBundleInstaller(context) }
    val scope = rememberCoroutineScope()

    var page by remember { mutableIntStateOf(0) }
    var readiness by remember { mutableStateOf(ModelReadiness()) }
    var modelUri by remember { mutableStateOf<Uri?>(null) }
    var manifestUri by remember { mutableStateOf<Uri?>(null) }
    var tokenizerUri by remember { mutableStateOf<Uri?>(null) }
    var installStatus by remember { mutableStateOf("Verificando o pacote Nexus integrado ao aplicativo…") }
    var isInstalling by remember { mutableStateOf(false) }
    var isGenerating by remember { mutableStateOf(false) }
    var prompt by remember { mutableStateOf("") }
    var messages by remember { mutableStateOf(emptyList<Pair<String, String>>()) }

    val modelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        modelUri = it
    }
    val manifestPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        manifestUri = it
    }
    val tokenizerPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        tokenizerUri = it
    }

    LaunchedEffect(installer) {
        try {
            val validBundle = withContext(Dispatchers.IO) {
                if (installer.validateInstalledModel()) {
                    true
                } else {
                    installer.installBundledAssets()
                    installer.validateInstalledModel()
                }
            }
            if (validBundle) {
                readiness = readiness.copy(
                    productionTokenizerAvailable = true,
                    weightsAvailable = true,
                    onnxModelAvailable = true
                )
                installStatus = "Nexus 1.0 integrado, validado e pronto para uso offline."
            } else {
                installStatus = "O pacote Nexus não passou pela validação."
            }
        } catch (error: Exception) {
            installStatus = "Pacote integrado indisponível: ${error.message ?: "erro desconhecido"}"
        }
    }

    fun installBundle() {
        val model = modelUri ?: return
        val manifest = manifestUri ?: return
        val tokenizer = tokenizerUri ?: return
        scope.launch {
            isInstalling = true
            installStatus = "Copiando e validando os arquivos localmente…"
            try {
                withContext(Dispatchers.IO) {
                    installer.install(model, manifest, tokenizer)
                }
                readiness = readiness.copy(
                    productionTokenizerAvailable = true,
                    weightsAvailable = true,
                    onnxModelAvailable = true
                )
                installStatus = "Modelo instalado e validado. A geração local está habilitada."
            } catch (error: Exception) {
                installStatus = "Falha na instalação: ${error.message ?: "erro desconhecido"}"
            } finally {
                isInstalling = false
            }
        }
    }

    fun sendMessage() {
        val userText = prompt.trim()
        if (userText.isEmpty() || !readiness.canGenerate || isGenerating) return
        val history = (messages + ("Você" to userText)).takeLast(40)
        val modelPrompt = "Instruções: Você é GOD, uma inteligência artificial local. Responda em português de forma clara e honesta.\n" +
            history.joinToString("\n") { (role, text) -> "$role: $text" } + "\nGOD:"
        messages = history
        prompt = ""
        scope.launch {
            isGenerating = true
            try {
                val response = withContext(Dispatchers.IO) {
                    installer.openInstalledModel().use { model ->
                        model.generate(modelPrompt, maxNewTokens = 96, temperature = 0.8f, topK = 40)
                    }
                }
                val answer = response.removePrefix(modelPrompt).trim().ifEmpty {
                    "O modelo encerrou a geração sem produzir texto."
                }
                messages = messages + ("GOD" to answer)
            } catch (error: Exception) {
                messages = messages + ("Sistema" to "Erro de inferência: ${error.message ?: "falha desconhecida"}")
            } finally {
                isGenerating = false
            }
        }
    }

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
            Text("NEXUS 1.0 • MODELO NEURAL PRÓPRIO", color = MaterialTheme.colorScheme.primary)
            Text("INTELIGÊNCIA LOCAL EM CONSTRUÇÃO", color = MaterialTheme.colorScheme.primary)
            when (page) {
                0 -> {
                    Card(Modifier.fillMaxWidth()) {
                        Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                            Text(
                                if (readiness.canGenerate) "MODELO LOCAL PRONTO" else "MODELO AINDA NÃO INSTALADO",
                                style = MaterialTheme.typography.labelLarge
                            )
                            Text(
                                if (readiness.canGenerate) "Nexus 1.0 está pronto para inferência offline" else "Nexus 1.0: preparando o modelo neural próprio",
                                style = MaterialTheme.typography.titleLarge
                            )
                            Text(
                                if (readiness.canGenerate) "As respostas são geradas localmente pelo modelo instalado. Nenhuma API externa é chamada."
                                else "O aplicativo verifica e instala automaticamente o modelo Nexus incluído no APK. A conversa será habilitada após a validação local."
                            )
                        }
                    }
                    messages.forEach { (role, text) ->
                        Card(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Text(role, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                                Text(text)
                            }
                        }
                    }
                    OutlinedTextField(
                        value = prompt,
                        onValueChange = { prompt = it },
                        enabled = readiness.canGenerate && !isGenerating,
                        modifier = Modifier.fillMaxWidth(),
                        placeholder = { Text("Escreva uma mensagem para GOD…") }
                    )
                    Button(
                        onClick = { sendMessage() },
                        enabled = readiness.canGenerate && prompt.isNotBlank() && !isGenerating,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(if (isGenerating) "Gerando…" else "Enviar")
                    }
                    Row {
                        Icon(Icons.Outlined.CloudOff, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text("Inferência local. Sem conexão com serviços de IA externos.")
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
                        "Modelo ONNX instalado" to readiness.onnxModelAvailable
                    )
                    components.forEach { (name, available) ->
                        Card(Modifier.fillMaxWidth()) {
                            Row(Modifier.padding(16.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                                Text(name)
                                Text(
                                    if (available) "PRONTO" else "PENDENTE",
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        }
                    }
                    Text("Geração habilitada: ${if (readiness.canGenerate) "sim" else "não"}")
                    HorizontalDivider()
                    Text("Instalar pacote local", style = MaterialTheme.typography.titleMedium)
                    Text("O Nexus incluído no APK é instalado automaticamente. Se desejar substituir o pacote, selecione outro modelo ONNX, manifesto e tokenizador. Os arquivos são validados antes da substituição.")
                    Button(onClick = { modelPicker.launch(arrayOf("application/octet-stream", "application/onnx", "*/*")) }, modifier = Modifier.fillMaxWidth()) {
                        Text(if (modelUri == null) "1. Selecionar modelo .onnx" else "1. Modelo selecionado")
                    }
                    Button(onClick = { manifestPicker.launch(arrayOf("application/json", "*/*")) }, modifier = Modifier.fillMaxWidth()) {
                        Text(if (manifestUri == null) "2. Selecionar manifesto .json" else "2. Manifesto selecionado")
                    }
                    Button(onClick = { tokenizerPicker.launch(arrayOf("application/json", "*/*")) }, modifier = Modifier.fillMaxWidth()) {
                        Text(if (tokenizerUri == null) "3. Selecionar tokenizer .json" else "3. Tokenizer selecionado")
                    }
                    Button(
                        onClick = { installBundle() },
                        enabled = modelUri != null && manifestUri != null && tokenizerUri != null && !isInstalling,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(if (isInstalling) "Validando pacote…" else "Instalar e validar pacote")
                    }
                    Text(installStatus, style = MaterialTheme.typography.bodyMedium)
                }
                else -> {
                    Text("Ajustes", style = MaterialTheme.typography.titleLarge)
                    Text("A geração utiliza o vocabulário, os pesos e o runtime instalados localmente.")
                    HorizontalDivider()
                    Text("Privacidade", style = MaterialTheme.typography.titleMedium)
                    Text("O aplicativo não declara permissão de internet. O modelo é executado no próprio aparelho.")
                    Spacer(Modifier.height(8.dp))
                    Text("GOD 1.0 • versão 1.0.0 • Fase 3")
                }
            }
        }
    }
}
