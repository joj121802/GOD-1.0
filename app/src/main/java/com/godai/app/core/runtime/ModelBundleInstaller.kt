package com.godai.app.core.runtime

import android.content.Context
import android.net.Uri
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream

/**
 * Installs a model bundle into app-private storage.
 * Bundled and user-selected models are fully validated before replacing an existing bundle.
 */
class ModelBundleInstaller(private val context: Context) {
    data class BundleFiles(
        val model: File,
        val manifest: File,
        val tokenizer: File
    )

    private val installedDirectory = File(context.filesDir, "god-model")

    fun install(
        modelUri: Uri,
        manifestUri: Uri,
        tokenizerUri: Uri
    ): BundleFiles = stageAndActivate { staged ->
        copyUri(modelUri, staged.model, maxBytes = 512L * 1024 * 1024)
        copyUri(manifestUri, staged.manifest, maxBytes = 2L * 1024 * 1024)
        copyUri(tokenizerUri, staged.tokenizer, maxBytes = 64L * 1024 * 1024)
    }

    /** Installs the Nexus files packaged inside the APK. */
    fun installBundledAssets(): BundleFiles = stageAndActivate { staged ->
        copyAsset("nexus-1.0.onnx", staged.model, maxBytes = 512L * 1024 * 1024)
        copyAsset("nexus-1.0.onnx.json", staged.manifest, maxBytes = 2L * 1024 * 1024)
        copyAsset("tokenizer.json", staged.tokenizer, maxBytes = 64L * 1024 * 1024)
    }

    private fun stageAndActivate(copyFiles: (BundleFiles) -> Unit): BundleFiles {
        val staging = File(context.filesDir, "god-model-staging")
        val backup = File(context.filesDir, "god-model-backup")
        staging.deleteRecursively()
        check(staging.mkdirs()) { "Could not create temporary model directory." }

        try {
            val staged = BundleFiles(
                model = File(staging, "model.onnx"),
                manifest = File(staging, "model.onnx.json"),
                tokenizer = File(staging, "tokenizer.json")
            )
            copyFiles(staged)
            OnnxRuntimeModel.load(staged.model, staged.manifest, staged.tokenizer).use { }

            backup.deleteRecursively()
            if (installedDirectory.exists()) {
                check(installedDirectory.renameTo(backup)) {
                    "Could not preserve the previously installed model."
                }
            }
            if (!staging.renameTo(installedDirectory)) {
                if (backup.exists()) backup.renameTo(installedDirectory)
                error("Could not activate the validated model bundle.")
            }
            backup.deleteRecursively()
            return installedFiles()
        } catch (error: Exception) {
            staging.deleteRecursively()
            if (!installedDirectory.exists() && backup.exists()) {
                backup.renameTo(installedDirectory)
            }
            throw error
        }
    }

    fun openInstalledModel(): OnnxRuntimeModel {
        val files = installedFiles()
        return OnnxRuntimeModel.load(files.model, files.manifest, files.tokenizer)
    }

    fun hasInstalledModel(): Boolean {
        val files = installedFiles()
        return files.model.isFile && files.manifest.isFile && files.tokenizer.isFile
    }

    private fun installedFiles(): BundleFiles = BundleFiles(
        model = File(installedDirectory, "model.onnx"),
        manifest = File(installedDirectory, "model.onnx.json"),
        tokenizer = File(installedDirectory, "tokenizer.json")
    )

    private fun copyUri(uri: Uri, destination: File, maxBytes: Long) {
        val input = context.contentResolver.openInputStream(uri)
            ?: error("Could not read selected model file.")
        input.use { copyStream(it, destination, maxBytes) }
    }

    private fun copyAsset(name: String, destination: File, maxBytes: Long) {
        context.assets.open(name).use { copyStream(it, destination, maxBytes) }
    }

    private fun copyStream(input: InputStream, destination: File, maxBytes: Long) {
        FileOutputStream(destination).use { target ->
            val buffer = ByteArray(64 * 1024)
            var total = 0L
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                total += count
                require(total <= maxBytes) { "Selected file exceeds the allowed size limit." }
                target.write(buffer, 0, count)
            }
            target.fd.sync()
        }
    }

    fun validateInstalledModel(): Boolean {
        if (!hasInstalledModel()) return false
        return try {
            openInstalledModel().use { }
            true
        } catch (_: Exception) {
            false
        }
    }
}
