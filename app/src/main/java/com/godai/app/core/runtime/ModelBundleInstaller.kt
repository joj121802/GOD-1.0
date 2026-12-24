package com.godai.app.core.runtime

import android.content.Context
import android.net.Uri
import java.io.File
import java.io.FileOutputStream

/**
 * Installs a user-selected model bundle into app-private storage.
 * The temporary bundle is fully validated before replacing an existing one.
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
    ): BundleFiles {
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
            copyUri(modelUri, staged.model)
            copyUri(manifestUri, staged.manifest)
            copyUri(tokenizerUri, staged.tokenizer)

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

    private fun copyUri(uri: Uri, destination: File) {
        val input = context.contentResolver.openInputStream(uri)
            ?: error("Could not read selected model file.")
        input.use { source ->
            FileOutputStream(destination).use { target ->
                source.copyTo(target)
                target.fd.sync()
            }
        }
    }
}
