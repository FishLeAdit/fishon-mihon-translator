package eu.kanade.tachiyomi.ui.reader.loader

import android.content.Context
import android.os.ParcelFileDescriptor
import android.util.Log
import androidx.core.net.toUri
import com.hippo.unifile.UniFile
import mihon.app.di.appGraph

object Translator {
    private val SYSTEM = """
        Translate these Japanese manga lines into natural, idiomatic English.
        They are in reading order and form one scene. A sentence may continue onto the next line.
        Infer unstated subjects from context, and do not add facts.
        Words used to address someone are names: romanize them and keep -san, -kun, -chan.
        Match the tone, including rudeness. Never censor or soften.
        Output one line per input line, keeping its number like "1.". Translations only.
    """.trimIndent()

    private var modelFile: ParcelFileDescriptor? = null

    // Finds the first .gguf file in <Mihon folder>/models and loads it, once
    private fun load(context: Context): Boolean {
        if (modelFile != null) return true

        val folder = context.appGraph.storagePreferences.baseStorageDirectory.get()
        val file = UniFile.fromUri(context, folder.toUri())
            ?.findFile("models")
            ?.listFiles()
            ?.firstOrNull { it.name?.endsWith(".gguf") == true }
        if (file == null) {
            Log.w("Fishon", "No .gguf file found in the models folder")
            return false
        }

        val start = System.currentTimeMillis()
        val opened = context.contentResolver.openFileDescriptor(file.uri, "r") ?: return false
        if (!LlamaBridge.load(opened.fd)) {
            opened.close()
            Log.w("Fishon", "Could not load ${file.name}")
            return false
        }
        modelFile = opened // keep it open while the model is in use
        Log.d("Fishon", "Loaded ${file.name} in ${System.currentTimeMillis() - start} ms")
        return true
    }

    private fun ask(text: String): String {
        return LlamaBridge.chat(SYSTEM.toByteArray(), text.toByteArray()).decodeToString().trim()
    }

    /** Returns one translation per line. Lines without letters (dots, !?) stay as they are. */
    @Synchronized
    fun translate(context: Context, lines: List<String>): List<String> {
        val real = lines.indices.filter { i -> lines[i].any { it.isLetterOrDigit() } }
        if (real.isEmpty() || !load(context)) return lines

        val numbered = real.mapIndexed { number, i -> "${number + 1}. ${lines[i]}" }.joinToString("\n")
        val row = Regex("""\s*(\d+)[.):]\s*(.+)""")
        val found = ask(numbered).lines()
            .mapNotNull { row.matchEntire(it) }
            .associate { it.groupValues[1].toInt() to it.groupValues[2].trim() }

        val english = if (found.keys == (1..real.size).toSet()) {
            real.indices.map { found.getValue(it + 1) }
        } else {
            Log.d("Fishon", "Reply didn't match, translating line by line")
            real.map { ask(lines[it]) }
        }

        val result = lines.toMutableList()
        real.zip(english).forEach { (i, text) -> result[i] = text }
        return result
    }
}
