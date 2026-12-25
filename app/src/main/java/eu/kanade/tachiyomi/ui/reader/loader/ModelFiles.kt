package eu.kanade.tachiyomi.ui.reader.loader

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import androidx.core.net.toUri
import com.hippo.unifile.UniFile
import mihon.app.di.appGraph
import java.io.FileInputStream
import java.nio.channels.FileChannel

/** The model files, which the user puts in <Mihon folder>/models. */
object ModelFiles {
    const val DETECTOR = "detector.onnx"
    const val OCR_ENCODER = "ocr_encoder.onnx"
    const val OCR_DECODER = "ocr_decoder.onnx"
    const val OCR_VOCAB = "ocr_vocab.txt"

    /** What still has to be put in the folder. Empty when translation can run. */
    fun missing(context: Context): List<String> {
        val names = list(context).mapNotNull { it.name }
        return buildList {
            addAll(listOf(DETECTOR, OCR_ENCODER, OCR_DECODER, OCR_VOCAB).filter { it !in names })
            if (names.none { it.endsWith(".gguf") }) add("a .gguf model")
        }
    }

    /** The first .gguf file, whatever its name. */
    fun translationModel(context: Context): UniFile? {
        return list(context).firstOrNull { it.name?.endsWith(".gguf") == true }
    }

    // The file is mapped, not read in, so a big model doesn't have to fit in the app's Java memory
    fun createSession(context: Context, environment: OrtEnvironment, name: String): OrtSession {
        val descriptor = checkNotNull(context.contentResolver.openFileDescriptor(find(context, name).uri, "r"))
        return descriptor.use {
            FileInputStream(it.fileDescriptor).channel.use { channel ->
                environment.createSession(channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size()))
            }
        }
    }

    fun readLines(context: Context, name: String): List<String> {
        return find(context, name).openInputStream().bufferedReader().use { it.readLines() }
    }

    private fun find(context: Context, name: String): UniFile {
        return checkNotNull(list(context).firstOrNull { it.name == name }) { "Missing from the models folder: $name" }
    }

    private fun list(context: Context): List<UniFile> {
        val folder = context.appGraph.storagePreferences.baseStorageDirectory.get()
        return UniFile.fromUri(context, folder.toUri())?.findFile("models")?.listFiles().orEmpty().toList()
    }
}
