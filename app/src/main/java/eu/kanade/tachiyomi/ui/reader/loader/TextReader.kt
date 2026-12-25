package eu.kanade.tachiyomi.ui.reader.loader

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import androidx.core.graphics.scale
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.LongBuffer

/** Reads the Japanese text inside one box. The Kotlin version of small_ocr in compare_ocr.py. */
object TextReader {
    private const val SIZE = 224
    private const val MAX_LENGTH = 100

    private class Model(
        val encoder: OrtSession,
        val decoder: OrtSession,
        val vocab: List<String>,
    ) {
        val start = vocab.indexOf("[CLS]").toLong()
        val end = vocab.indexOf("[SEP]").toLong()
    }

    private val environment = OrtEnvironment.getEnvironment()
    private var model: Model? = null

    @Synchronized
    private fun load(context: Context): Model {
        return model ?: Model(
            environment.createSession(copyAsset(context, "ocr_encoder.onnx")),
            environment.createSession(copyAsset(context, "ocr_decoder.onnx")),
            context.assets.open("ocr_vocab.txt").bufferedReader().use { it.readLines() },
        ).also { model = it }
    }

    // Big models are loaded from a file, so they don't have to fit in the app's Java memory
    private fun copyAsset(context: Context, name: String): String {
        val file = File(context.filesDir, name)
        if (!file.exists()) {
            val temp = File(context.filesDir, "$name.tmp")
            context.assets.open(name).use { input ->
                temp.outputStream().use { output -> input.copyTo(output) }
            }
            check(temp.renameTo(file)) { "Could not save $name" }
        }
        return file.absolutePath
    }

    fun read(context: Context, page: Bitmap, box: RectF): String {
        val model = load(context)

        val left = box.left.toInt().coerceIn(0, page.width - 1)
        val top = box.top.toInt().coerceIn(0, page.height - 1)
        val width = (box.right.toInt() - left).coerceIn(1, page.width - left)
        val height = (box.bottom.toInt() - top).coerceIn(1, page.height - top)
        val crop = Bitmap.createBitmap(page, left, top, width, height).scale(SIZE, SIZE)

        val pixels = IntArray(SIZE * SIZE)
        crop.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)

        // Grayscale, repeated 3 times, with values from -1 to 1
        val image = ByteBuffer.allocateDirect(3 * SIZE * SIZE * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        repeat(3) {
            for (pixel in pixels) {
                val r = (pixel shr 16) and 0xFF
                val g = (pixel shr 8) and 0xFF
                val b = pixel and 0xFF
                val gray = 0.299f * r + 0.587f * g + 0.114f * b
                image.put((gray / 255f - 0.5f) / 0.5f)
            }
        }
        image.rewind()

        val shape = longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())
        OnnxTensor.createTensor(environment, image, shape).use { imageTensor ->
            // The encoder looks at the picture once
            model.encoder.run(mapOf("pixel_values" to imageTensor)).use { encoded ->
                val features = encoded.get(0) as OnnxTensor
                return decode(model, features)
            }
        }
    }

    // The decoder writes one character at a time, seeing what it has written so far
    private fun decode(model: Model, features: OnnxTensor): String {
        val tokens = mutableListOf(model.start)
        while (tokens.size < MAX_LENGTH) {
            val shape = longArrayOf(1, tokens.size.toLong())
            val best = OnnxTensor.createTensor(environment, LongBuffer.wrap(tokens.toLongArray()), shape).use { ids ->
                val inputs = mapOf("input_ids" to ids, "encoder_hidden_states" to features)
                model.decoder.run(inputs, setOf("logits")).use { result ->
                    // One row of scores per token so far; only the last row matters
                    val logits = (result.get(0) as OnnxTensor).floatBuffer
                    val vocabSize = logits.capacity() / tokens.size
                    val lastRow = (tokens.size - 1) * vocabSize
                    (0 until vocabSize).maxBy { logits.get(lastRow + it) }
                }
            }
            if (best.toLong() == model.end) break
            tokens.add(best.toLong())
            if (isLooping(tokens)) return ""  // give up and leave this box alone
        }

        return tokens.drop(1)
            .map { model.vocab[it.toInt()] }
            .filterNot { it.startsWith("[") }
            .joinToString("") { it.removePrefix("##") }
    }

    // True if the last 30 characters are one short pattern repeating
    private fun isLooping(tokens: List<Long>): Boolean {
        if (tokens.size < 30) return false
        val tail = tokens.takeLast(30)
        return (1..10).any { period ->
            (period until tail.size).all { tail[it] == tail[it - period] }
        }
    }
}
