package eu.kanade.tachiyomi.ui.reader.loader

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.Log
import okio.Buffer
import okio.BufferedSource
import tachiyomi.core.common.util.system.ImageUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.LongBuffer

/** label: 0 = bubble, 1 = text in a bubble, 2 = free text */
data class Detection(val label: Int, val box: RectF, val score: Float)

object TextDetector {
    private const val SIZE = 640
    private const val THRESHOLD = 0.4f

    private val environment = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null

    // Loading is slow, so do it once and keep the session
    @Synchronized
    private fun load(context: Context): OrtSession {
        return session ?: context.assets.open("detector.onnx").use { input ->
            environment.createSession(input.readBytes())
        }.also { session = it }
    }

    fun detect(context: Context, page: Bitmap): List<Detection> {
        // The model wants a 640x640 image as all reds, then all greens, then all blues, from 0 to 1
        val small = Bitmap.createScaledBitmap(page, SIZE, SIZE, true)
        val pixels = IntArray(SIZE * SIZE)
        small.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)

        val images = ByteBuffer.allocateDirect(3 * SIZE * SIZE * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        for (shift in intArrayOf(16, 8, 0)) {
            for (pixel in pixels) {
                images.put(((pixel shr shift) and 0xFF) / 255f)
            }
        }
        images.rewind()

        val pageSize = LongBuffer.wrap(longArrayOf(page.width.toLong(), page.height.toLong()))
        val imageShape = longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())

        OnnxTensor.createTensor(environment, images, imageShape).use { imageTensor ->
            OnnxTensor.createTensor(environment, pageSize, longArrayOf(1, 2)).use { sizeTensor ->
                val inputs = mapOf("images" to imageTensor, "orig_target_sizes" to sizeTensor)
                load(context).run(inputs).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val labels = result.get("labels").get().value as Array<LongArray>

                    @Suppress("UNCHECKED_CAST")
                    val boxes = result.get("boxes").get().value as Array<Array<FloatArray>>

                    @Suppress("UNCHECKED_CAST")
                    val scores = result.get("scores").get().value as Array<FloatArray>

                    return scores[0].indices
                        .filter { scores[0][it] > THRESHOLD }
                        .map {
                            val (left, top, right, bottom) = boxes[0][it]
                            Detection(labels[0][it].toInt(), RectF(left, top, right, bottom), scores[0][it])
                        }
                }
            }
        }
    }
}

/** Test step: returns the page with a rectangle around everything the detector found. */
fun drawBoxes(context: Context, source: BufferedSource): BufferedSource {
    if (ImageUtil.isAnimatedAndSupported(source)) return source

    val options = BitmapFactory.Options().apply { inMutable = true }
    val page = BitmapFactory.decodeStream(source.peek().inputStream(), null, options) ?: return source

    val start = System.currentTimeMillis()
    val detections = TextDetector.detect(context, page)
    Log.d("Fishon", "${detections.size} boxes in ${System.currentTimeMillis() - start} ms")

    val japanese = detections.filter { it.label != 0 }
        .map { TextReader.read(context, page, it.box) }
    val begin = System.currentTimeMillis()
    val english = Translator.translate(context, japanese)
    Log.d("Fishon", "Translated in ${System.currentTimeMillis() - begin} ms")
    japanese.zip(english).forEach { (ja, en) -> Log.d("Fishon", "$ja -> $en") }

    val canvas = Canvas(page)
    val paint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }
    val colors = intArrayOf(Color.BLUE, Color.RED, Color.GREEN)
    for (detection in detections) {
        paint.color = colors[detection.label]
        canvas.drawRect(detection.box, paint)
    }

    val output = Buffer()
    page.compress(Bitmap.CompressFormat.JPEG, 95, output.outputStream())

    return output
}
