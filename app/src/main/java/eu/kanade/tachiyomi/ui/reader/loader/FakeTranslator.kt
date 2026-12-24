package eu.kanade.tachiyomi.ui.reader.loader

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Paint
import okio.BufferedSource
import tachiyomi.core.common.util.system.ImageUtil
import okio.Buffer
import android.graphics.Canvas

// imports here

fun stampFishon(source: BufferedSource): BufferedSource {
    if (ImageUtil.isAnimatedAndSupported(source)) return source
    val options = BitmapFactory.Options().apply { inMutable = true }
    val bitmap = BitmapFactory.decodeStream(source.peek().inputStream(), null, options)
        ?: return source
    val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.RED
        textSize = bitmap.width / 6f
    }
    Canvas(bitmap).drawText("FISHON", bitmap.width * 0.1f, bitmap.height * 0.5f, paint)
    val output = Buffer()
    bitmap.compress(Bitmap.CompressFormat.JPEG, 95, output.outputStream())
    bitmap.recycle()
    return output
}
