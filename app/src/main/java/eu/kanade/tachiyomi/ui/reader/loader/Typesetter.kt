package eu.kanade.tachiyomi.ui.reader.loader

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import kotlin.math.max
import kotlin.math.min

/** Erases the Japanese and writes the English. The Kotlin version of the drawing loop in Python. */
fun typeset(
    page: Bitmap,
    boxes: List<RectF>,
    japanese: List<String>,
    english: List<String>,
    bubbles: List<RectF>,
) {
    val canvas = Canvas(page)
    val white = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
    // Sizes were chosen on 850 px wide pages, so grow them for bigger ones
    val scale = page.width / 850f

    // Leave dots, !? and untranslated lines as they are
    val changed = boxes.indices.filter { i ->
        japanese[i].any { it.isLetterOrDigit() } && english[i] != japanese[i]
    }

    // Erase every box first, so a later white fill can't cover earlier English
    val pad = 3 * scale
    for (i in changed) {
        val box = boxes[i]
        val erase = RectF(box.left - pad, box.top - pad, box.right + pad, box.bottom + pad)
        canvas.drawRoundRect(erase, 20 * scale, 20 * scale, white)
    }

    for (i in changed) {
        val (area, needsBackground) = layoutArea(boxes[i], boxes, bubbles, page.width, 130 * scale)
        val layout = fit(english[i], area, scale)

        val top = area.centerY() - layout.height / 2f
        val left = area.centerX() - layout.width / 2f

        if (needsBackground) {
            // A widened box can reach over the art, so put white behind the words
            val textWidth = (0 until layout.lineCount).maxOf { layout.getLineWidth(it) }
            val margin = 4 * scale
            val behind = RectF(
                area.centerX() - textWidth / 2 - margin,
                top - margin,
                area.centerX() + textWidth / 2 + margin,
                top + layout.height + margin,
            )
            canvas.drawRoundRect(behind, 8 * scale, 8 * scale, white)
        }

        canvas.save()
        canvas.translate(left, top)
        layout.draw(canvas)
        canvas.restore()
    }
}

/** The biggest text that fits the area without breaking a word in half. */
private fun fit(text: String, area: RectF, scale: Float): StaticLayout {
    val paint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.BLACK }
    val width = max(1, area.width().toInt())
    val words = text.split(" ")
    var size = 32

    while (true) {
        paint.textSize = size * scale
        val layout = StaticLayout.Builder.obtain(text, 0, text.length, paint, width)
            .setAlignment(Layout.Alignment.ALIGN_CENTER)
            .setIncludePad(false)
            .build()
        val fits = layout.height <= area.height() && words.all { paint.measureText(it) <= width }
        if (fits || size <= 10) return layout
        size -= 2
    }
}

/** True if the middle of the text box lies inside the bubble. */
private fun inside(box: RectF, bubble: RectF) = bubble.contains(box.centerX(), box.centerY())

/** Chooses where the English goes. The Boolean says whether it needs a white background. */
private fun layoutArea(
    box: RectF,
    boxes: List<RectF>,
    bubbles: List<RectF>,
    pageWidth: Int,
    minWidth: Float,
): Pair<RectF, Boolean> {
    for (bubble in bubbles) {
        if (inside(box, bubble) && boxes.count { inside(it, bubble) } == 1) {
            // The only text in this bubble, so use the bubble minus a margin
            val marginX = bubble.width() * 0.12f
            val marginY = bubble.height() * 0.12f
            val area = RectF(
                min(box.left, bubble.left + marginX),
                min(box.top, bubble.top + marginY),
                max(box.right, bubble.right - marginX),
                max(box.bottom, bubble.bottom - marginY),
            )
            return area to false
        }
    }

    val extra = (minWidth - box.width()) / 2
    if (extra > 0) {
        val wide = RectF(
            max(0f, box.left - extra),
            box.top,
            min(pageWidth.toFloat(), box.right + extra),
            box.bottom,
        )
        if (boxes.none { it !== box && RectF.intersects(wide, it) }) return wide to true
    }
    return box to false
}
