package eu.kanade.tachiyomi.ui.reader.loader

import android.graphics.RectF
import kotlin.math.max
import kotlin.math.min

/** Merge text boxes that mostly cover each other. */
fun mergeOverlaps(boxes: List<RectF>, limit: Float = 0.5f): List<RectF> {
    val merged = boxes.map { RectF(it) }.toMutableList() // copies, so the originals don't change
    var i = 0
    while (i < merged.size) {
        var j = i + 1
        while (j < merged.size) {
            val a = merged[i]
            val b = merged[j]
            val width = max(0f, min(a.right, b.right) - max(a.left, b.left))
            val height = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
            val smaller = min(
                (a.right - a.left) * (a.bottom - a.top),
                (b.right - b.left) * (b.bottom - b.top),
            )
            if (smaller > 0f && width * height / smaller > limit) {
                merged[i] = RectF(
                    min(a.left, b.left),
                    min(a.top, b.top),
                    max(a.right, b.right),
                    max(a.bottom, b.bottom),
                )
                merged.removeAt(j)
                j = i + 1 // the box grew, so check the others again
            } else {
                j++
            }
        }
        i++
    }
    return merged
}

/** Split boxes into groups separated by a gap. start and end pick the axis. */
private fun split(
    boxes: List<RectF>,
    slack: Float,
    start: (RectF) -> Float,
    end: (RectF) -> Float,
): List<List<RectF>> {
    val groups = mutableListOf<MutableList<RectF>>()
    var groupEnd = 0f
    for (box in boxes.sortedBy(start)) {
        val low = start(box) + slack
        val high = end(box) - slack
        if (groups.isEmpty() || low > groupEnd) {
            groups.add(mutableListOf(box))
            groupEnd = high
        } else {
            groups.last().add(box)
            groupEnd = max(groupEnd, high)
        }
    }
    return groups
}

/** Manga order: rows top to bottom, then columns right to left, recursively. */
fun readingOrder(boxes: List<RectF>, slack: Float): List<RectF> {
    if (boxes.size <= 1) return boxes

    val rows = split(boxes, slack, { it.top }, { it.bottom })
    if (rows.size > 1) return rows.flatMap { readingOrder(it, slack) }

    val columns = split(boxes, slack, { it.left }, { it.right })
    if (columns.size > 1) return columns.asReversed().flatMap { readingOrder(it, slack) }

    // Boxes are tangled: take the rightmost first, then the higher one
    return boxes.sortedWith(compareByDescending<RectF> { it.left + it.right }.thenBy { it.top })
}
