package eu.kanade.tachiyomi.ui.reader.loader

import android.content.Context
import android.util.Log
import eu.kanade.tachiyomi.source.model.Page
import eu.kanade.tachiyomi.ui.reader.model.ReaderPage
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.supervisorScope
import logcat.LogPriority
import okio.Buffer
import tachiyomi.core.common.util.system.ImageUtil
import tachiyomi.core.common.util.system.logcat

private const val PAGES_AHEAD = 3

/**
 * Translates the pages after [current] into the cache, before the viewer has built them.
 * Cancelling this drops the ones still waiting.
 *
 * @param changesWidePages whether the reader splits or rotates wide pages before translating them.
 */
suspend fun translateAhead(context: Context, current: ReaderPage, changesWidePages: Boolean) = supervisorScope {
    val pages = current.chapter.pages ?: return@supervisorScope
    pages.drop(current.index + 1).take(PAGES_AHEAD).forEach { page ->
        launch {
            // Local pages are Ready from the start. Online ones become Ready once downloaded,
            // which HttpPageLoader already does ahead of the reader
            val state = page.statusFlow.first { it == Page.State.Ready || it is Page.State.Error }
            val stream = page.stream
            if (state != Page.State.Ready || stream == null) return@launch

            try {
                val source = stream().use { Buffer().readFrom(it) }
                // The cache would never match the split or rotated page, so the work would be wasted
                if (changesWidePages && ImageUtil.isWideImage(source)) return@launch
                Log.d("Fishon", "Page ${page.number}: queued ahead")
                drawBoxes(context, page, source)
            } catch (e: Throwable) {
                if (e is CancellationException) throw e
                logcat(LogPriority.ERROR, e) { "Could not translate page ${page.number} ahead" }
            }
        }
    }
}
