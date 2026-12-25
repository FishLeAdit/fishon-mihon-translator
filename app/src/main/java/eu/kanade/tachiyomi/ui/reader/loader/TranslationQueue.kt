package eu.kanade.tachiyomi.ui.reader.loader

import android.util.Log
import eu.kanade.tachiyomi.ui.reader.model.ReaderPage
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.completeWith
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.time.Duration.Companion.seconds

/**
 * Translates one page at a time. Each time it's free, it takes the page on screen if that one is waiting,
 * otherwise the nearest page after it, otherwise the nearest one before it.
 * Waiting pages are suspended, so they hold no thread, and a page whose view is gone leaves the queue.
 */
object TranslationQueue {

    private class Request(val page: ReaderPage, val translate: () -> ByteArray) {
        val result = CompletableDeferred<ByteArray>()
    }

    private data class Position(val chapterId: Long?, val index: Int)

    private val waiting = mutableListOf<Request>()

    // Parallelism 1 is what keeps two pages from being translated at once
    private val worker = CoroutineScope(SupervisorJob() + Dispatchers.Default.limitedParallelism(1))

    @Volatile
    private var onScreen: Position? = null

    fun onPageShown(page: ReaderPage) {
        onScreen = Position(page.chapter.chapter.id, page.index)
    }

    suspend fun run(page: ReaderPage, translate: () -> ByteArray): ByteArray {
        val request = Request(page, translate)
        synchronized(waiting) { waiting.add(request) }
        // One turn is added for each request. A turn takes whichever page is most urgent by then
        worker.launch { takeTurn() }
        try {
            return request.result.await()
        } finally {
            synchronized(waiting) { waiting.remove(request) }
        }
    }

    private suspend fun takeTurn() {
        // A neighbor may ask before the page on screen does, so give that one a moment to join.
        // While this turn waits, the page on screen's own turn can run and take it straight away
        val onScreenIsWaiting = synchronized(waiting) { waiting.any { rank(it.page) == 0 } }
        if (!onScreenIsWaiting) delay(1.seconds)
        val request = synchronized(waiting) {
            waiting.minByOrNull { rank(it.page) }?.also { waiting.remove(it) }
        } ?: return
        Log.d("Fishon", "Page ${request.page.number}: its turn")
        request.result.completeWith(runCatching(request.translate))
    }

    // Lower goes first
    private fun rank(page: ReaderPage): Int {
        val current = onScreen
        if (current == null || page.chapter.chapter.id != current.chapterId) return 20_000 + page.index
        val ahead = page.index - current.index
        return if (ahead >= 0) ahead else 10_000 - ahead
    }
}
