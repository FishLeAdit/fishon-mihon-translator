package eu.kanade.tachiyomi.ui.reader.loader

import android.content.Context
import android.text.format.Formatter
import com.jakewharton.disklrucache.DiskLruCache
import logcat.LogPriority
import tachiyomi.core.common.util.system.logcat
import java.io.File
import java.io.IOException

/**
 * Finished pages, saved on the phone so each is translated only once. When it's full, the pages read
 * longest ago are removed first. Android's "Clear cache" empties it.
 */
object TranslationCache {
    // Raise this when the pipeline changes, to throw away pages translated the old way
    private const val VERSION = 1
    private const val MAX_BYTES = 500L * 1024 * 1024

    private var cache: DiskLruCache? = null

    // Everything here is synchronized, so nothing reads or saves while the cache is being cleared
    private fun open(context: Context): DiskLruCache {
        return cache ?: DiskLruCache.open(File(context.cacheDir, "translated_pages"), VERSION, 1, MAX_BYTES)
            .also { cache = it }
    }

    /** The saved page, or null if there is none. */
    @Synchronized
    fun get(context: Context, key: String): ByteArray? {
        return try {
            open(context).get(key)?.use { saved -> saved.getInputStream(0).use { it.readBytes() } }
        } catch (e: IOException) {
            logcat(LogPriority.WARN, e) { "Could not read a saved translation" }
            null
        }
    }

    // Failing to save only means translating again later, so the page is still shown
    @Synchronized
    fun put(context: Context, key: String, page: ByteArray) {
        try {
            val editor = open(context).edit(key) ?: return
            try {
                editor.newOutputStream(0).use { it.write(page) }
                editor.commit()
            } finally {
                editor.abortUnlessCommitted()
            }
            open(context).flush()
        } catch (e: IOException) {
            logcat(LogPriority.WARN, e) { "Could not save a translation" }
        }
    }

    /** How much space the saved pages take, ready to show. */
    @Synchronized
    fun readableSize(context: Context): String {
        return Formatter.formatFileSize(context, open(context).size())
    }

    @Synchronized
    fun clear(context: Context) {
        open(context).delete()
        cache = null // delete() also closed it, so open a new one next time
    }
}
