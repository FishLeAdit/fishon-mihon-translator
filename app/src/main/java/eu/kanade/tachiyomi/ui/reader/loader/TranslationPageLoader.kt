package eu.kanade.tachiyomi.ui.reader.loader

import eu.kanade.tachiyomi.ui.reader.model.ReaderPage

class TranslationPageLoader(
    val delegate: PageLoader,
) : PageLoader() {

    override var isLocal: Boolean
        get() = delegate.isLocal
        set(value) {
            delegate.isLocal = value
        }

    override suspend fun getPages(): List<ReaderPage> {
        return delegate.getPages()
    }

    override suspend fun loadPage(page: ReaderPage) {
        delegate.loadPage(page)
    }

    override fun retryPage(page: ReaderPage) {
        delegate.retryPage(page)
    }

    override fun recycle() {
        super.recycle()
        delegate.recycle()
    }
}

val PageLoader?.unwrapped: PageLoader?
    get() = if (this is TranslationPageLoader) delegate else this
