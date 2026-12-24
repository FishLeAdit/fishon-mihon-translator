package eu.kanade.tachiyomi.ui.reader.loader

object LlamaBridge {
    init { System.loadLibrary("fishon") }
    external fun systemInfo(): String
}
