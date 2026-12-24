package eu.kanade.tachiyomi.ui.reader.loader

object LlamaBridge {
    init { System.loadLibrary("fishon") }
    external fun load(fd: Int): Boolean
    external fun chat(system: ByteArray, user: ByteArray): ByteArray
}
