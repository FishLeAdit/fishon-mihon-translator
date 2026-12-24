// The bridge between Kotlin (LlamaBridge.kt) and llama.cpp
#include <jni.h>
#include "llama.h"

// The function name spells out the Kotlin package, class and method it belongs to
extern "C" JNIEXPORT jstring JNICALL
Java_eu_kanade_tachiyomi_ui_reader_loader_LlamaBridge_systemInfo(JNIEnv *env, jobject) {
    llama_backend_init();
    return env->NewStringUTF(llama_print_system_info());
}

