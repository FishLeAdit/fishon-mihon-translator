// The bridge between Kotlin (LlamaBridge.kt) and llama.cpp
#include <jni.h>
#include <unistd.h>
#include <cstdio>
#include <string>
#include <vector>
#include "llama.h"
#include <chrono>

#ifdef __ANDROID__
#include <android/log.h>
// Send llama.cpp's warnings and errors to Logcat
static void log_to_logcat(ggml_log_level level, const char *text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        __android_log_print(ANDROID_LOG_WARN, "Fishon", "%s", text);
    }
}
#endif

static llama_model *model = nullptr;
static llama_context *ctx = nullptr;

static const int CONTEXT_SIZE = 2048;
static const int THREADS = 2;

static std::string to_string(JNIEnv *env, jbyteArray bytes) {
    std::string text(env->GetArrayLength(bytes), '\0');
    env->GetByteArrayRegion(bytes, 0, text.size(), reinterpret_cast<jbyte *>(&text[0]));
    return text;
}

// Text crosses between Kotlin and C++ as UTF-8 bytes
static jbyteArray to_bytes(JNIEnv *env, const std::string &text) {
    jbyteArray bytes = env->NewByteArray(text.size());
    env->SetByteArrayRegion(bytes, 0, text.size(), reinterpret_cast<const jbyte *>(text.data()));
    return bytes;
}

// The function names spell out the Kotlin package, class and method they belong to
extern "C" JNIEXPORT jboolean JNICALL
Java_eu_kanade_tachiyomi_ui_reader_loader_LlamaBridge_load(JNIEnv *, jobject, jint fd) {
    if (ctx != nullptr) return JNI_TRUE;
#ifdef __ANDROID__
    llama_log_set(log_to_logcat, nullptr);
#endif
    llama_backend_init();

    // Android gave us an open file, not a path, so llama.cpp reads from that
    FILE *file = fdopen(dup(fd), "rb");
    if (file == nullptr) return JNI_FALSE;
    model = llama_model_load_from_file_ptr(file, llama_model_default_params());
    if (model == nullptr) return JNI_FALSE;

    llama_context_params params = llama_context_default_params();
    params.n_ctx = CONTEXT_SIZE;
    params.n_batch = CONTEXT_SIZE;
    params.n_threads = THREADS;
    params.n_threads_batch = THREADS;
    ctx = llama_init_from_model(model, params);
    return ctx != nullptr ? JNI_TRUE : JNI_FALSE;
}

// Wraps the messages in the special markers this model was trained with
static std::string build_prompt(const std::string &system, const std::string &user) {
    const char *format = llama_model_chat_template(model, nullptr);
    // NEW: llama.cpp mistakes CAT's template for another one and drops the </s> markers
    if (format && std::string(format).find("'<|user|>' + message['content'] + eos_token") != std::string::npos) {
        // Test: CAT's own prompt, without our system message
        return "<|user|>Translate the following Japanese text into English.\n\n" + user + "</s><|assistant|>";
    }
    llama_chat_message messages[] = {{"system", system.c_str()}, {"user", user.c_str()}};
    std::vector<char> buffer(system.size() + user.size() + 1024);
    int length = llama_chat_apply_template(format, messages, 2, true, buffer.data(), buffer.size());
    if (length < 0 || length > (int) buffer.size()) return "";
    return std::string(buffer.data(), length);
}

static std::string generate(const std::string &prompt) {
    const llama_vocab *vocab = llama_model_get_vocab(model);

    // Turn the text into tokens. The first call only counts them.
    int count = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), nullptr, 0, true, true);
    if (count <= 0 || count >= CONTEXT_SIZE) return "";
    std::vector<llama_token> tokens(count);
    llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens.data(), count, true, true);

    llama_memory_clear(llama_get_memory(ctx), true);  // forget the previous page

    llama_sampler *sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());  // like temperature 0

    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    for (int i = 0; i < count; i++) {
        int index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        llama_pos position = i;
        llama_batch_ext_set_pos(batch, index, &position);
    }
    llama_batch_ext_set_output_logits(batch, count - 1, true);

    std::string reply;
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    auto prompt_done = start;
    int written = 0;

    // Generate one token at a time, like the OCR decoder loop
    for (llama_pos position = count; position < CONTEXT_SIZE && position < count + 512; position++) {
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
        if (position == count) prompt_done = Clock::now();  // first pass reads the prompt

        llama_token next = llama_sampler_sample(sampler, ctx, -1);
        if (llama_vocab_is_eog(vocab, next)) break;

        char piece[256];
        int size = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, false);
        if (size > 0) reply.append(piece, size);
        written++;

        llama_batch_ext_clear(batch);
        int index = llama_batch_ext_add_token(batch, 0, next);
        llama_batch_ext_set_pos(batch, index, &position);
        llama_batch_ext_set_output_logits(batch, index, true);
    }

#ifdef __ANDROID__
    std::chrono::duration<double> reading = prompt_done - start;
    std::chrono::duration<double> writing = Clock::now() - prompt_done;
    __android_log_print(ANDROID_LOG_INFO, "Fishon",
                        "prompt %d tokens %.1f s, wrote %d tokens %.1f s",
                        count, reading.count(), written, writing.count());
#endif

    llama_batch_ext_free(batch);
    llama_sampler_free(sampler);
    return reply;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_eu_kanade_tachiyomi_ui_reader_loader_LlamaBridge_chat(
        JNIEnv *env, jobject, jbyteArray system, jbyteArray user) {
    if (ctx == nullptr) return to_bytes(env, "");
    std::string prompt = build_prompt(to_string(env, system), to_string(env, user));
    if (prompt.empty()) return to_bytes(env, "ERROR: unknown chat template");
    return to_bytes(env, generate(prompt));
}
