/* Local single-context CPU bridge, llama.cpp fd36a77cf, Windows x64.
 * Build with gcc -O2 -Wall -shared -static-libgcc -I<include> engine.c
 *     <lib>/llama.dll <lib>/ggml.dll <lib>/ggml-base.dll -o engine.dll
 * The model's read-only file mapping is never written to.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "llama.h"
#include <stdio.h>
#include <string.h>
#define API __declspec(dllexport)

typedef struct {
    const char *op, *name, *source;
    int type_id, itemsize;
    size_t size, stride, index_size;
    const int64_t *ne, *index_ne;
    const size_t *nb, *index_nb;
    const void *indices;
} event_info;
typedef int (*observer)(const event_info *);
static struct llama_model *m;
static struct llama_context *ctx;
static llama_pos next_pos;
static const struct llama_vocab *vocab;
static observer watch;
static bool failed, initialized;
static struct ggml_tensor *active, *original, substitute;
static size_t stride, count;

static void restore(void) {
    if (substitute.data) {
        active->src[0] = original;
        VirtualFree(substitute.data, 0, MEM_RELEASE);
        substitute.data = NULL;
    }
    active = original = NULL;
}

/* Within a hook: shadow only the rows/experts used by one kernel. */
API int stage(int64_t index, const void *data, size_t bytes) {
    if (!active || !original || !stride || index < 0 || (uint64_t)index >= count ||
        bytes != stride || !data || count > SIZE_MAX / stride ||
        count * stride != ggml_nbytes(original) || !ggml_is_contiguous(original)) return -1;
    if (!substitute.data) {
        substitute = *original;
        substitute.data = VirtualAlloc(NULL, count * stride, MEM_RESERVE, PAGE_READWRITE);
        if (!substitute.data) return -2;
    }
    char *dest = (char *) substitute.data + stride * (size_t)index;
    if (!VirtualAlloc(dest, stride, MEM_COMMIT, PAGE_READWRITE)) return -3;
    memcpy(dest, data, stride);
    active->src[0] = &substitute;
    return 0;
}
static bool abort_eval(void *user) { return failed; }
static bool eval_node(struct ggml_tensor *t, bool ask, void *user) {
    if (!ask) {
        restore();
        return !failed;
    }
    if (!failed && watch && (t->op == GGML_OP_GET_ROWS || t->op == GGML_OP_MUL_MAT_ID)) {
        const int axis = t->op == GGML_OP_GET_ROWS ? 1 : 2;
        struct ggml_tensor *idx = t->src[axis];
        original = t->src[0];
        active = t;
        stride = original->nb[axis];
        count = (size_t) original->ne[axis];
        const event_info e = {
            ggml_op_name(t->op), t->name, original->name, original->type,
            idx->type == GGML_TYPE_I32 ? 4 : idx->type == GGML_TYPE_I64 ? 8 : 0,
            ggml_nbytes(original), stride, ggml_nbytes(idx),
            original->ne, idx->ne, original->nb, idx->nb,
            (!idx->buffer || ggml_backend_buffer_is_host(idx->buffer)) ? idx->data : NULL
        };
        failed = watch(&e) != 1;
    }
    /* A false answer to ask would still evaluate the current kernel. On error
       disable it in this graph. The Python wrapper discards the entire context. */
    if (failed) {
        restore();
        t->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    }
    /* Barriers at every node: router top-k is complete at the next ask. */
    return true;
}
static void log_short(enum ggml_log_level level, const char *s, void *p) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(s, stderr);
}
static void initialize(const char *dir) {
    if (initialized) return;
    llama_log_set(log_short, NULL);
    ggml_log_set(log_short, NULL);
    ggml_backend_load_all_from_path(dir);
    llama_backend_init();
    initialized = true;
}
API void stop(void) {
    restore();
    if (ctx) llama_free(ctx);
    if (m) llama_model_free(m);
    ctx = NULL; m = NULL; vocab = NULL; watch = NULL;
}
API int start(const char *dir, const char *path, int threads, int n_ctx, int callback) {
    if (ctx || m) return -1;
    initialize(dir);
    failed = false;
    next_pos = 0;
    struct llama_model_params mp = llama_model_default_params();
    static ggml_backend_dev_t none[] = { NULL };
    mp.devices = none;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.use_extra_bufts = false;
    mp.check_tensors = false;
    mp.load_mtp = false;
    m = llama_model_load_from_file(path, mp);
    if (!m) return -2;
    vocab = llama_model_get_vocab(m);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = n_ctx;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = false;
    cp.moe_cache_size = 0;
    cp.n_outputs_max = 1;
    if (callback) {
        cp.cb_eval = eval_node;
        cp.abort_callback = abort_eval;
    }
    ctx = llama_init_from_model(m, cp);
    if (!ctx) { stop(); return -3; }
    return llama_vocab_n_tokens(vocab);
}
API int encode(const char *s, int len, int *out, int n) {
    return llama_tokenize(vocab, s, len, out, n, false, true);
}
API int piece(int token, char *out, int n) {
    return llama_token_to_piece(vocab, token, out, n, 0, true);
}
API int is_eog(int token) { return llama_vocab_is_eog(vocab, token); }
API int run(int *ids, int n, observer fn, float *logits, int reset) {
    if (!ctx || n < 1 || failed || watch) return -1;
    if (reset) {
        llama_memory_clear(llama_get_memory(ctx), true);
        next_pos = 0;
    }
    struct llama_batch_ext *b = llama_batch_ext_init(ctx);
    if (!b) return -2;
    for (int i = 0; i < n; ++i) {
        const llama_pos pos = next_pos + i;
        if (llama_batch_ext_add_token(b, 0, ids[i]) != i ||
            !llama_batch_ext_set_pos(b, i, &pos) ||
            !llama_batch_ext_set_output_logits(b, i, i == n - 1)) {
            llama_batch_ext_free(b);
            return -3;
        }
    }
    watch = fn;
    int err = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
    llama_synchronize(ctx);
    llama_batch_ext_free(b);
    restore();
    watch = NULL;
    if (failed) return -5;
    if (err) return err;
    next_pos += n;
    float *scores = llama_get_logits_ith(ctx, -1);
    if (!scores) return -4;
    memcpy(logits, scores, sizeof(float) * llama_vocab_n_tokens(vocab));
    return 0;
}
