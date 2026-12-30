// CPU comparison harness for llama.cpp 46974534e211561782ef15fe145db495d09871de.
// Linux, one sequence. The prompt already contains all special tokens.
// Output: one row of raw FP32 logits per prediction, starting with the prefill.
#include "llama.h"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int capacity = 256;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

int number(const std::string &text, int low, int high) {
    int value = 0;
    const auto end = text.data() + text.size();
    const auto r = std::from_chars(text.data(), end, value);
    if (r.ec != std::errc{} || r.ptr != end || value < low || value > high)
        throw std::runtime_error("Invalid token ID, thread count or step count");
    return value;
}

std::vector<llama_token> prompt(const char *path, int steps) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open prompt file");
    std::vector<llama_token> tokens;
    std::string word;
    while (input >> word) {
        if (static_cast<int>(tokens.size()) >= capacity - steps)
            throw std::runtime_error("Prompt length plus decode steps exceeds 256");
        tokens.push_back(number(word, 0, std::numeric_limits<llama_token>::max()));
    }
    if (!input.eof() || input.bad() || tokens.empty())
        throw std::runtime_error("Unreadable or empty prompt");
    return tokens;
}

uint64_t read_bytes() {
    // Process-wide Linux I/O accounting, not the logical size of mapped data.
    std::ifstream io("/proc/self/io");
    std::string field;
    uint64_t value;
    while (io >> field >> value)
        if (field == "read_bytes:") return value;
    throw std::runtime_error("Cannot read read_bytes from /proc/self/io");
}

void log_error(ggml_log_level level, const char *text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN)
        std::fputs(text, stderr);
}

struct Backend {
    Backend() {
        llama_log_set(log_error, nullptr);
        ggml_log_set(log_error, nullptr);
        llama_backend_init();
    }
    ~Backend() { llama_backend_free(); }
};

void run(char **argv) {
    const int threads = number(argv[3], 1, GGML_MAX_N_THREADS);
    const int steps = number(argv[4], 0, capacity - 1);
    const auto tokens = prompt(argv[2], steps);
    const int length = static_cast<int>(tokens.size());
    const auto start = Clock::now();
    Backend backend;
    if (!llama_supports_mmap()) throw std::runtime_error("mmap unavailable");

    ggml_backend_dev_t cpu_only[] = {nullptr};
    auto mp = llama_model_default_params();
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    mp.load_mtp = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model || !llama_model_has_decoder(model.get()) || llama_model_has_encoder(model.get()))
        throw std::runtime_error("Expected a decoder-only GGUF");
    const auto *vocabulary = llama_model_get_vocab(model.get());
    const int vocab = vocabulary ? llama_vocab_n_tokens(vocabulary) : 0;
    if (vocab <= 0) throw std::runtime_error("Invalid vocabulary");
    for (const auto token : tokens)
        if (token >= vocab) throw std::runtime_error("Prompt ID outside model vocabulary");

    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = capacity;
    cp.n_seq_max = cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.type_act = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = cp.op_offload = false;
    cp.moe_cache_size = cp.moe_cache_host_size = 0;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx || llama_n_ctx(ctx.get()) != capacity || llama_n_batch(ctx.get()) != capacity
            || llama_n_ubatch(ctx.get()) != capacity || llama_n_seq_max(ctx.get()) != 1)
        throw std::runtime_error("Could not create requested 256-token context");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) throw std::runtime_error("Could not create batch");
    const double load_s = std::chrono::duration<double>(Clock::now() - start).count();

    using File = std::unique_ptr<std::FILE, int (*)(std::FILE *)>;
    File output(std::fopen(argv[5], "wbx"), std::fclose);
    if (!output) throw std::runtime_error("Cannot create new logits file");
    std::vector<llama_token> ids;
    ids.reserve(steps + 1);
    double prefill_s = 0, decode_s = 0;
    for (int step = 0; step <= steps; ++step) {
        // No warmup, tokenization, sampling or early EOS stop.
        llama_batch_ext_clear(batch.get());
        const int count = step == 0 ? length : 1;
        for (int i = 0; i < count; ++i) {
            const llama_token token = step == 0 ? tokens[i] : ids.back();
            const llama_pos pos = step == 0 ? i : length + step - 1;
            if (llama_batch_ext_add_token(batch.get(), 0, token) != i
                    || !llama_batch_ext_set_pos(batch.get(), i, &pos)
                    || !llama_batch_ext_set_output_logits(batch.get(), i, i == count - 1))
                throw std::runtime_error("Could not populate the batch");
        }

        const auto t = Clock::now();
        const int status = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_synchronize(ctx.get());
        const double seconds = std::chrono::duration<double>(Clock::now() - t).count();
        if (status != 0) throw std::runtime_error("llama_process error " + std::to_string(status));
        if (step == 0) prefill_s = seconds;
        else decode_s += seconds;

        const float *row = llama_get_logits_ith(ctx.get(), -1);
        if (!row) throw std::runtime_error("Missing logits");
        int best = 0;
        for (int j = 0; j < vocab; ++j) {
            if (!std::isfinite(row[j])) throw std::runtime_error("Non-finite logit");
            if (row[j] > row[best]) best = j;
        }
        ids.push_back(best);
        const auto size = static_cast<size_t>(vocab);
        if (std::fwrite(row, sizeof(float), size, output.get()) != size)
            throw std::runtime_error("Short logits write");
    }
    if (std::fclose(output.release()) != 0) throw std::runtime_error("Could not close logits file");
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
    const auto io = read_bytes();
    std::cout << std::setprecision(12) << "{\"ids\":[";
    for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
    std::cout << "],\"load_s\":" << load_s << ",\"prefill_s\":" << prefill_s
              << ",\"decode_s\":" << decode_s << ",\"peak_kib\":" << usage.ru_maxrss
              << ",\"read_bytes\":" << io << ",\"n_prompt\":" << length
              << ",\"steps\":" << steps << ",\"vocab\":" << vocab << "}\n";
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 6)
            throw std::runtime_error("Usage: ref model.gguf prompt.txt threads steps new-logits.f32");
        run(argv);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "llama CPU reference: " << error.what() << '\n';
        return 1;
    }
}
