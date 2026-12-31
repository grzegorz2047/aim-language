// Optional deterministic differential test for the native AIM IQ1_M kernel.
// Build and run on the SAME host with -march=native and the pinned ggml CPU
// build, without -ffast-math. No original weights or tokenizer are required.
// Exit codes: 0 = identical FP32 output bits, 1 = failure, 77 = skipped.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#if defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__) && \
    defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__BMI2__) && \
    defined(__F16C__) && defined(__FMA__) && !defined(AIM_PORTABLE)
#include "qwen2_iq_vnni.h"

namespace {
constexpr int rows = 72; // one 64-row tile and one 8-row tail
static_assert(sizeof(block_iq1_m) == 56 && sizeof(float) == 4);

void fill_weights(ggml_tensor *w, std::mt19937 &rng) {
    auto *p = static_cast<block_iq1_m *>(w->data);
    const int64_t blocks = ggml_nelements(w) / 256;
    for (int64_t j = 0; j < blocks; ++j) {
        auto &b = p[j];
        // All 11-bit grid indices and both delta signs are legal.
        for (auto &v : b.qs) v = static_cast<uint8_t>(rng());
        for (auto &v : b.qh) v = static_cast<uint8_t>(rng());
        // Four high nibbles form one finite positive binary16 multiplier.
        // Each low 12 bits encodes four independent odd subscales.
        const uint16_t half = static_cast<uint16_t>(0x0800u + rng() % 0x3000u);
        for (int i = 0; i < 4; ++i) {
            uint16_t word = static_cast<uint16_t>((rng() & 0x0fffu)
                        | (((half >> (4*i)) & 15u) << 12));
            std::memcpy(b.scales + 2*i, &word, sizeof(word));
        }
    }
}

void fill_input(ggml_tensor *x, int width, int tokens, std::mt19937 &rng) {
    auto *a = static_cast<float *>(x->data);
    for (int c = 0; c < tokens; ++c) {
        auto *row = a + c*width;
        for (int j = 0; j < width; ++j) {
            row[j] = (static_cast<int>(rng() & 65535u) - 32768) * (1.0f / 8192);
        }
        // Exercise zero Q8_K blocks between nonzero blocks, including the
        // first token, and a completely blank token in every multi-token run.
        const int offset = 256 * ((c + 1) % (width / 256));
        std::fill_n(row + offset, 256, 0.0f);
        if (c == 1) std::fill_n(row, width, 0.0f);
    }
}

uint32_t bits(float v) {
    uint32_t result;
    std::memcpy(&result, &v, sizeof(v));
    return result;
}

void check_case(int width, int tokens) {
    std::mt19937 rng(0x51495031u ^ (static_cast<uint32_t>(width) << 8)
                     ^ static_cast<uint32_t>(tokens));
    const size_t arena = (4u << 20) + size_t(width)*tokens*sizeof(float)
                       + size_t(width/256)*((tokens+15)/16)*sizeof(aim_iq::PackedPrompt);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({arena, nullptr, false}), ggml_free);
    if (!ctx) throw std::runtime_error("ggml_init failed");
    auto *w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_IQ1_M, width, rows);
    auto *x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, tokens);
    fill_weights(w, rng);
    fill_input(x, width, tokens, rng);

    // Compare with ordinary ggml dispatch, including its tiled path for n>=8.
    // The vec_dot path alone has a different FP32 reduction order at prefill.
    aim_iq::Queue queue;
    auto *ref = ggml_mul_mat(ctx.get(), w, x);
    auto *out = aim_iq::project(ctx.get(), w, x, queue);
    if (out->op == GGML_OP_MUL_MAT) throw std::runtime_error("unexpected native fallback");
    auto *graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, out);
    const auto *a = static_cast<const float *>(ref->data);
    const auto *b = static_cast<const float *>(out->data);
    for (int threads : {1, 6}) {
        // Reuse the same queue and graph. Poison outputs differently to
        // catch missing stores, even if a previous invocation was correct.
        std::memset(ref->data, 0xff, ggml_nbytes(ref));
        std::memset(out->data, 0x55, ggml_nbytes(out));
        auto plan = ggml_graph_plan(graph, threads, nullptr);
        std::vector<uint8_t> work(plan.work_size, 0);
        plan.work_data = work.data();
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("ggml_graph_compute failed");
        }
        if (queue.next.load() != 0) throw std::runtime_error("queue did not reset");
        for (int i = 0; i < rows*tokens; ++i) {
            if (!std::isfinite(a[i]) || bits(a[i]) != bits(b[i])) {
                std::fprintf(stderr,
                    "width=%d tokens=%d threads=%d col=%d row=%d ggml=%08x aim=%08x\n",
                    width, tokens, threads, i/rows, i%rows, bits(a[i]), bits(b[i]));
                throw std::runtime_error("nonfinite reference or FP32 mismatch");
            }
        }
    }
}
} // namespace

int main() {
    try {
        if (std::getenv("GGML_CPU_TILED_MM_FORCE") || std::getenv("GGML_CPU_TILED_MM")) {
            throw std::runtime_error("unset GGML_CPU_TILED_MM and GGML_CPU_TILED_MM_FORCE");
        }
        ggml_cpu_init();
        if (!ggml_cpu_has_avx512_vnni() || !ggml_cpu_has_avx512_vbmi() ||
            !ggml_cpu_has_bmi2() || !ggml_cpu_has_f16c() || !ggml_cpu_has_fma()) {
            std::puts("SKIP: ggml CPU library lacks the required x86 extensions");
            return 77;
        }
        int runs = 0, values = 0;
        for (int width : {5120, 27648}) {
            for (int tokens : {1, 2, 3, 7, 8, 9, 16, 26, 64, 192, 248}) {
                check_case(width, tokens);
                runs += 2;
                values += 2*rows*tokens;
            }
        }
        std::printf("PASS: %d projections, %d bit-identical FP32 values\n", runs, values);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
#else
int main() {
    std::puts("SKIP: native build requires AVX-512 VL/VNNI/VBMI/BW/DQ, BMI2, F16C and FMA");
    return 77;
}
#endif
