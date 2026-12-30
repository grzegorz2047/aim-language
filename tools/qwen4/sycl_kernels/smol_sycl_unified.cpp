// Embedding and output projection share the transformer queue and table.
#define SMOL_UNIFIED_OWNER
#include "smol_sycl_block.cpp"
#undef SMOL_UNIFIED_OWNER
#include <cmath>
#include <cstdint>
#include <memory>

namespace {
struct Unified {
    using Word = std::uint16_t;
    static constexpr U width = 576, vocab = 49152, words = width*vocab;
    Bridge &body;
    Word *table{};
    float *rotations{}, *logits{};
    U *winner{}; // Optional device result owned by the Dev6.36 extension.
    std::shared_ptr<struct Replay38> replay; // Optional, bound to this decoder's allocations.

    explicit Unified(Bridge &b) : body(b) {}
    Unified(const Unified &) = delete;
    Unified &operator=(const Unified &) = delete;

    ~Unified() {
        try { body.queue.wait(); } catch (...) {}
        replay.reset();
        for (void *p : {static_cast<void *>(table), static_cast<void *>(rotations),
                        static_cast<void *>(logits), static_cast<void *>(winner)})
            if (p) try { sycl::free(p,body.queue); } catch (...) {}
        body.current = limit+1;
        body.attached = false;
        if (body.closing) delete &body;
    }

    static float unpack(Word high) { return sycl::bit_cast<float>(U(high)<<16); }

    void embed(U token, const U *state=nullptr) {
        if (!body.ready || !table || token>=vocab || body.current>=limit)
            throw std::runtime_error("Invalid token, KV extent or missing start");
        auto w = table;
        auto embedding = body.x;
        body.queue.parallel_for(sycl::range<1>{width}, [=](sycl::id<1> id) {
            embedding[id[0]] = unpack(w[id[0]*vocab+(state ? state[0] : token)]);
        });
    }

    void head() {
        auto w = table;
        // The last next_norm (not the residual) feeds the tied vocabulary
        // projection. Keep the Dev6.32 order and one accumulator per column.
        auto normalized = body.out+(body.depth-1)*maxout+next;
        auto y = logits;
        body.queue.parallel_for(sycl::range<1>{vocab}, [=](sycl::id<1> id) {
            U col = U(id[0]);
            float acc = 0.f;
            #pragma unroll 8
            for (U k=0; k<width; ++k)
                acc = sycl::fma(normalized[k],unpack(w[k*vocab+col]),acc);
            y[col] = acc;
        });
    }

    // Only device work. The caller chooses the readback, waits once, then
    // advances body.current. A failed operation poisons the bridge.
    void enqueue(U token, bool project = true) {
        embed(token);
        {
            struct RestoreRope {
                Bridge &b;
                float *saved;
                ~RestoreRope() { b.rope = saved; }
            } restore{body,body.rope};
            body.rope = rotations+64*body.current;
            body.layers(body.current+1,limit,972);
        }
        if (project) head();
    }

    void step(U token, float *result, size_t length) {
        if (!result || length!=vocab) throw std::runtime_error("Expected full FP32 logits");
        enqueue(token);
        body.queue.memcpy(result,logits,vocab*sizeof(float)).wait_and_throw();
        ++body.current;
    }
};
} // namespace

API void unified_destroy(Unified *p) { delete p; }
