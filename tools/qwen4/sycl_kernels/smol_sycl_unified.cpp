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
    static constexpr U width = 576, vocab = 49152;
    Bridge &body;
    U *table{}; // Single canonical AIM A packet, shared by both input paths and head.
    float *rotations{}, *logits{};

    explicit Unified(Bridge &b) : body(b) {}
    Unified(const Unified &) = delete;
    Unified &operator=(const Unified &) = delete;

    ~Unified() {
        try { body.queue.wait(); } catch (...) {}
        for (void *p : {static_cast<void *>(table), static_cast<void *>(rotations),
                        static_cast<void *>(logits)})
            if (p) try { sycl::free(p,body.queue); } catch (...) {}
        body.current = limit+1;
        body.attached = false;
        if (body.closing) delete &body;
    }

    // Read a single BF16 embedding element from an 8 x 64 tile. The same
    // row-major descriptors are used directly by the output projection.
    static Word read_word(const U *packet, U row, U col) {
        const U desc = packet[(row / 8) * (vocab / 64) + col / 64];
        const U tag = desc >> 24;
        const U pos = 2 * (row % 8) + col % 2;
        const U *p = packet + (desc & 0x00ffffffu) * 32 + (col % 64) / 2;
        if (tag == 255)
            return Word(p[32 * (pos / 2)] >> (16 * (pos % 2)));
        const U sm = (p[32 * (pos / 4)] >> (8 * (pos % 4))) & 255u;
        const U delta = (p[32 * (4 + pos / 8)] >> (4 * (pos % 8))) & 15u;
        return Word(((sm & 128u) << 8) | ((tag + delta) << 7) | (sm & 127u));
    }

    static float embedding(const U *packet, U row, U col) {
        return sycl::bit_cast<float>(U(read_word(packet, row, col)) << 16);
    }

    void embed(U token) {
        if (!body.ready || !table || token>=vocab || body.current>=limit)
            throw std::runtime_error("Invalid token, KV extent or missing start");
        auto w = table;
        auto x = body.x;
        body.queue.parallel_for(sycl::range<1>{width}, [=](sycl::id<1> id) {
            x[id[0]] = embedding(w, U(id[0]), token);
        });
    }

    void head() {
        const auto *packet = table;
        // Two groups per 64 columns, four tiles per iteration, one ordered
        // FMA chain. No descriptor permutation or parity split for this table.
        const auto *x = body.out+(body.depth-1)*maxout+next;
        auto y = logits;
        body.queue.parallel_for(sycl::nd_range<1>{vocab, 32}, [=](sycl::nd_item<1> id) {
            const U group = U(id.get_group_linear_id());
            const smol::Job job{0, 0, 0, width, vocab / 2, (group / 2) * 32};
            const auto col = smol::column(job, group, U(id.get_local_linear_id()));
            y[col.output] = project43::calculate<4, false, false, 1>(job, col, packet, x,
                [](float a, U bits, float acc) { return sycl::fma(a, sycl::bit_cast<float>(bits), acc); });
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
