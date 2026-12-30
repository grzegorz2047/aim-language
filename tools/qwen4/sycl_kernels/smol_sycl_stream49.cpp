// Compile only this translation unit. Its includes share the bridge implementation.
#include "smol_sycl_batch46.cpp"
#include <array>

namespace stream49 {
// The caller fills one matrix and sets ok only after verifying its digest.
// No pointers to caller data or callbacks survive block_upload_stream49.
using Read = void (*)(U index, void *dst, size_t bytes, U *ok);

void copy(Bridge &b, void *dst, const void *src, size_t size) {
    // Drain even on an asynchronous error, while any temporary is still live.
    try {
        b.queue.memcpy(dst, src, size).wait_and_throw();
    } catch (...) {
        try { b.queue.wait(); } catch (...) {}
        throw;
    }
}

void upload(Bridge &b, Read read, const size_t *sizes, size_t n,
            const float *gamma, size_t len) {
    // This export only supports the full pinned SmolLM2 tiles archive.
    constexpr U depth = 30;
    constexpr size_t payload = 162144256;
    static_assert(smol::count == 7*depth);
    if (!b.allocations.empty() || !read || !sizes || n != smol::count ||
        !gamma || len != depth*3*576)
        throw std::runtime_error("Invalid streaming input or reused bridge");

    // Use the fixed physical allocation and 64-column job ordering.
    // Copy sizes first. The callback never controls allocation offsets.
    constexpr U from[] = {norm,norm,norm,att,post,post,prod};
    constexpr U to[] = {q,k,v,o,gate,up,down};
    std::vector<size_t> bytes(sizes, sizes+n);
    std::vector<Job> plan;
    size_t largest = 0, total = 0;
    for (U i=0; i<n; ++i) {
        const U j = i%7, tiles_n = smol::rows[j]*smol::cols[j]/512;
        const size_t first = ((tiles_n+31)/32 + 6*tiles_n)*128;
        if (bytes[i] < first || bytes[i] > first+256*tiles_n ||
            (bytes[i]-first)%256 || bytes[i] > payload-total)
            throw std::runtime_error("Invalid streaming projection size");
        if (bytes[i] > largest) largest = bytes[i];
        for (U pair=0; pair<smol::cols[j]/2; pair+=32)
            plan.push_back({U(total/4),from[j],to[j]/2,smol::rows[j],smol::cols[j]/2,pair});
        total += bytes[i];
    }
    if (total != payload || plan.size()!=81*depth)
        throw std::runtime_error("Incomplete streaming projection plan");

    // All allocations are owned by the bridge, including on early failure.
    // The usual smol_destroy() releases them. Failed uploads are not reusable.
    b.allocations.reserve(12);
    b.depth = depth;
    b.jobs = b.allocate<Job>(plan.size());
    copy(b,b.jobs,plan.data(),plan.size()*sizeof(Job));
    b.weights = b.allocate<U>(total/4);
    std::vector<U> scratch(largest/4);
    U base = 0;
    for (U i=0; i<n; ++i) {
        U ok = 0;
        read(i,scratch.data(),bytes[i],&ok);
        if (ok != 1) throw std::runtime_error("Unverified streaming matrix");
        const U j = i%7;
        if (j == 6) {
            // parity_tiles performs the same descriptor validation first.
            auto split = smol::parity_tiles(scratch.data(),bytes[i],smol::rows[j],smol::cols[j]);
            copy(b,b.weights+base,split.data(),bytes[i]);
        } else {
            smol::validate(smol::tiles,scratch.data(),bytes[i],smol::rows[j],smol::cols[j]);
            copy(b,b.weights+base,scratch.data(),bytes[i]);
        }
        base += U(bytes[i]/4);
    }
    b.scales = b.allocate<float>(len);
    copy(b,b.scales,gamma,len*sizeof(float));
    b.x = b.allocate<float>(576);
    b.out = b.allocate<float>(maxout*depth);
    b.rope = b.allocate<float>(64);
    b.raw = b.allocate<float>(9*limit);
    b.response = b.allocate<float>(9*limit);
    b.ready = true;
}

void upload_table(Unified &d, Read read, size_t nr) {
    constexpr U tiles_n = (Unified::width / 8) * (Unified::vocab / 64);
    constexpr U descriptors = (tiles_n + 31) / 32, literal_count = 2033;
    constexpr U bytes = (descriptors + tiles_n * 6 + literal_count * 2) * 128;
    constexpr U words = bytes / sizeof(U), chunk = (1u << 20) / sizeof(U);
    static_assert(bytes == 43208960 && descriptors * 32 <= chunk);

    auto &b = d.body;
    d.table = sycl::malloc_device<U>(words, b.queue);
    d.rotations = sycl::malloc_device<float>(nr, b.queue);
    d.logits = sycl::malloc_device<float>(Unified::vocab, b.queue);
    if (!d.table || !d.rotations || !d.logits) throw std::bad_alloc();

    std::vector<U> scratch(chunk);
    std::array<U, literal_count> literals;
    for (U offset = 0; offset < words; offset += chunk) {
        const U count = words - offset < chunk ? words - offset : chunk;
        U ok = 0;
        read(offset / chunk, scratch.data(), count * sizeof(U), &ok);
        if (ok != 1) throw std::runtime_error("Unverified tied A packet");
        if (!offset) {
            // All descriptors fit in the first chunk, including any padding.
            smol::validate_descriptors(scratch.data(), bytes, tiles_n);
            U n = 0;
            for (U i = 0; i < tiles_n; ++i)
                if (scratch[i] >> 24 == 255)
                    literals.at(n++) = (scratch[i] & 0x00ffffffu) * 32;
            if (n != literal_count) throw std::runtime_error("Unexpected literal tile count");
        }

        // Compact exponents are at most 239+15. Check literal BF16 pairs,
        // including both fragments of a tile split across chunk boundaries.
        for (U first : literals) {
            if (first >= offset + count) break;
            const U end = first + 8 * 32;
            for (U i = first < offset ? offset : first; i < end && i < offset + count; ++i) {
                const U pair = scratch[i - offset];
                if ((pair & 0x7f80u) == 0x7f80u || (pair & 0x7f800000u) == 0x7f800000u)
                    throw std::runtime_error("Nonfinite BF16 in tied A literal");
            }
        }
        copy(b, d.table + offset, scratch.data(), count * sizeof(U));
    }
}
} // namespace stream49

API int block_upload_stream49(Bridge *b, stream49::Read read, const size_t *sizes,
                              size_t n, const float *gamma, size_t len) {
    return b && attempt(b,[&]() { stream49::upload(*b,read,sizes,n,gamma,len); });
}

// The Python owner verifies the full table digest before returning success
// from its last callback. The decoder owns the only resident packet.
API Unified *unified_create_stream49(Bridge *b, stream49::Read read, const float *rope, size_t nr) {
    Unified *result = nullptr;
    if (!b || b->attached || b->closing) {
        std::snprintf(error,sizeof(error),"Missing, closing or attached bridge");
        return nullptr;
    }
    attempt(b,[&]() {
        if (!b->ready || b->depth != 30 || !read || !rope || nr != limit*64)
            throw std::runtime_error("Invalid streaming decoder inputs");
        for (size_t i=0; i<nr; ++i)
            if (!std::isfinite(rope[i])) throw std::runtime_error("Nonfinite RoPE row");
        auto decoder = std::make_unique<Unified>(*b);
        stream49::upload_table(*decoder,read,nr);
        stream49::copy(*b,decoder->rotations,rope,nr*sizeof(float));
        b->current = limit+1;
        b->attached = true;
        result = decoder.release();
    });
    return result;
}

// Inspect a bounded [width, n] slice of the resident table with the same
// reader as prefill and decode. The decoder state and KV are unchanged.
API int tied_columns(Unified *p, U first, U n, std::uint16_t *dst, size_t count) {
    return p && attempt(&p->body, [&]() {
        auto &b = p->body;
        if (!b.ready || !b.attached || b.closing || !p->table || !dst ||
            !n || n > 256 || first >= Unified::vocab || n > Unified::vocab - first ||
            count != n * Unified::width)
            throw std::runtime_error("Invalid tied A column range or destination");

        auto table = p->table;
        auto scratch = sycl::malloc_device<std::uint16_t>(count, b.queue);
        if (!scratch) throw std::bad_alloc();
        try {
            b.queue.fill(scratch, std::uint16_t{0x7fc0u}, count);
            b.queue.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> id) {
                const U i = U(id[0]);
                scratch[i] = Unified::read_word(table, i / n, first + i % n);
            });
            stream49::copy(b, dst, scratch, count * sizeof(*dst));
        } catch (...) {
            try { b.queue.wait(); } catch (...) {}
            try { sycl::free(scratch, b.queue); } catch (...) {}
            throw;
        }
        sycl::free(scratch, b.queue);
    });
}
