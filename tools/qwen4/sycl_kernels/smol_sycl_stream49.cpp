// Compile only this translation unit. Its includes share the bridge implementation.
#include "smol_sycl_batch46.cpp"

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
} // namespace stream49

API int block_upload_stream49(Bridge *b, stream49::Read read, const size_t *sizes,
                              size_t n, const float *gamma, size_t len) {
    return b && attempt(b,[&]() { stream49::upload(*b,read,sizes,n,gamma,len); });
}

// Preserve the allocation order and layout of the original upload. The Python owner
// supplies the remaining bytes of the *same* validated scales/RoPE/table file.
// Its final callback verifies the full input digest before returning success.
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
        using Word = Unified::Word;
        constexpr U chunk = 1u<<19;
        static_assert(Unified::words%chunk==0 && sizeof(Word)==2);
        decoder->table = sycl::malloc_device<Word>(Unified::words,b->queue);
        decoder->rotations = sycl::malloc_device<float>(nr,b->queue);
        decoder->logits = sycl::malloc_device<float>(Unified::vocab,b->queue);
        if (!decoder->table || !decoder->rotations || !decoder->logits) throw std::bad_alloc();
        std::vector<Word> row(chunk);
        for (U offset=0; offset<Unified::words; offset+=chunk) {
            U ok = 0;
            read(offset/chunk,row.data(),chunk*sizeof(Word),&ok);
            if (ok != 1) throw std::runtime_error("Unverified streaming table");
            for (Word w: row)
                if ((w & 0x7f80u)==0x7f80u) throw std::runtime_error("Nonfinite BF16 table");
            stream49::copy(*b,decoder->table+offset,row.data(),chunk*sizeof(Word));
        }
        stream49::copy(*b,decoder->rotations,rope,nr*sizeof(float));
        b->current = limit+1;
        b->attached = true;
        result = decoder.release();
    });
    return result;
}
