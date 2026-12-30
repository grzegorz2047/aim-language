// Dev6.43. These helpers also compile in the CPU-only bit-order test.
#pragma once
#include "smol_sycl_layout.h"

namespace project43 {
using namespace smol;

// Row-major -> one contiguous descriptor sequence per group of 64 columns.
// The payload itself never moves. Indices and offsets are in 32-bit words.
inline U ordered_index(U i, U rows8, U groups) {
    return (i%groups)*rows8 + i/groups;
}

#if defined(__clang__)
#define SMOL_TILE_UNROLL _Pragma("unroll")
#else
#define SMOL_TILE_UNROLL
#endif

template<bool parity>
struct Packed {
    U tag, word[parity ? 4 : 8];
    void load(const U *matrix, U desc, Column col) {
        tag = desc >> 24;
        const U *p = matrix + ((desc & 0x00ffffff) << 5) + col.lane;
        if constexpr (parity) p += (tag==255 ? 128 : 96)*col.half;
        // Never read a raw-only plane at the end of a compact matrix.
        constexpr U compact = parity ? 3 : 6;
        SMOL_TILE_UNROLL
        for (U j=0; j<compact; ++j) word[j]=p[32*j];
        if (tag==255) {
            SMOL_TILE_UNROLL
            for (U j=compact; j<(parity ? 4 : 8); ++j) word[j]=p[32*j];
        }
    }

    U bits(U row, U half) const {
        U pos = parity ? row : 2*row+half;
        if (tag==255) return (word[pos/2] >> (16*(pos%2))) << 16;
        U sm = (word[pos/4] >> (8*(pos%4))) & 255;
        U delta = (word[(parity ? 2 : 4)+pos/8] >> (4*(pos%8))) & 15;
        return ((sm&127) << 16) | ((sm&128) << 24) | ((tag+delta) << 23);
    }
};

template<U batch, bool parity, bool ordered, U chunks=1, class Fma>
inline float calculate(Job job, Column col, const U *data, const float *x, Fma step) {
    constexpr U height = parity ? 1536 : 576;
    static_assert(batch==1 || batch==2 || batch==4 || batch==8);
    static_assert(chunks==1 || chunks==2 || chunks==8 || chunks==16);
    static_assert(chunks==1 || (batch==4 && parity && ordered));
    static_assert(height%(8*batch*chunks)==0);
    constexpr U span=height/(8*chunks);
    job.height = height;
    if constexpr (batch==1) return scalar<tiles,parity,ordered>(job,col,data,x,step);
    const U *matrix = data + job.base;
    const U group = job.col/32;
    const U stride = ordered ? 1 : job.pairs/32;
    const U *first = matrix + (ordered ? group*(height/8) : group);
    // Ranges address the full original descriptor table, including its stride.
    auto chain = [&](U first_tile) {
        float acc = 0.f;
        for (U t=first_tile; t<first_tile+span; t+=batch) {
            U desc[batch];
            Packed<parity> packed[batch];
            SMOL_TILE_UNROLL
            for (U i=0; i<batch; ++i) desc[i]=first[(t+i)*stride];
            SMOL_TILE_UNROLL
            for (U i=0; i<batch; ++i) packed[i].load(matrix,desc[i],col);
            // Keep one ordered FMA dependency within this chunk.
            SMOL_TILE_UNROLL
            for (U i=0; i<batch; ++i) {
                SMOL_TILE_UNROLL
                for (U r=0; r<8; ++r)
                    acc=step(x[job.x+8*(t+i)+r],packed[i].bits(r,col.half),acc);
            }
        }
        return acc;
    };
    if constexpr (chunks==1) {
        return chain(0);
    } else if constexpr (chunks==2) {
        const float left=chain(0);
        const float right=chain(span);
        return left+right;
    } else {
        float sum=0.f;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (U part=0; part<chunks; ++part) {
            float value=chain(part*span);
            sum=part==0 ? value : sum+value;
        }
        return sum;
    }
}
#undef SMOL_TILE_UNROLL
} // namespace project43
