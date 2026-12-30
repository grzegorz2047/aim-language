// Shared by the SYCL bridge and the CPU-only layout/decoder tests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace smol {
using U = std::uint32_t;
constexpr U rows[] = {576, 576, 576, 576, 576, 576, 1536};
constexpr U cols[] = {576, 192, 192, 576, 1536, 1536, 576};
constexpr U count = 30 * 7, nx = 30 * (576 * 6 + 1536), ny = 30 * (576 * 3 + 192 * 2 + 1536 * 2);
enum Format : U { fp32, high16, tiles };
struct Job {
    U base, x, y, height, pairs, col;
};

// Only reads the descriptor prefix. The caller supplies n (8 x 64 tiles)
// and the byte count of the complete packet, including the tile data.
inline void validate_descriptors(const U *words, std::size_t bytes, U n) {
    U plane = (n + 31) / 32;
    if (bytes < plane * 128 || bytes > (plane + n * 8) * 128)
        throw std::runtime_error("Invalid tile size");
    for (U j = n; j < plane * 32; ++j)
        if (words[j]) throw std::runtime_error("Nonzero descriptor padding");
    for (U j = 0; j < n; ++j) {
        U tag = words[j] >> 24;
        if ((tag > 239 && tag != 255) || (words[j] & 0x00ffffff) != plane)
            throw std::runtime_error("Invalid exponent tile descriptor");
        plane += tag == 255 ? 8 : 6;
    }
    if (plane * 128 != bytes) throw std::runtime_error("Invalid tile payload");
}

// Validate canonical plane offsets and exact bounds *before* any device dereference.
inline void validate(U mode, const U *words, std::size_t bytes, U height, U width) {
    if (mode > tiles || !height || !width || height > 1536 || width > 1536 || height % 8 || width % 64)
        throw std::runtime_error("Invalid projection layout");
    if (!words || !bytes || bytes % 4) throw std::runtime_error("Invalid weight buffer");
    const U elements = height * width;
    if (mode == tiles)
        validate_descriptors(words, bytes, elements / 512);
    else if (bytes != elements * (mode == fp32 ? 4u : 2u))
        throw std::runtime_error("Invalid dense size");
}

// Plan entries are always 64 output columns, including for the scalar kernel.
constexpr U phases[] = {(cols[0] + cols[1] + cols[2]) / 64, cols[3] / 64,
                        (cols[4] + cols[5]) / 64, cols[6] / 64};
static_assert(30 * (phases[0] + phases[1] + phases[2] + phases[3]) * 64 == ny);

struct Column {
    U lane, half, output;
};

inline Column column(const Job &job, U group, U lane) {
    // Adjacent groups visit even and odd columns of the same tile. Both
    // read a contiguous plane, using opposite halves of each packed pair.
    const U half = group & 1;
    return {lane, half, 2 * (job.y + job.col + lane) + half};
}

template<Format mode>
inline Column scalar_column(const Job &job, U group, U lane) {
    // FP32 has no packed pairs. Read 32 contiguous values in each group.
    if constexpr (mode == fp32) {
        const U j = (group & 1) * 32 + lane;
        return {j / 2, j % 2, 2 * (job.y + job.col) + j};
    }
    return column(job, group, lane);
}

// Offline conversion of a validated tile stream. Keep each descriptor, its
// plane offset and its total length. Group 32 even lanes before 32 odd lanes.
inline std::vector<U> parity_tiles(const U *src, std::size_t bytes, U h, U w) {
    validate(tiles, src, bytes, h, w);
    std::vector<U> dst(src, src + bytes / sizeof(U));
    for (U j = 0; j < h * w / 512; ++j) {
        const U base = (src[j] & 0x00ffffff) << 5;
        const bool raw = (src[j] >> 24) == 255;
        for (U half = 0; half < 2; ++half) {
            for (U lane = 0; lane < 32; ++lane) {
                U packed[4]{};
                const U *p = src + base + lane;
                for (U r = 0; r < 8; ++r) {
                    if (raw) {
                        const U v = (p[32 * r] >> (16 * half)) & 65535;
                        packed[r / 2] |= v << (16 * (r % 2));
                    } else {
                        const U pos = 2 * r + half;
                        const U sm = (p[32 * (pos / 4)] >> (8 * (pos % 4))) & 255;
                        const U delta = (p[128 + 32 * (pos / 8)] >> (4 * (pos % 8))) & 15;
                        packed[r / 4] |= sm << (8 * (r % 4));
                        packed[2] |= delta << (4 * r);
                    }
                }
                const U planes = raw ? 4 : 3;
                for (U i = 0; i < planes; ++i)
                    dst[base + lane + 32 * (half * planes + i)] = packed[i];
            }
        }
    }
    return dst;
}

template<Format mode, bool parity = false, bool ordered = false, class Fma>
inline float scalar(const Job &job, Column col, const U *data, const float *x, Fma step) {
    static_assert(mode == fp32 || mode == high16 || mode == tiles);
    static_assert(!parity || mode == tiles);
    const U *matrix = data + (mode == fp32 ? 2 * job.base : job.base);
    const U pair = job.col + col.lane;
    float acc = 0.0f;
    for (U k = 0; k < job.height; k += 8) {
        U words[8];
        if constexpr (mode == fp32) {
            for (U r = 0; r < 8; ++r)
                words[r] = matrix[2 * ((k + r) * job.pairs + pair) + col.half];
        } else if constexpr (mode == high16) {
            for (U r = 0; r < 8; ++r)
                words[r] = matrix[(k + r) * job.pairs + pair] >> (16 * col.half);
        } else {
            const U desc = matrix[ordered ? (pair / 32) * (job.height / 8) + k / 8
                                          : (k / 8) * (job.pairs / 32) + pair / 32];
            const U tag = desc >> 24;
            const U *first = matrix + ((desc & 0x00ffffff) << 5) + col.lane;
            if constexpr (parity) {
                if (tag == 255) {
                    const U *p = first + 128 * col.half;
                    for (U r = 0; r < 4; ++r) {
                        const U v = p[32 * r];
                        words[2 * r] = v & 65535;
                        words[2 * r + 1] = v >> 16;
                    }
                } else {
                    const U *p = first + 96 * col.half;
                    const U sm[] = {p[0], p[32]};
                    const U ex = p[64];
                    for (U r = 0; r < 8; ++r) {
                        const U mant = (sm[r / 4] >> (8 * (r % 4))) & 255;
                        const U delta = (ex >> (4 * r)) & 15;
                        words[r] = (mant & 127) | ((mant & 128) << 8) | ((tag + delta) << 7);
                    }
                }
            } else if (tag == 255) {
                for (U r = 0; r < 8; ++r)
                    words[r] = first[r * 32] >> (16 * col.half);
            } else {
                const U sm[] = {first[0], first[32], first[64], first[96]};
                const U ex[] = {first[128], first[160]};
                for (U r = 0; r < 8; ++r) {
                    const U pos = 2 * r + col.half;
                    const U mant = (sm[pos / 4] >> (8 * (pos % 4))) & 255;
                    const U delta = (ex[pos / 8] >> (4 * (pos % 8))) & 15;
                    words[r] = (mant & 127) | ((mant & 128) << 8) | ((tag + delta) << 7);
                }
            }
        }
        // Exactly one accumulator, in the same row order as the float2 kernel.
        for (U r = 0; r < 8; ++r)
            acc = step(x[job.x + k + r], mode == fp32 ? words[r] : words[r] << 16, acc);
    }
    return acc;
}
} // namespace smol
