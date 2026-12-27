/* Pauza. Data are little endian, rows do not require alignment. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

static inline unsigned get16(const uint8_t *p) {
    return p[0] | (unsigned)p[1] << 8;
}

static inline void put24(uint8_t *p, unsigned x) {
    p[0] = (uint8_t)x;
    p[1] = (uint8_t)(x >> 8);
    p[2] = (uint8_t)(x >> 16);
}

/* Same ten input bytes and all three output buffers as gap.onnx. */
void policy(const uint8_t *restrict rows, size_t n, uint8_t *restrict y,
            int64_t *restrict length, int64_t *restrict status) {
    memset(status, 0, n * sizeof(*status));
    memset(y, 0, n * 7);
    for (size_t i = 0; i < n; ++i, rows += 10, y += 7) {
        unsigned duration = get16(rows), minimum = get16(rows+2);
        unsigned keep = get16(rows+4), hz = get16(rows+6);
        unsigned kind = rows[8], active = rows[9];
        length[i] = 1;
        if (minimum < 20 || keep < 1 || keep > 8000 || keep >= minimum ||
            hz < 8000 || active > 7 || kind > 4 || kind == 3) {
            y[0] = 255;
        } else if (duration >= minimum && (kind & active)) {
            unsigned count = (keep * hz + 999) / 1000;
            unsigned left = kind == 1 ? count / 2 : kind == 2 ? 0 : count;
            y[0] = (uint8_t)kind;
            put24(y + 1, left);
            put24(y + 4, count - left);
            length[i] = 7;
        }
    }
}

static inline void toggle(int at, int floor, int *start, int *count, int *out) {
    if (*start < 0) {
        *start = at;
    } else {
        if (*start == 0 || at - *start >= floor) {
            out[*count*2] = *start;
            out[*count*2+1] = at;
            ++*count;
        }
        *start = -1;
    }
}

/* Return maximal quiet runs. Retain even short boundary runs for the next chunk.
   Both channels must be quiet at the very same time. */
static inline int scan(const int16_t *x, int n, int ch, int threshold, int floor, int *out) {
    int i = 0, start = -1, count = 0;
#ifdef __AVX2__
    __m256i hi = _mm256_set1_epi16((short)threshold);
    __m256i lo = _mm256_set1_epi16((short)-threshold);
    unsigned step = (unsigned)ch * 2;
    unsigned mask = ch == 1 ? 0x55555555u : 0x11111111u;
    for (; i+16/ch <= n; i+=16/ch) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i*ch));
        __m256i bad = _mm256_or_si256(_mm256_cmpgt_epi16(v,hi), _mm256_cmpgt_epi16(lo,v));
        unsigned loud = (unsigned)_mm256_movemask_epi8(bad);
        if (ch == 2) loud |= loud >> 2;
        unsigned quiet = ~loud & mask;
        unsigned edges = quiet ^ ((quiet << step) | (unsigned)(start >= 0));
        while (edges) {
            toggle(i + __builtin_ctz(edges)/(ch*2), floor, &start, &count, out);
            edges &= edges-1;
        }
    }
#endif
    for (; i<n; ++i) {
        int a=x[i*ch], b=x[i*ch + ch-1];
        int quiet = a >= -threshold && a <= threshold && b >= -threshold && b <= threshold;
        if (quiet != (start >= 0)) toggle(i, floor, &start, &count, out);
    }
    if (start >= 0) {
        out[count*2] = start;
        out[count*2+1] = n;
        ++count;
    }
    return count;
}

int spans(const int16_t *x, int n, int ch, int threshold, int floor, int *out) {
    return ch == 1 ? scan(x,n,1,threshold,floor,out) : scan(x,n,2,threshold,floor,out);
}

int avx2(void) {
#ifdef __AVX2__
    return 1;
#else
    return 0;
#endif
}
