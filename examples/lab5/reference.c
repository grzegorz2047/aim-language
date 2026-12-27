/* Kompilacja przez bench.py. Każdy wariant zwraca id oraz length i status. */
#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

enum { K = 24, WIDTH = 30, S = 316 };
typedef uint32_t Costs[3][S][K];
static const int bayer[] = {0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5};

static inline int offset(const uint8_t *p) {
    return p[5] * (2*bayer[4*(p[4]&3) + (p[3]&3)]-15);
}

/* Wersja ogólna. W każdym wierszu mogą być inne dostępne materiały. */
API void direct(const uint8_t *restrict rows, uint8_t *restrict out,
                int64_t *restrict length, int64_t *restrict status,
                size_t n, const uint8_t *restrict rgb) {
    for (size_t i = 0; i < n; ++i, rows += WIDTH) {
        uint32_t best = UINT32_MAX;
        unsigned active = 0, invalid = rows[5] > 2;
        int d = invalid ? 0 : offset(rows);
        for (unsigned k = 0; k < K; ++k) {
            unsigned flag = rows[6+k];
            active |= flag;
            invalid |= flag > 1;
            int r = rows[0]+d-rgb[3*k];
            int g = rows[1]+d-rgb[3*k+1];
            int b = rows[2]+d-rgb[3*k+2];
            uint32_t distance = (uint32_t)(3*r*r + 6*g*g + 2*b*b);
            uint32_t score = 32*distance + k + (flag ? 0u : (1u<<29));
            if (score < best) best = score;
        }
        out[i] = invalid || !active ? 255 : (uint8_t)(best & 31);
        length[i] = 1;
        status[i] = 0;
    }
}

/* Wspólna paleta dla obrazu. Każdy kanał po korekcie jest w zakresie -30…285.
   Młodsze 5 bitów zawiera indeks próbki i rozstrzyga remis. */
API void prepare(Costs table, const uint8_t *rgb, const uint8_t *allowed) {
    int weight[] = {3,6,2};
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < S; ++i)
            for (int k = 0; k < K; ++k) {
                int v = i-30-rgb[3*k+c];
                uint32_t extra = (uint32_t)k + (allowed[k] ? 0u : (1u<<29));
                table[c][i][k] = (uint32_t)(weight[c]*v*v*32) + (c == 0 ? extra : 0u);
            }
}

static inline uint8_t match(const Costs t, int r, int g, int b) {
    uint32_t best = UINT32_MAX;
    for (int k = 0; k < K; ++k) {
        uint32_t value = t[0][r][k] + t[1][g][k] + t[2][b][k];
        if (value < best) best = value;
    }
    return (uint8_t)(best & 31);
}

API void channels(const uint8_t *restrict rows, uint8_t *restrict out,
                  int64_t *restrict length, int64_t *restrict status,
                  size_t n, const Costs t) {
    for (size_t i = 0; i < n; ++i, rows += WIDTH) {
        int d = 30 + offset(rows);
        out[i] = match(t, rows[0]+d, rows[1]+d, rows[2]+d);
        length[i] = 1;
        status[i] = 0;
    }
}

API void precompute(uint8_t *restrict lut, const Costs table) {
    for (int r = 0; r < S; ++r)
        for (int g = 0; g < S; ++g)
            for (int b = 0; b < S; ++b)
                *lut++ = match(table, r, g, b);
}

API void lookup(const uint8_t *restrict rows, uint8_t *restrict out,
                int64_t *restrict length, int64_t *restrict status,
                size_t n, const uint8_t *restrict lut) {
    for (size_t i = 0; i < n; ++i, rows += WIDTH) {
        int d = 30 + offset(rows);
        out[i] = lut[((rows[0]+d)*S + rows[1]+d)*S + rows[2]+d];
        length[i] = 1;
        status[i] = 0;
    }
}
