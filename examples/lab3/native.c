/* Dwa odniesienia dla AIM Lab 03. Wejście i wynik to bajty, bez I/O.
   Funkcje wywołuje bench_c.py po sprawdzeniu długości tablic. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

/* Bez macierzy. Najpierw geometria problemu, potem wybór kierunku. */
API void steer(const uint8_t *restrict input, uint8_t *restrict out, int n) {
    static const int vx[] = {5, 4, 0, -4, -5, -4, 0, 4};
    static const int vy[] = {0, 3, 5, 3, 0, -3, -5, -3};
    for (int i = 0; i < n; ++i, input += 8) {
        const int x = input[0] + input[2] - 256, y = input[1] + input[3] - 256;
        int score[8];
        for (int k = 0; k < 8; ++k) {
            const int a = vx[k], b = vy[k];
            const int j = 112 - abs(input[4]-128-10*a) - abs(input[5]-128-10*b);
            const int f = 28 - abs(input[6]-128-2*a) - abs(input[7]-128-2*b);
            score[k] = x*a + y*b - 52*(j > 0 ? j : 0) - 22*(f > 0 ? f : 0);
        }
        int best = 0;
        for (int k = 1; k < 8; ++k)
            if (score[k] > score[best]) best = k;
        out[i] = (uint8_t)('0' + best);
    }
}

/* Klasyfikator 64 → 5×128 → 10. Wiersze parametrów są kolejnymi
   wektorami bias, potem wagi w układzie [wejście][wyjście].
   Ostatnią warstwę uzupełniamy zerami do 16 dla dwóch rejestrów AVX. */
static inline void vector(const float *restrict weights, const float *restrict x,
                          float *restrict y, int width, int outputs, int relu) {
    memcpy(y, weights, (size_t)outputs * sizeof(float));
    const float *w = weights + outputs;
    for (int k = 0; k < width; ++k, w += outputs)
        for (int j = 0; j < outputs; ++j)
            y[j] += x[k] * w[j];
    if (relu)
        for (int j = 0; j < outputs; ++j)
            y[j] = fmaxf(y[j], 0);
}

static inline uint8_t digit(const float *p) {
    int best = 0;
    for (int j = 1; j < 10; ++j)
        if (p[j] > p[best]) best = j;
    return (uint8_t)('0' + best);
}

API void direct(const uint8_t *restrict input, uint8_t *restrict out,
                int n, const float *restrict weights) {
    float a[128], b[128];
    for (int i = 0; i < n; ++i, input += 64) {
        for (int j = 0; j < 64; ++j) a[j] = input[j];
        const float *w = weights;
        vector(w, a, b, 64, 128, 1);
        w += 65*128;
        for (int pair = 0; pair < 2; ++pair) {
            vector(w, b, a, 128, 128, 1);
            w += 129*128;
            vector(w, a, b, 128, 128, 1);
            w += 129*128;
        }
        vector(w, b, a, 128, 16, 0);
        out[i] = digit(a);
    }
}

#if defined(__AVX2__) && defined(__FMA__)
/* Współdziel 16 współczynników między kilkoma przykładami. ReLU odbywa
   się wprost w rejestrach. GCC rozwija pętle o stałych długościach. */
static inline __attribute__((always_inline))
void tile(const float *restrict weights, const float x[][128],
          float y[][128], int width, int outputs, int relu, int rows) {
    for (int j = 0; j < outputs; j += 16) {
        __m256 lo[6], hi[6];
        for (int i = 0; i < rows; ++i) {
            lo[i] = _mm256_loadu_ps(weights+j);
            hi[i] = _mm256_loadu_ps(weights+j+8);
        }
        const float *w = weights + outputs + j;
        for (int k = 0; k < width; ++k, w += outputs) {
            const __m256 u = _mm256_loadu_ps(w);
            const __m256 v = _mm256_loadu_ps(w+8);
            for (int i = 0; i < rows; ++i) {
                __m256 z = _mm256_set1_ps(x[i][k]);
                lo[i] = _mm256_fmadd_ps(u, z, lo[i]);
                hi[i] = _mm256_fmadd_ps(v, z, hi[i]);
            }
        }
        for (int i = 0; i < rows; ++i) {
            if (relu) {
                lo[i] = _mm256_max_ps(lo[i], _mm256_setzero_ps());
                hi[i] = _mm256_max_ps(hi[i], _mm256_setzero_ps());
            }
            _mm256_storeu_ps(y[i]+j, lo[i]);
            _mm256_storeu_ps(y[i]+j+8, hi[i]);
        }
    }
}

static inline __attribute__((always_inline))
void blocked(const uint8_t *restrict input, uint8_t *restrict out, int n,
             const float *restrict weights, int rows) {
    float a[6][128], b[6][128];
    for (; n >= rows; n -= rows, input += 64*rows, out += rows) {
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < 64; ++j)
                a[i][j] = input[i*64+j];
        const float *w = weights;
        tile(w, a, b, 64, 128, 1, rows);
        w += 65*128;
        for (int pair = 0; pair < 2; ++pair) {
            tile(w, b, a, 128, 128, 1, rows);
            w += 129*128;
            tile(w, a, b, 128, 128, 1, rows);
            w += 129*128;
        }
        tile(w, b, a, 128, 16, 0, rows);
        for (int i = 0; i < rows; ++i)
            out[i] = digit(a[i]);
    }
    if (n) direct(input, out, n, weights);
}

API void avx4(const uint8_t *input, uint8_t *out, int n, const float *weights) {
    blocked(input, out, n, weights, 4);
}

API void avx6(const uint8_t *input, uint8_t *out, int n, const float *weights) {
    const int prefix = n - n % 6;
    blocked(input, out, prefix, weights, 6);
    if (prefix != n) avx4(input + 64*prefix, out + prefix, n - prefix, weights);
}
#endif

/* Opcjonalny trzeci wariant. Wywołanie CBLAS z biblioteki ILP64 dostarczanej
   z NumPy. Tablice tymczasowe są przydzielane tylko podczas przygotowania. */
typedef void (*sgemm64)(int, int, int, int64_t, int64_t, int64_t, float, const float *,
                        int64_t, const float *, int64_t, float, float *, int64_t);

API void blas64(const uint8_t *input, uint8_t *out, int n, const float *weights,
                sgemm64 gemm, float *work) {
    float *x = work, *y = work + n*128;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 64; ++j)
            x[i*128+j] = input[i*64+j];
    for (int layer = 0; layer < 6; ++layer) {
        const int width = layer == 0 ? 64 : 128;
        const int outputs = layer == 5 ? 16 : 128;
        /* CblasRowMajor, CblasNoTrans, CblasNoTrans */
        gemm(101, 111, 111, n, outputs, width, 1, x, 128, weights + outputs, outputs, 0, y, 128);
        if (layer == 5) {
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < 10; ++j)
                    y[i*128+j] += weights[j];
                out[i] = digit(y+i*128);
            }
        } else {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < 128; ++j)
                    y[i*128+j] = fmaxf(y[i*128+j] + weights[j], 0);
        }
        weights += outputs * (width + 1);
        float *tmp = x;
        x = y;
        y = tmp;
    }
}
