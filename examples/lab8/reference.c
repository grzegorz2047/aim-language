/* Dublety. Uporządkowane pary deskryptorów -> 128 cech -> werdykt i metadane. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef _WIN32
# define API __declspec(dllexport)
#else
# define API
#endif
#if defined(__AVX2__)
# include <immintrin.h>
#endif

enum { CELLS=64, F=128, H=24, W=256 };
typedef struct {
    int32_t bias[H], scale[H], final;
    int16_t columns[F][H];
    int8_t grouped[F/4][H][4];
} Network;

API const char *implementation(void) {
#if defined(__AVXVNNI__) && defined(__AVX2__)
    return "AVX2 + AVX-VNNI";
#elif defined(__AVX2__)
    return "AVX2";
#else
    return "C17";
#endif
}

API size_t net_bytes(void) { return sizeof(Network); }

API void init(Network *w, const int32_t *matrix, const int32_t *b,
              const int32_t *logits, const int32_t *c) {
    for (int h=0; h<H; ++h) {
        w->bias[h] = b[h];
        w->scale[h] = logits[H+h]-logits[h];
        for (int f=0; f<F; ++f) {
            w->columns[f][h] = (int16_t)matrix[h*F+f];
            w->grouped[f/4][h][f%4] = (int8_t)matrix[h*F+f];
        }
    }
    w->final = c[1]-c[0];
}

static inline unsigned diff(unsigned a, unsigned b) { return a > b ? a-b : b-a; }
static inline unsigned larger(unsigned a, unsigned b) { return a > b ? a : b; }

#if defined(__AVX2__)
static inline __m256i load(const void *p) {
    return _mm256_loadu_si256((const __m256i *)p);
}

static inline __m256i distance(const uint8_t *a, const uint8_t *b) {
    __m256i x = load(a), y = load(b);
    return _mm256_or_si256(_mm256_subs_epu8(x, y), _mm256_subs_epu8(y, x));
}
#endif

static inline void make_row(const uint8_t *a, const uint8_t *b, uint8_t *restrict row) {
#if defined(__AVX2__)
    __m256i cap = _mm256_set1_epi8(63);
    for (int i=0; i<CELLS; i+=32) {
        __m256i dc = distance(a+i, b+i);
        __m256i dr = distance(a+i+64, b+i+64);
        __m256i dg = distance(a+i+128, b+i+128);
        __m256i db = distance(a+i+192, b+i+192);
        __m256i rgb = _mm256_max_epu8(_mm256_max_epu8(dr, dg), db);
        _mm256_storeu_si256((__m256i *)(row+i), _mm256_min_epu8(dc, cap));
        _mm256_storeu_si256((__m256i *)(row+i+64), _mm256_min_epu8(rgb, cap));
    }
#else
    for (int i=0; i<CELLS; ++i) {
        unsigned light = diff(a[i], b[i]);
        unsigned rgb = larger(larger(diff(a[i+64], b[i+64]), diff(a[i+128], b[i+128])),
                              diff(a[i+192], b[i+192]));
        row[i] = (uint8_t)(light<63 ? light : 63);
        row[i+64] = (uint8_t)(rgb<63 ? rgb : 63);
    }
#endif
}

API void pack(const uint8_t *restrict photos, const uint32_t *restrict pair, size_t n,
              uint8_t *restrict rows) {
    for (size_t i=0; i<n; ++i)
        make_row(photos+W*(size_t)pair[2*i], photos+W*(size_t)pair[2*i+1], rows+F*i);
}

static inline int special(const uint8_t *row) {
#if defined(__AVX2__)
    __m256i mask = _mm256_or_si256(_mm256_or_si256(load(row), load(row+32)),
                                  _mm256_or_si256(load(row+64), load(row+96)));
    if (_mm256_testz_si256(mask, mask)) return 2;
    if (!_mm256_testz_si256(mask, _mm256_set1_epi8(-64))) return 255;
#else
    unsigned mask = 0;
    for (int i=0; i<F; ++i) mask |= row[i];
    if (!mask) return 2;
    if (mask > 63) return 255;
#endif
    return -1;
}

static inline uint8_t generic(const uint8_t *row, const Network *w) {
    int code = special(row);
    if (code >= 0) return (uint8_t)code;
    int32_t sums[H];
    memcpy(sums, w->bias, sizeof(sums));
    for (int i=0; i<F; ++i)
        for (int j=0; j<H; ++j)
            sums[j] += (int32_t)row[i] * w->columns[i][j];
    int32_t m = w->final;
    for (int j=0; j<H; ++j) m += (sums[j] > 0 ? sums[j] : 0)*w->scale[j];
    return (uint8_t)(m > 0);
}

#if defined(__AVX2__)
static inline __m256i dot(__m256i accu, __m256i x, __m256i w) {
# ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(accu, x, w);
# else
    /* 2 × 63 × 8 mieści się w int16 bez nasycenia. */
    __m256i prod = _mm256_maddubs_epi16(x,w);
    return _mm256_add_epi32(accu, _mm256_madd_epi16(prod,_mm256_set1_epi16(1)));
# endif
}

static inline uint8_t fast(const uint8_t *row, const Network *w) {
    int code = special(row);
    if (code >= 0) return (uint8_t)code;
    __m256i a=load(w->bias), b=load(w->bias+8), c=load(w->bias+16);
# pragma GCC unroll 4
    for (int f=0; f<F/4; ++f) {
        int32_t bits;
        memcpy(&bits, row+4*f, sizeof(bits));
        __m256i x=_mm256_set1_epi32(bits);
        a=dot(a,x,load(w->grouped[f]));
        b=dot(b,x,load(w->grouped[f]+8));
        c=dot(c,x,load(w->grouped[f]+16));
    }
    __m256i zero = _mm256_setzero_si256();
    a = _mm256_mullo_epi32(_mm256_max_epi32(a,zero),load(w->scale));
    b = _mm256_mullo_epi32(_mm256_max_epi32(b,zero),load(w->scale+8));
    c = _mm256_mullo_epi32(_mm256_max_epi32(c,zero),load(w->scale+16));
    __m256i v = _mm256_add_epi32(a,_mm256_add_epi32(b,c));
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
    sum = _mm_hadd_epi32(sum,sum);
    sum = _mm_hadd_epi32(sum,sum);
    return (uint8_t)(_mm_cvtsi128_si32(sum) + w->final > 0);
}
#else
# define fast generic
#endif

static inline void metadata(int64_t *restrict length, int64_t *restrict status, size_t n) {
    for (size_t i=0; i<n; ++i) length[i]=1;
    memset(status, 0, n*sizeof(int64_t));
}

#define RUN(name, kernel) \
    API void name(const Network *w, const uint8_t *restrict x, size_t n, \
                  uint8_t *restrict out, int64_t *restrict length, int64_t *restrict status) { \
        for (size_t i=0; i<n; ++i) out[i]=kernel(x+i*F,w); \
        metadata(length,status,n); \
    }

RUN(classic, generic)
RUN(optimized, fast)

/* C może wygenerować i od razu zużyć jeden rekord bez materializacji całej partii. */
API void fused(const Network *w, const uint8_t *restrict photos, const uint32_t *restrict pair,
               size_t n, uint8_t *restrict out, int64_t *restrict length, int64_t *restrict status) {
    uint8_t row[F];
    for (size_t i=0; i<n; ++i) {
        make_row(photos+W*(size_t)pair[2*i], photos+W*(size_t)pair[2*i+1], row);
        out[i]=fast(row,w);
    }
    metadata(length,status,n);
}
