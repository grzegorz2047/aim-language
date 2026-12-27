/* Ogonek. Wspólne porty dla przygotowanych rekordów. Klasyfikator ma dwie
   macierze o elementach -127..127. Wymaga 9 poprawnych grup one-hot
   po 27 bajtów lub 9 numerów symboli 0..26 (wariant zwarty). */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef _WIN32
# define API __declspec(dllexport)
#else
# define API
#endif
#if defined(__AVX2__) && !defined(PORTABLE)
# include <immintrin.h>
# define SIMDECODE 1
#endif

enum { GROUPS=9, VOCAB=27, INPUT=243, H=64, CLASSES=3 };
typedef struct {
    int16_t columns[INPUT][H];
    int16_t logits[CLASSES][H];
    int32_t bias[CLASSES];
} Network;
typedef struct { int16_t pair[4][VOCAB*VOCAB][H]; } Pairs;

API size_t net_bytes(void) { return sizeof(Network); }
API size_t pair_bytes(void) { return sizeof(Pairs); }

API const char *implementation(void) {
#if defined(SIMDECODE) && defined(__AVXVNNI__)
    return "AVX2+AVX-VNNI";
#elif defined(SIMDECODE)
    return "AVX2";
#else
    return "C17";
#endif
}

/* W poprawnym rekordzie dokładnie jedna cecha pierwszej grupy ma wartość
   1, więc dodajemy przesunięcie do każdej z jej kolumn tylko raz. */
API void prepare(Network *restrict w, const int16_t *restrict w1,
                 const int16_t *restrict b1, const int16_t *restrict w2,
                 const int16_t *restrict b2) {
    for (int j=0; j<INPUT; ++j)
        for (int i=0; i<H; ++i)
            w->columns[j][i] = w1[i*INPUT+j] + (j<VOCAB ? b1[i] : 0);
    memcpy(w->logits, w2, sizeof(w->logits));
    for (int cls=0; cls<CLASSES; ++cls) w->bias[cls] = b2[cls];
}

API void make_pairs(Pairs *restrict table, const Network *restrict w) {
    for (int g=0; g<4; ++g)
        for (int a=0; a<VOCAB; ++a)
            for (int b=0; b<VOCAB; ++b)
                for (int i=0; i<H; ++i)
                    table->pair[g][a*VOCAB+b][i] = w->columns[(2*g)*VOCAB+a][i]
                                                  + w->columns[(2*g+1)*VOCAB+b][i];
}

static inline uint8_t winner(int32_t a, int32_t b, int32_t c) {
    return c > (b>a ? b : a) ? 2 : (uint8_t)(b>a);
}

static inline void metadata(int64_t *restrict length, int64_t *restrict status, size_t n) {
    for (size_t r=0; r<n; ++r) length[r] = 1;
    memset(status, 0, n*sizeof(int64_t));
}

/* Wariant gęsty daje kompilatorowi 64 niezależne sumy w pętli wewnętrznej. */
API void dense(const uint8_t *restrict input, uint8_t *restrict out,
               int64_t *restrict length, int64_t *restrict status, size_t n,
               const Network *restrict w, const Pairs *unused) {
    (void)unused;
    for (size_t r=0; r<n; ++r) {
        const uint8_t *x = input + INPUT*r;
        int16_t sums[H] = {0};
        for (int j=0; j<INPUT; ++j)
            for (int i=0; i<H; ++i)
                sums[i] += x[j]*w->columns[j][i];
        int32_t scores[CLASSES];
        for (int k=0; k<CLASSES; ++k) {
            int32_t total = w->bias[k];
            for (int i=0; i<H; ++i)
                total += (sums[i]>0 ? sums[i] : 0)*w->logits[k][i];
            scores[k] = total;
        }
        out[r] = winner(scores[0], scores[1], scores[2]);
    }
    metadata(length, status, n);
}

static inline unsigned symbol(const uint8_t *x, int group) {
#if SIMDECODE
    /* Ostatni odczyt 32 bajtów kończy się dokładnie na bajcie 243.
       Bit 26 jako strażnik zapewnia określony wynik ctz także dla zera. */
    const int shift = group == 8 ? 5 : 0;
    const __m256i v = _mm256_loadu_si256((const __m256i *)(x + VOCAB*group - shift));
    const unsigned bits = (unsigned)_mm256_movemask_epi8(_mm256_slli_epi16(v, 7));
    return (unsigned)__builtin_ctz((bits >> shift) | (1u<<26));
#else
    unsigned index = 0;
    for (int i=0; i<VOCAB; ++i) index |= i * x[group*VOCAB+i];
    return index;
#endif
}

#if SIMDECODE
static inline __m256i load16(const int16_t *p) {
    return _mm256_loadu_si256((const __m256i *)p);
}

static inline __m256i dot(__m256i sum, __m256i x, __m256i weights) {
# ifdef __AVXVNNI__
    return _mm256_dpwssd_avx_epi32(sum, x, weights);
# else
    return _mm256_add_epi32(sum, _mm256_madd_epi16(x, weights));
# endif
}
#endif

/* Wartości przed ReLU należą do -1270..1270, końcowe wyniki mieszczą się
   w ±10 330 752. Żaden wariant nie potrzebuje zaokrąglania ani nasycania. */
static inline uint8_t evaluate(const uint8_t *x, const Network *w,
                               const Pairs *table, int compact, int paired) {
    const int16_t *selected[GROUPS];
    const int count = paired ? 5 : 9;
    if (paired) {
        for (int j=0; j<4; ++j) {
            const unsigned a = compact ? x[2*j] : symbol(x, 2*j);
            const unsigned b = compact ? x[2*j+1] : symbol(x, 2*j+1);
            selected[j] = table->pair[j][a*VOCAB+b];
        }
        selected[4] = w->columns[8*VOCAB + (compact ? x[8] : symbol(x, 8))];
    } else {
        for (int j=0; j<GROUPS; ++j)
            selected[j] = w->columns[j*VOCAB + (compact ? x[j] : symbol(x, j))];
    }
#if SIMDECODE
    const __m256i zero = _mm256_setzero_si256();
    __m256i a=zero, b=zero, c=zero;
# pragma GCC unroll 4
    for (int i=0; i<H; i+=16) {
        __m256i v = load16(selected[0]+i);
# pragma GCC unroll 8
        for (int j=1; j<count; ++j)
            v = _mm256_add_epi16(v, load16(selected[j]+i));
        v = _mm256_max_epi16(v, zero);
        a = dot(a, v, load16(w->logits[0]+i));
        b = dot(b, v, load16(w->logits[1]+i));
        c = dot(c, v, load16(w->logits[2]+i));
    }
    const __m256i pairs = _mm256_hadd_epi32(_mm256_hadd_epi32(a,b), _mm256_hadd_epi32(c,zero));
    const __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs,1));
    return winner(w->bias[0] + _mm_cvtsi128_si32(sum),
                  w->bias[1] + _mm_extract_epi32(sum,1),
                  w->bias[2] + _mm_extract_epi32(sum,2));
#else
    int32_t a=w->bias[0], b=w->bias[1], c=w->bias[2];
    for (int i=0; i<H; ++i) {
        int16_t v=0;
        for (int j=0; j<count; ++j) v += selected[j][i];
        v = v>0 ? v : 0;
        a += v*w->logits[0][i];
        b += v*w->logits[1][i];
        c += v*w->logits[2][i];
    }
    return winner(a,b,c);
#endif
}

#define RUN(name, compact, paired) \
    API void name(const uint8_t *restrict input, uint8_t *restrict out, \
                  int64_t *restrict length, int64_t *restrict status, size_t n, \
                  const Network *restrict w, const Pairs *restrict table) { \
        for (size_t r=0; r<n; ++r) \
            out[r] = evaluate(input+r*(compact ? GROUPS : INPUT), w, table, compact, paired); \
        metadata(length, status, n); \
    }

RUN(sparse, 0, 0)
RUN(pairs, 0, 1)
RUN(compact, 1, 0)
RUN(compact_pairs, 1, 1)

/* Koszt serii małych wywołań C bez kosztu przejść przez ctypes.
   Każde wywołanie zapisuje inny, weryfikowany fragment wyniku. */
typedef void (*kernel)(const uint8_t *, uint8_t *, int64_t *, int64_t *, size_t,
                       const Network *, const Pairs *);
API void sequence(kernel run, const uint8_t *input, uint8_t *out, int64_t *length,
                  int64_t *status, size_t n, const Network *w, const Pairs *table,
                  size_t width, size_t batches) {
    for (size_t i=0; i<batches; ++i)
        run(input+i*n*width, out+i*n, length+i*n, status+i*n, n, w, table);
}
