/* Independent C kernels, including tiled dot products and sparse row masks. */
#include <limits.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

enum { F=256, H=208, C=13, G=16, K=64 };

typedef struct {
    int8_t block[C][K][2][32];
    int32_t bias[H];
    uint64_t active[C];
    int8_t plain[H][F];
    /* Prepack just the live tuples for the same family of sparsity shortcuts. */
    int8_t compact[C][K][2][32];
    uint8_t offsets[C][K];
    unsigned lengths[C];
    int8_t half[2*C][K][32];
    uint8_t q8[2*C][K];
    unsigned count8[2*C];
} Net;

size_t net_size(void) { return sizeof(Net); }

const char *implementation(void) {
#if defined(__AVX2__) && defined(__AVXVNNI__)
    return "AVX2 + AVX-VNNI";
#elif defined(__AVX2__)
    return "AVX2";
#else
    return "C17";
#endif
}

void setup(Net *net, const int8_t *w, const int32_t *bias) {
    memcpy(net->bias,bias,sizeof(net->bias));
    memcpy(net->plain,w,sizeof(net->plain));
    memset(net->active,0,sizeof(net->active));
    for (int h=0;h<H;h++) for (int f=0;f<F;f++) {
        int c=h/G, k=f/4;
        int8_t v=w[h*F+f];
        net->block[c][k][(h%G)/8][(h%8)*4+f%4]=v;
        if (v) net->active[c] |= (uint64_t)1 << k;
    }
    for (int c=0;c<C;c++) {
        unsigned count=0;
        for (int k=0;k<K;k++) if ((net->active[c]>>k)&1) {
            net->offsets[c][count]=4*k;
            memcpy(net->compact[c][count++],net->block[c][k],64);
        }
        net->lengths[c]=count;
    }
    for (int g=0;g<2*C;g++) {
        unsigned count=0;
        for (int k=0;k<K;k++) {
            const int8_t *block=net->block[g/2][k][g%2];
            unsigned any=0;
            for (int j=0;j<32;j++) any|=(unsigned)block[j];
            if (any) {
                net->q8[g][count]=4*k;
                memcpy(net->half[g][count++],block,32);
            }
        }
        net->count8[g]=count;
    }
}

static inline uint8_t direct_row(const Net *net, const uint8_t *x) {
    int best=INT_MIN, choice=0;
    for (int h=0;h<H;h++) {
        int score=net->bias[h];
        for (int f=0;f<F;f++) score+=(int)x[f]*net->plain[h][f];
        if (score>best) { best=score; choice=h; }
    }
    return (uint8_t)(choice/G);
}

static inline void metadata(size_t n,int64_t *restrict length,int64_t *restrict status) {
    memset(status,0,n*sizeof(*status));
    for (size_t i=0;i<n;i++) length[i]=1;
}
#define ARGS const Net *net, const uint8_t *restrict src, size_t n, \
             uint8_t *restrict out, int64_t *restrict length, int64_t *restrict status

void direct(ARGS) {
    for (size_t i=0;i<n;i++) out[i]=direct_row(net,src+i*F);
    metadata(n,length,status);
}

#if defined(__AVX2__)
typedef __m256i Vec;

static inline Vec read256(const void *p) {
    return _mm256_loadu_si256((const Vec *)p);
}

static inline Vec broadcast(const uint8_t *p) {
    int32_t v;
    memcpy(&v,p,4);
    return _mm256_set1_epi32(v);
}

static inline Vec dot(Vec total,Vec x,Vec w) {
#ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(total,x,w);
#else
    /* 2*255*63=32130: no signed saturation. */
    Vec v=_mm256_maddubs_epi16(x,w);
    return _mm256_add_epi32(total,_mm256_madd_epi16(v,_mm256_set1_epi16(1)));
#endif
}

/* The four low bits hold the reverse class, so a score tie prefers smaller ids. */
static inline Vec update(Vec best,Vec a,Vec b,int c) {
    Vec score=_mm256_max_epi32(a,b);
    Vec encoded=_mm256_or_si256(_mm256_slli_epi32(score,4),_mm256_set1_epi32(15-c));
    return _mm256_max_epi32(best,encoded);
}

static inline uint8_t finish(Vec scores) {
    __m128i halves=_mm_max_epi32(_mm256_castsi256_si128(scores),_mm256_extracti128_si256(scores,1));
    halves=_mm_max_epi32(halves,_mm_shuffle_epi32(halves,0x4e));
    halves=_mm_max_epi32(halves,_mm_shuffle_epi32(halves,0xb1));
    return (uint8_t)(15-(_mm_cvtsi128_si32(halves)&15));
}

static inline uint64_t populated(const uint8_t *x) {
    /* Bit k means at least one of the four adjacent ink values is nonzero. */
    uint64_t mask=0;
    Vec zero=_mm256_setzero_si256();
    for (int j=0;j<8;j++) {
        Vec empty=_mm256_cmpeq_epi32(read256(x+32*j),zero);
        unsigned bits=(unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(empty));
        mask|=(uint64_t)bits<<(8*j);
    }
    return ~mask;
}

static inline uint8_t sparse_row(const Net *net,const uint8_t *x) {
    uint64_t ink=populated(x);
    Vec best=_mm256_set1_epi32(INT_MIN);
    for (int c=0;c<C;c++) {
        Vec a=read256(net->bias+c*G),b=read256(net->bias+c*G+8);
        uint64_t todo=net->active[c]&ink;
        while (todo) {
            unsigned k=(unsigned)__builtin_ctzll(todo);
            todo &= todo-1;
            Vec v=broadcast(x+4*k);
            a=dot(a,v,read256(net->block[c][k][0]));
            b=dot(b,v,read256(net->block[c][k][1]));
        }
        best=update(best,a,b,c);
    }
    return finish(best);
}

static inline void tile4(const Net *net,const uint8_t *x,uint8_t *y,int compact) {
    Vec best[4];
    for (int r=0;r<4;r++) best[r]=_mm256_set1_epi32(INT_MIN);
    for (int c=0;c<C;c++) {
        Vec a[4],b[4];
        for (int r=0;r<4;r++) {
            a[r]=read256(net->bias+c*G);
            b[r]=read256(net->bias+c*G+8);
        }
        const int8_t (*weights)[2][32]=compact?net->compact[c]:net->block[c];
        unsigned limit=compact?net->lengths[c]:K;
        #pragma GCC unroll 4
        for (unsigned k=0;k<limit;k++) {
            Vec u=read256(weights[k][0]), w=read256(weights[k][1]);
            unsigned off=compact?net->offsets[c][k]:4*k;
            #pragma GCC unroll 4
            for (int r=0;r<4;r++) {
                Vec v=broadcast(x+r*F+off);
                a[r]=dot(a[r],v,u);
                b[r]=dot(b[r],v,w);
            }
        }
        for (int r=0;r<4;r++) best[r]=update(best[r],a[r],b[r],c);
    }
    for (int r=0;r<4;r++) y[r]=finish(best[r]);
}
/* The same exact 8x4 sparsity map as generated4. Amortize one weight load
   over eight inputs. No assumptions on input density or valid drawings. */
static inline void tile8(const Net *net,const uint8_t *x,uint8_t *y) {
    Vec best[8];
    for (int r=0;r<8;r++) best[r]=_mm256_set1_epi32(INT_MIN);
    for (int g=0;g<2*C;g++) {
        Vec a[8];
        for (int r=0;r<8;r++) a[r]=read256(net->bias+8*g);
        #pragma GCC unroll 4
        for (unsigned k=0;k<net->count8[g];k++) {
            Vec w=read256(net->half[g][k]);
            unsigned off=net->q8[g][k];
            #pragma GCC unroll 8
            for (int r=0;r<8;r++) a[r]=dot(a[r],broadcast(x+r*F+off),w);
        }
        for (int r=0;r<8;r++) best[r]=update(best[r],a[r],a[r],g/2);
    }
    for (int r=0;r<8;r++) y[r]=finish(best[r]);
}
#endif

#if defined(__AVX2__)
void sparse(ARGS) {
    for (size_t i=0;i<n;i++) out[i]=sparse_row(net,src+i*F);
    metadata(n,length,status);
}
/* Additional single-glyph baselines. Do not rely on the batch-tail path. */
#if defined(AIM_SINGLE)
void single(ARGS) {
    for (size_t i=0;i<n;i++) {
        const uint8_t *x=src+i*F;
        Vec best=_mm256_set1_epi32(INT_MIN);
        for (int c=0;c<C;c++) {
            Vec a=read256(net->bias+c*G),b=read256(net->bias+c*G+8);
            #pragma GCC unroll 8
            for (unsigned k=0;k<net->lengths[c];k++) {
                Vec v=broadcast(x+net->offsets[c][k]);
                a=dot(a,v,read256(net->compact[c][k][0]));
                b=dot(b,v,read256(net->compact[c][k][1]));
            }
            best=update(best,a,b,c);
        }
        out[i]=finish(best);
    }
    metadata(n,length,status);
}
/* Four classes at once, eight independent accumulators as in generated1. */
void wide(ARGS) {
    for (size_t i=0;i<n;i++) {
        const uint8_t *x=src+i*F;
        Vec best=_mm256_set1_epi32(INT_MIN);
        for (int c=0;c<12;c+=4) {
            Vec a[4],b[4];
            uint64_t mask=0;
            #pragma GCC unroll 4
            for (int j=0;j<4;j++) {
                a[j]=read256(net->bias+(j+c)*G);
                b[j]=read256(net->bias+(j+c)*G+8);
                mask|=net->active[j+c];
            }
            while (mask) {
                unsigned k=(unsigned)__builtin_ctzll(mask);
                mask&=mask-1;
                Vec v=broadcast(x+4*k);
                #pragma GCC unroll 4
                for (int j=0;j<4;j++) {
                    a[j]=dot(a[j],v,read256(net->block[c+j][k][0]));
                    b[j]=dot(b[j],v,read256(net->block[c+j][k][1]));
                }
            }
            for (int j=0;j<4;j++) best=update(best,a[j],b[j],c+j);
        }
        Vec u=read256(net->bias+12*G),v=read256(net->bias+12*G+8);
        #pragma GCC unroll 8
        for (int k=0;k<K;k++) {
            Vec z=broadcast(x+4*k);
            u=dot(u,z,read256(net->block[12][k][0]));
            v=dot(v,z,read256(net->block[12][k][1]));
        }
        out[i]=finish(update(best,u,v,12));
    }
    metadata(n,length,status);
}
#endif
void tiled(ARGS) {
    size_t i=0;
    for (;n-i>=4;i+=4) tile4(net,src+i*F,out+i,0);
    for (;i<n;i++) out[i]=sparse_row(net,src+i*F);
    metadata(n,length,status);
}
void compact(ARGS) {
    size_t i=0;
    for (;n-i>=4;i+=4) tile4(net,src+i*F,out+i,1);
    for (;i<n;i++) out[i]=sparse_row(net,src+i*F);
    metadata(n,length,status);
}
void compact8(ARGS) {
    size_t i=0;
    for (;n-i>=8;i+=8) tile8(net,src+i*F,out+i);
    if (n-i>=4) { tile4(net,src+i*F,out+i,1); i+=4; }
    for (;i<n;i++) out[i]=sparse_row(net,src+i*F);
    metadata(n,length,status);
}
#if defined(AIM_LOWER)
#include "generated.h"
void lowered(ARGS) {
    for (size_t i=0;i<n;i++) generated1(net,src+i*F,out+i);
    metadata(n,length,status);
}
void lowered2(ARGS) {
    size_t i=0;
    for (;n-i>=2;i+=2) generated2(net,src+i*F,out+i);
    for (;i<n;i++) generated1(net,src+i*F,out+i);
    metadata(n,length,status);
}
void lowered4(ARGS) {
    size_t i=0;
    for (;n-i>=4;i+=4) generated4(net,src+i*F,out+i);
    for (;i<n;i++) generated1(net,src+i*F,out+i);
    metadata(n,length,status);
}
#endif
#endif
