// IQ1_M packed projections for Zen 4 / AVX-512 VNNI. Exact integer sums per
// group of four, eight FP32 lanes and the ordered final reduction required
// by the ggml x86 IQ1_M reference. No FP reassociation or approximate scales.
#pragma once
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <immintrin.h>
#include <cstring>
#include <cstdlib>
#include <new>
#include <type_traits>
namespace aim_iq {
static_assert(sizeof(block_q8_K)==292);
static inline __m256i fold(__m512i v) {
    return _mm256_add_epi32(_mm512_castsi512_si256(v),_mm512_extracti64x4_epi64(v,1));
}
static inline float sum8(__m256 v) {
    const auto a=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    const auto b=_mm_add_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(b,_mm_movehdup_ps(b)));
}
struct alignas(64) Input {
    __m512i q[4];
    __m256i correction;
    float scale;
    void load(const block_q8_K &t) {
        scale=t.d;
        auto corr=_mm512_setzero_si512();
        for (int j=0;j<4;j++) {
            q[j]=_mm512_loadu_si512(t.qs+64*j);
            corr=_mm512_dpbusd_epi32(corr,_mm512_set1_epi8(16),q[j]);
        }
        correction=fold(corr);
    }
};
static inline void unpack(const block_iq1_m &x, int u, uint16_t scale, __m512i &main, __m512i &delta) {
    uint32_t high;
    std::memcpy(&high,x.qh+4*u,4);
    const auto a=_mm_cvtsi32_si128(high);
    const auto nibbles=_mm_unpacklo_epi8(a,_mm_srli_epi16(a,4));
    const auto low=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x.qs+8*u));
    const auto idx=_mm_and_si128(_mm_unpacklo_epi8(low,nibbles),_mm_set1_epi16(2047));
    const auto grid=_mm512_i32gather_epi64(_mm256_cvtepu16_epi32(idx),iq1s_grid,8);
    const auto sizes=_mm512_set1_epi32(int(0x01010101U|(_pdep_u32(scale,0x07070707U)<<1)));
    const auto s=_mm512_permutexvar_epi8(_mm512_set_epi32(0x03030303,0x03030303,0x03030303,0x03030303,
        0x02020202,0x02020202,0x02020202,0x02020202,0x01010101,0x01010101,0x01010101,0x01010101,0,0,0,0),sizes);
    const auto bias=_mm512_set1_epi8(16);
    const auto plus=_mm512_add_epi8(bias,s);
    const auto minus=_mm512_sub_epi8(bias,s);
    main=_mm512_mask_blend_epi8(_mm512_movepi8_mask(grid),plus,minus);
    main=_mm512_mask_mov_epi8(main,_mm512_cmpeq_epi8_mask(grid,_mm512_setzero_si512()),bias);
    delta=_mm512_mask_blend_epi64(_mm_movemask_epi8(_mm_slli_epi16(nibbles,4)),plus,minus);
}
template<int N> static inline void dot(const block_iq1_m *w, const Input *q, int nb, float *out, int ld) {
    __m256 base[N], delta[N];
    for (int c=0;c<N;c++) base[c]=delta[c]=_mm256_setzero_ps();
    for (int j=0;j<nb;j++) {
        uint64_t bits;
        std::memcpy(&bits,w[j].scales,8);
        const float d=_cvtsh_ss(uint16_t(_pext_u64(bits,0xf000f000f000f000ULL)));
        __m512i acc[N], shift[N];
        for (int c=0;c<N;c++) acc[c]=shift[c]=_mm512_setzero_si512();
        for (int u=0;u<4;u++) {
            __m512i codes,sign;
            unpack(w[j],u,uint16_t(bits>>(u*16)),codes,sign);
            for (int c=0;c<N;c++) {
                const auto x=q[N*j+c].q[u];
                acc[c]=_mm512_dpbusd_epi32(acc[c],codes,x);
                shift[c]=_mm512_dpbusd_epi32(shift[c],sign,x);
            }
        }
        for (int c=0;c<N;c++) {
            const Input &in=q[N*j+c];
            const auto scale=_mm256_set1_ps(in.scale*d);
            const auto a=_mm256_sub_epi32(fold(acc[c]),in.correction);
            const auto b=_mm256_sub_epi32(fold(shift[c]),in.correction);
            base[c]=_mm256_fmadd_ps(scale,_mm256_cvtepi32_ps(a),base[c]);
            delta[c]=_mm256_fmadd_ps(scale,_mm256_cvtepi32_ps(b),delta[c]);
        }
    }
    for (int c=0;c<N;c++) out[c*ld]=sum8(base[c])+0.125f*sum8(delta[c]);
}
// The single-token path keeps eight ordered floating-point lanes.
// Use unsigned grid+1 and subtract the pair sums before exact integer
// multiplication by the odd group scales. The delta is accumulated apart.
namespace single {

// A 16 KiB LUT for unsigned-byte x signed-byte pairs. Add one to each
// ternary coefficient, then remove the known activation sum before scaling.
struct alignas(64) Grid {
    uint64_t table[2048];
    Grid() {
        for (int j = 0; j < 2048; j += 8) {
            const auto v = _mm512_loadu_si512(iq1s_grid + j);
            _mm512_storeu_si512(table + j, _mm512_add_epi8(v, _mm512_set1_epi8(1)));
        }
    }
};
static const Grid grid;

// Reuse pair sums both to remove the bias and to apply the +/- 1/8 term.
struct alignas(64) Input {
    __m512i q[4], s[4];
    float d;
    void load(const block_q8_K &b) {
        d = b.d;
        for (int j = 0; j < 4; j++) {
            q[j] = _mm512_loadu_si512(b.qs + 64*j);
            s[j] = _mm512_maddubs_epi16(_mm512_set1_epi8(1), q[j]);
        }
    }
};

static inline float dot(const block_iq1_m *w, const Input *q, int nb) {
    auto x = _mm256_setzero_ps(), y = x;
    for (int j = 0; j < nb; j++) {
        const auto &a = w[j];
        const auto &b = q[j];
        uint64_t bits;
        std::memcpy(&bits, a.scales, 8);
        const auto d = _mm256_set1_ps(_cvtsh_ss(uint16_t(_pext_u64(bits, 0xf000f000f000f000ULL))) * b.d);
        // Extract all 16 positive odd subscales from the four 12-bit fields.
        const auto shifts = _mm512_set_epi64(0x9000900090009, 0x6000600060006, 0x3000300030003, 0,
                                              0x9000900090009, 0x6000600060006, 0x3000300030003, 0);
        const auto values = _mm512_srlv_epi16(_mm512_set1_epi64(bits), shifts);
        const auto scales = _mm512_or_si512(_mm512_set1_epi16(1),
                                _mm512_and_si512(_mm512_set1_epi16(14), _mm512_slli_epi16(values, 1)));
        __m512i base = _mm512_setzero_si512(), delta = base;
#pragma GCC unroll 4
        for (int u = 0; u < 4; u++) {
            uint32_t high, low0, low1;
            std::memcpy(&high, a.qh + 4*u, 4);
            std::memcpy(&low0, a.qs + 8*u, 4);
            std::memcpy(&low1, a.qs + 8*u + 4, 4);
            const unsigned signs = _pext_u32(high, 0x88888888);
            // 8 indices of 11 bits. Independent loads beat gathers here.
            const uint64_t k = _pdep_u64(low0, 0x00ff00ff00ff00ffULL)
                             | _pdep_u64(high & 0x7777, 0x0f000f000f000f00ULL);
            const uint64_t m = _pdep_u64(low1, 0x00ff00ff00ff00ffULL)
                             | _pdep_u64((high >> 16) & 0x7777, 0x0f000f000f000f00ULL);
            const auto *g = grid.table;
            const auto code = _mm512_set_epi64(
                g[m>>48], g[(m>>32)&65535], g[(m>>16)&65535], g[m&65535],
                g[k>>48], g[(k>>32)&65535], g[(k>>16)&65535], g[k&65535]);
            const auto si = _mm512_add_epi16(_mm512_set1_epi16(u), _mm512_set_epi64(
                0xC000C000C000C, 0xC000C000C000C, 0x8000800080008, 0x8000800080008,
                0x4000400040004, 0x4000400040004, 0, 0));
            const auto size = _mm512_permutexvar_epi16(si, scales);
            const auto sign_size = _mm512_mask_blend_epi64(signs, size,
                _mm512_sub_epi16(_mm512_setzero_si512(), size));
            const auto z = _mm512_sub_epi16(_mm512_maddubs_epi16(code, b.q[u]), b.s[u]);
            base = _mm512_dpwssd_epi32(base, z, size);
            delta = _mm512_dpwssd_epi32(delta, b.s[u], sign_size);
        }
        x = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold(base)), x);
        y = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold(delta)), y);
    }
    return sum8(x) + 0.125f * sum8(y);
}
} // namespace single
// Every invocation has exactly nth terminal tickets. The last one resets
// the queue before the next synchronous ggml node. Each executor owns its
// own queue. Work stealing changes row ownership, never reduction order.
struct alignas(64) Queue {
    std::atomic<int> next{0};
    int claim(int total,int nth) {
        const int index=next.fetch_add(1,std::memory_order_relaxed);
        if(index==total+nth-1)next.store(0,std::memory_order_relaxed);
        return index;
    }
};
template<int N> static void tile(ggml_tensor *dst, int begin, int end, int col, Queue *queue, int nth) {
    auto w=dst->src[0],x=dst->src[1];
    const int nb=w->ne[0]/256,rows=w->ne[1];
    std::conditional_t<N==1,single::Input,Input> q[N*108];
    block_q8_K tmp[108];
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    for (int c=0;c<N;c++) {
        const auto src=static_cast<const float*>(x->data)+(col+c)*x->ne[0];
        quantize(src,tmp,x->ne[0]);
        for (int j=0;j<nb;j++) q[N*j+c].load(tmp[j]);
    }
    auto y=static_cast<float*>(dst->data)+col*rows;
    if constexpr(N==1) {
        const int step=nb>64?12:48;
        const int total=(rows+step-1)/step;
        while(true) {
            const int k=queue->claim(total,nth);
            if(k>=total) break;
            for(int r=k*step;r<std::min(rows,(k+1)*step);r++)
                y[r]=single::dot(static_cast<const block_iq1_m*>(w->data)+nb*r,q,nb);
        }
        return;
    }
    else for (int r=begin;r<end;r++) dot<N>(static_cast<const block_iq1_m*>(w->data)+nb*r,q,nb,y+r,rows);
}
static void matmul(ggml_tensor *dst,int ith,int nth,void *opaque) {
    auto queue=static_cast<Queue*>(opaque);
    const int rows=dst->ne[0],n=dst->ne[1];
    const int begin=rows*ith/nth, end=rows*(ith+1)/nth;
    int c=0;
    for (;c+4<=n;c+=4) tile<4>(dst,begin,end,c,queue,nth);
    if (c+2<=n) {tile<2>(dst,begin,end,c,queue,nth); c+=2;}
    if (c<n) tile<1>(dst,begin,end,c,queue,nth);
}
// IQ1_M prefill, within namespace aim_iq. Register lanes run across 16 tokens.
struct alignas(64) PackedPrompt {
    int q[80][16],offset[16];
    float d[16];
    void load(int c,const block_q8_K &b){
        int sum=0;
        d[c]=b.d;
        for(int k=0;k<64;++k)std::memcpy(&q[k][c],b.qs+4*k,4);
        // The ggml quantizer leaves bsums untouched for a zero block.
        // Never consult those undefined fields, even if d would zero the product.
        if (b.d==0.0f) {
            offset[c]=0;
            for (int k=64;k<80;k++) q[k][c]=0;
            return;
        }
        for(int k=0;k<16;++k) {
            int s=0; for(int z=0;z<8;++z)s+=b.qs[16*k+z];
            int16_t p[2]={int16_t(s),int16_t(b.bsums[k]-s)};
            std::memcpy(&q[64+k][c],p,4);
            sum+=b.bsums[k];
        }
        offset[c]=-128*sum;
    }
};
struct alignas(64) PackedWeight {
    int w[80];
    void load(const block_iq1_m &x,float &d){
        uint64_t bits;
        std::memcpy(&bits,x.scales,8);
        d=0.125f*_cvtsh_ss(uint16_t(_pext_u64(bits,0xf000f000f000f000ULL)));
        const auto sel=_mm512_setr_epi64(0x3830282018100800,0x7870686058504840,0,0,0,0,0,0);
        __m512i signs[4];
        for(int u=0;u<4;++u) {
            __m512i a;
            unpack(x,u,uint16_t(bits>>(16*u)),a,signs[u]);
            _mm512_store_si512(w+16*u,_mm512_slli_epi32(a,3));
        }
        auto lo=_mm512_permutex2var_epi8(signs[0],sel,signs[1]);
        auto hi=_mm512_permutex2var_epi8(signs[2],sel,signs[3]);
        auto two=_mm256_set_m128i(_mm512_castsi512_si128(hi),_mm512_castsi512_si128(lo));
        _mm512_store_si512(w+64,_mm512_sub_epi16(_mm512_cvtepu8_epi16(two),_mm512_set1_epi16(16)));
    }
};
template<int R> static inline void wide_kernel(const PackedPrompt &p,const PackedWeight *w,
                                              const float *d, float *acc,int stride) {
    __m512i dot[R];
    for(int r=0;r<R;r++)dot[r]=_mm512_load_si512(p.offset);
    #pragma GCC unroll 4
    for(int k=0;k<64;++k) {
        auto q=_mm512_load_si512(p.q[k]);
        for(int r=0;r<R;++r)
            dot[r]=_mm512_dpbusd_epi32(dot[r],_mm512_set1_epi32(w[r].w[k]),q);
    }
    #pragma GCC unroll 4
    for(int k=64;k<80;k++) {
        auto q=_mm512_load_si512(p.q[k]);
        for(int r=0;r<R;++r)
            dot[r]=_mm512_dpwssd_epi32(dot[r],_mm512_set1_epi32(w[r].w[k]),q);
    }
    for(int r=0;r<R;r++){
        auto v=_mm512_mul_ps(_mm512_cvtepi32_ps(dot[r]),_mm512_set1_ps(d[r]));
        auto y=_mm512_fmadd_ps(v,_mm512_load_ps(p.d),_mm512_load_ps(acc+r*stride));
        _mm512_store_ps(acc+r*stride,y);
    }
}
static PackedPrompt* aligned_pack(void* data) {
    return reinterpret_cast<PackedPrompt*>((reinterpret_cast<uintptr_t>(data)+63)&~uintptr_t(63));
}
// Quantize once per token in a shared graph tensor. Its lifetime ends
// after the projection, so the graph allocator can recycle the storage.
static void pack_prompt(ggml_tensor *dst, int ith, int nth, void *) {
    auto x=dst->src[0];
    const int nb=x->ne[0]/256, n=x->ne[1], bands=(n+15)/16;
    auto pack=aligned_pack(dst->data);
    GGML_ASSERT(nb>0 && nb<=108 && n>=8 && n<=256 &&
                reinterpret_cast<uintptr_t>(pack)%alignof(PackedPrompt)==0);
    block_q8_K tmp[108];
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    for(int t=ith;t<bands;t+=nth) {
        for(int j=0;j<nb;j++) {
            auto ptr=&pack[j*bands+t];
            new (ptr) PackedPrompt;
            if(16*t+16>n)std::memset(ptr,0,sizeof(*ptr));
        }
        for(int c=16*t;c<16*t+16 && c<n;c++) {
            quantize(static_cast<const float*>(x->data)+c*x->ne[0],tmp,x->ne[0]);
            for(int j=0;j<nb;j++)pack[j*bands+t].load(c%16,tmp[j]);
        }
    }
}
static void prefill(ggml_tensor *dst,int,int nth,void *opaque) {
    constexpr int R=8,M=64;
    auto w=dst->src[0],x=dst->src[1];
    const int nb=w->ne[0]/256,rows=w->ne[1],n=x->ne[1];
    auto queue=static_cast<Queue*>(opaque);
    GGML_ASSERT(n>=8&&n<=256&&rows%R==0&&nb<=108);
    int bands=(n+15)/16;
    const auto pack=aligned_pack(dst->src[2]->data);
    alignas(64) float acc[M*256], scales[M];
    PackedWeight weights[M];
    auto y=static_cast<float*>(dst->data);
    const int total=(rows+M-1)/M;
    while(true) {
        const int k=queue->claim(total,nth);
        if(k>=total) break;
        const int start=k*M;
        int count=std::min(M,rows-start);
        for(int r=0;r<count;r++)std::memset(acc+r*256,0,bands*64);
        for(int j=0;j<nb;j++) {
            for(int r=0;r<count;++r)
                weights[r].load(static_cast<const block_iq1_m*>(w->data)[nb*(start+r)+j],scales[r]);
            for(int t=0;t<bands;t++)
                for(int r=0;r<count;r+=R)
                    wide_kernel<R>(pack[j*bands+t],weights+r,scales+r,acc+256*r+16*t,256);
        }
        for(int c=0;c<n;c++)for(int r=0;r<count;r++)y[c*rows+start+r]=acc[256*r+c];
    }
}

static ggml_tensor *project(ggml_context *ctx,ggml_tensor *w,ggml_tensor *x,Queue &queue) {
    if (w->type!=GGML_TYPE_IQ1_M || x->ne[1]>256 || w->ne[1]%8 ||
        std::getenv("GGML_CPU_TILED_MM_FORCE") || std::getenv("GGML_CPU_TILED_MM"))
        return ggml_mul_mat(ctx,w,x);
    GGML_ASSERT(x->type==GGML_TYPE_F32 && x->ne[0]==w->ne[0] && x->ne[0]<=27648);
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(x));
    ggml_tensor *args[]={w,x,nullptr};
    const bool wide=x->ne[1]>=8;
    if(wide) {
        const auto size=63+sizeof(PackedPrompt)*(x->ne[0]/256)*((x->ne[1]+15)/16);
        args[2]=ggml_custom_4d(ctx,GGML_TYPE_I8,size,1,1,1,&x,1,pack_prompt,GGML_N_TASKS_MAX,nullptr);
    }
    return ggml_custom_4d(ctx,GGML_TYPE_F32,w->ne[1],x->ne[1],1,1,args,wide?3:2,wide?prefill:matmul,GGML_N_TASKS_MAX,&queue);
}
}
