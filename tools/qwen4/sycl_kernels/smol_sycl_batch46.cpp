// One prompt workspace per decoder.
// Build with -ffp-contract=off -fno-fast-math. One caller per decoder.
#define SMOL_BATCH46
#include "smol_sycl_prompt45.cpp"
#include "smol_project46.h"
#include "smol_attention46.h"

namespace batch46 {
constexpr U capacity = 256;
static_assert(limit==capacity+1 && cache==14016);

void check(Unified &u, const U *tokens, size_t n, U chunks, float *scores, size_t count,
           float *stages, size_t elements) {
    auto &b=u.body;
    if (!b.ready || !b.attached || b.closing || b.depth!=30 || b.tile_batch!=4 ||
        !b.ordered || !b.prompt_rows || !b.prompt_scratch || !b.prompt_ids || b.current!=0 ||
        !tokens || !scores || !n || n>capacity || (stages ? elements!=30*n*cache : elements!=0)
        || count!=(stages?n:1)*Unified::vocab)
        throw std::runtime_error("Expected a configured empty decoder and valid prompt buffers");
    const U want=n==1 || n>32 ? 1 : n<=4 ? 16 : n<=16 ? 8 : 2;
    if (chunks!=want) throw std::runtime_error("Expected down chains for the full input length");
    for (size_t i=0; i<n; ++i)
        if (tokens[i]>=Unified::vocab) throw std::runtime_error("Invalid token ID");
}

// Hidden stores the current residual input until normalization<2> replaces it.
// Normalization<0> reads embeddings only. Later layers reuse next from the
// preceding layer, as in the serial path. In audit mode keep norm intact
// until its contents have been copied to the host.
template<unsigned stage, bool audit>
void normalize(Bridge &b, U l, float *rows, U n) {
    auto gamma=b.scales+(3*l+stage)*576;
    b.queue.submit([&](sycl::handler &h) {
        Local<float> tmp(256,h);
        h.parallel_for(sycl::nd_range<1>{size_t(n)*256,256},[=](Item id) {
            U pos=U(id.get_group_linear_id());
            auto row=rows+pos*cache;
            auto value=[=](U i) {
                if constexpr(stage==0) return row[hidden+i];
                if constexpr(stage==1) return row[hidden+i]+row[o+i];
                return row[residual+i]+row[down+i];
            };
            float inv=norm_factor(sum_squares(id,tmp,972,value),972);
            for (U i=U(id.get_local_linear_id());i<576;i+=256) {
                float t=value(i);
                if constexpr(stage==1) row[residual+i]=t;
                if constexpr(stage==2) row[hidden+i]=t;
                float y=scale(t,inv,gamma[i],972);
                constexpr U dst=stage==0 ? norm : (stage==1 ? post : next);
                row[dst+i]=y;
                if constexpr(stage==2 && !audit) row[norm+i]=y;
            }
        });
    });
}

template<U B, bool audit>
void prefill(Unified &u, const U *tokens, U n, U chunks, float *scores, float *stages) {
    auto &b=u.body;
    auto rows=b.prompt_rows;
    auto ids=b.prompt_ids;
    auto table=u.table;
    b.queue.memcpy(ids,tokens,n*sizeof(U));
    b.queue.parallel_for(sycl::range<1>{n*576u},[=](sycl::id<1> id) {
        U p=U(id[0])/576, i=U(id[0])%576;
        rows[p*cache+hidden+i]=Unified::unpack(table[i*Unified::vocab+ids[p]]);
    });
    normalize<0,audit>(b,0,rows,n);
    for (U l=0;l<30;++l) {
        if constexpr(audit) {
            if (l) b.queue.parallel_for(sycl::range<1>{n*576u},[=](sycl::id<1> id) {
                U at=U(id[0])/576*cache+U(id[0])%576;
                rows[at+norm]=rows[at+next];
            });
        }
        project<B,0,15>(b,l,rows,n,chunks);
        attend(u,l,rows,n,b.prompt_scratch);
        project<B,15,9>(b,l,rows,n,chunks);
        normalize<1,audit>(b,l,rows,n);
        project<B,24,48>(b,l,rows,n,chunks);
        b.queue.parallel_for(sycl::range<1>{n*1536u},[=](sycl::id<1> id) {
            U j=U(id[0])/1536*cache+U(id[0])%1536;
            float g=rows[j+gate];
            float s=1.f/(1.f+sycl::native::exp2((-g)*log2e));
            float t=g*s;
            if constexpr(audit) {
                rows[j+sig]=s;
                rows[j+silu]=t;
            }
            rows[j+prod]=t*rows[j+up];
        });
        project<B,72,9,true>(b,l,rows,n,chunks);
        normalize<2,audit>(b,l,rows,n);
        if constexpr(audit) b.queue.memcpy(stages+l*n*cache,rows,n*cache*sizeof(float));
    }
    // Only the last row is consumed by generation. Use the same head kernel
    // and allocation as decode, with one host copy per requested row.
    for (U i=audit ? 0u : n-1; i<n; ++i) {
        b.queue.memcpy(b.out+29*maxout+next,rows+i*cache+next,576*sizeof(float));
        u.head();
        b.queue.memcpy(scores+(audit?i:0)*Unified::vocab,u.logits,Unified::vocab*sizeof(float));
    }
    b.queue.wait_and_throw();
    b.current=n;
}
} // namespace batch46

API int batch_configure(Unified *p,U batch) {
    return p && attempt(&p->body,[&]() {
        auto &b=p->body;
        if (!b.ready || !b.attached || b.closing || b.depth!=30 || b.tile_batch!=4 ||
            !b.ordered || (batch!=8 && batch!=16 && batch!=32))
            throw std::runtime_error("Invalid batch size or layout");
        if (!b.prompt_rows) {
            b.allocations.reserve(b.allocations.size()+3);
            b.prompt_rows=b.allocate<float>(batch46::capacity*cache);
            // Wide vector tiles may read an inactive lane in the last packet.
            // Every packet ends within 256 rows. Inactive lanes never publish.
            b.queue.fill(b.prompt_rows,0.f,batch46::capacity*cache).wait_and_throw();
            b.prompt_scratch=b.allocate<float>(batch46::capacity*(192+9*limit));
            b.prompt_ids=b.allocate<U>(batch46::capacity);
        }
        b.prompt_batch=batch;
    });
}

API int batch_prompt(Unified *p, const U *tokens,size_t n,U chunks,float *scores,size_t count,
                     float *stages,size_t elements) {
    return p && attempt(&p->body,[&]() {
        batch46::check(*p,tokens,n,chunks,scores,count,stages,elements);
        switch (p->body.prompt_batch) {
            case 8:
                if (stages) batch46::prefill<8,true>(*p,tokens,U(n),chunks,scores,stages);
                else batch46::prefill<8,false>(*p,tokens,U(n),chunks,scores,nullptr);
                break;
            case 16:
                if (stages) batch46::prefill<16,true>(*p,tokens,U(n),chunks,scores,stages);
                else batch46::prefill<16,false>(*p,tokens,U(n),chunks,scores,nullptr);
                break;
            case 32:
                if (stages) batch46::prefill<32,true>(*p,tokens,U(n),chunks,scores,stages);
                else batch46::prefill<32,false>(*p,tokens,U(n),chunks,scores,nullptr);
                break;
            default: throw std::runtime_error("Missing packet size");
        }
        p->body.prefill_length = stages ? 0 : U(n);
    });
}

// Audit one fast-prefill row without materializing a layer-by-position trace.
// Reuse the same output slot and head as prefill. The cache is untouched.
API int prompt_row(Unified *p, size_t i, float *scores, size_t count) {
    return p && attempt(&p->body,[&]() {
        auto &b = p->body;
        auto rows = b.prompt_rows;
        if (!b.ready || !b.attached || b.closing || !rows || !scores ||
            count!=Unified::vocab || i>=b.current || b.current!=b.prefill_length)
            throw std::runtime_error("Expected a row of the latest fast prefill");
        b.queue.memcpy(b.out+29*maxout+next,rows+i*cache+next,576*sizeof(float));
        p->head();
        b.queue.memcpy(scores,p->logits,Unified::vocab*sizeof(float));
        b.queue.wait_and_throw();
    });
}
