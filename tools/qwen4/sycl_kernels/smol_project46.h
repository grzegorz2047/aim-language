// Dev6.46. Include after smol_sycl_prompt45.cpp. The bridge's in-order
// queue orders each projection after the producer of its input stage.
#pragma once

namespace batch46 {

// Keep stage and reduction count in the kernel name for ISA inspection.
// The offsets for QKV, O, gate/up and down are 0, 15, 24 and 72.
template<unsigned B, unsigned offset, unsigned chunks> class Projection46;

template<unsigned B, unsigned offset, unsigned groups, bool parity, unsigned chunks>
inline void submit_projection46(Bridge &b, unsigned layer, float *rows, unsigned n) {
    using smol::U;
    static_assert((B==8 || B==16 || B==32) && 256%B==0);
    static_assert((offset==0 && groups==15 && !parity) ||
                  (offset==15 && groups==9 && !parity) ||
                  (offset==24 && groups==48 && !parity) ||
                  (offset==72 && groups==9 && parity));
    static_assert(chunks==1 || (parity && (chunks==2 || chunks==8 || chunks==16)));
    constexpr U pitch=::cache, height=parity ? 1536 : 576;
    constexpr U tiles=height/8, span=tiles/chunks, reads=B==8 ? 2 : 1;
    static_assert(pitch==14016 && tiles%(chunks*reads)==0);

    const auto *plan=b.jobs+81*layer+offset;
    const auto *weights=b.weights;
    const U packets=(n+B-1)/B;
    b.queue.parallel_for<Projection46<B,offset,chunks>>(
        sycl::nd_range<1>{packets*groups*64,32},[=](sycl::nd_item<1> id) {
            // One work-item owns a column for the entire packet. Neighbouring
            // lanes access consecutive packed words in each 32-word plane.
            const U wg=U(id.get_group_linear_id());
            const U group=wg/packets;
            const U start=B*(wg%packets);
            const smol::Job job=plan[group/2];
            const auto col=smol::column(job,group,U(id.get_local_linear_id()));
            const U *matrix=weights+job.base;
            const U *desc=matrix+(job.col/32)*tiles;
            const float *input=rows+start*pitch+job.x;
            // The input allocation has 256 initialized rows. Adjacent groups
            // share the weight tile across packets. The row stride stays constant
            // in the inner loop even when the last packet has inactive lanes.
            #pragma clang loop unroll(disable)
            for (U part=0; part<chunks; ++part) {
                float acc[B]{};
                #pragma clang loop unroll(disable)
                for (U t=part*span; t<(part+1)*span; t+=reads) {
                    const U d0=desc[t];
                    project43::Packed<parity> packed[reads];
                    packed[0].load(matrix,d0,col);
                    if constexpr(reads>1) packed[1].load(matrix,desc[t+1],col);
                    #pragma unroll
                    for (U i=0; i<reads; ++i) {
                        #pragma unroll
                        for (U r=0; r<8; ++r) {
                            const U k=8*(t+i)+r;
                            const float w=sycl::bit_cast<float>(packed[i].bits(r,col.half));
                            #pragma unroll
                            for (U j=0; j<B; ++j)
                                acc[j]=sycl::fma(input[j*pitch+k],w,acc[j]);
                        }
                    }
                }
                // Independent chains from +0, then the Dev6.45 FP32 left fold.
                #pragma unroll
                for (U j=0; j<B; ++j) {
                    if (start+j<n) {
                        auto &dst=rows[(start+j)*pitch+col.output];
                        dst=part==0 ? acc[j] : dst+acc[j];
                    }
                }
            }
        });
}

// Scratch is n consecutive rows of exactly ::cache floats, without KV.
// The caller selects chunks from the full prompt length, never the tail size.
template<unsigned B, unsigned offset, unsigned groups, bool parity=false>
inline void project(Bridge &b, unsigned layer, float *rows, unsigned n, unsigned chunks) {
    if (!b.ready || !b.ordered || !b.jobs || !b.weights || b.depth!=30 || layer>=b.depth ||
        !rows || !n || n>=attention::limit || (chunks!=1 && chunks!=2 && chunks!=8 && chunks!=16))
        throw std::runtime_error("Invalid batched projection state, layout or extent");
    if constexpr (parity) {
        switch (chunks) {
            case 2: return submit_projection46<B,offset,groups,parity,2>(b,layer,rows,n);
            case 8: return submit_projection46<B,offset,groups,parity,8>(b,layer,rows,n);
            case 16: return submit_projection46<B,offset,groups,parity,16>(b,layer,rows,n);
        }
    }
    submit_projection46<B,offset,groups,parity,1>(b,layer,rows,n);
}
} // namespace batch46
