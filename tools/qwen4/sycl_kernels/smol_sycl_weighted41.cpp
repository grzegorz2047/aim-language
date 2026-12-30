// Parallel weighted sum of values for the nine query heads.
#include "smol_sycl_attention.h"

namespace weighted41 {
using namespace attention;
constexpr U channels = 16, lanes = 16, work = channels*lanes;
constexpr U capacity = (limit+3)/4;

inline sycl::event parallel(sycl::queue &queue, const float *response, const float *values,
                            U n, float *out, U pitch) {
    return queue.submit([&](sycl::handler &h) {
        Local<float> partials(capacity*channels,h);
        h.parallel_for(sycl::nd_range<1>{576*lanes,work}, [=](Item id) {
            U lane = U(id.get_local_linear_id());
            U channel = lane%channels, worker = lane/channels;
            U i = U(id.get_group_linear_id())*channels + channel;
            U head = i/64, chunks = (n+3)/4;
            auto p = response + head*n;
            auto v = values + head/3*pitch*64 + i%64;
            // Each 16-lane strip reads adjacent channels at a given position.
            // Preserve the separately rounded product at offset 1 and the
            // subsequent three FMAs in attention::four. Never pad the tail.
            for (U j=worker; j<chunks; j+=lanes) {
                U t = 4*j;
                float s = t+1<n ? p[t+1]*v[(t+1)*64] : 0.f;
                s = sycl::fma(p[t],v[t*64],s);
                if (t+2<n) s = sycl::fma(p[t+2],v[(t+2)*64],s);
                if (t+3<n) s = sycl::fma(p[t+3],v[(t+3)*64],s);
                partials[j*channels+channel] = s;
            }
            barrier(id);
            if (!worker) {
                // A tree reduction would change FP32 rounding.
                float total = 0.f;
                for (U j=0; j<chunks; ++j) total += partials[j*channels+channel];
                out[i] = total;
            }
        });
    });
}
} // namespace weighted41

#define SMOL_WEIGHTED41
#include "smol_sycl_unified.cpp"
#undef SMOL_WEIGHTED41
