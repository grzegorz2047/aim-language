// Dev6.30. The same attention primitives serve decode and the isolated diagnostics.
// Each group owns one reduction. No atomics and no implicit reassociation.
#pragma once
#include <sycl/sycl.hpp>
#include "smol_sycl_layout.h"

namespace attention {
using namespace smol;
using Item = sycl::nd_item<1>;
template<class T> using Local = sycl::local_accessor<T, 1>;
constexpr U limit = 257, dots = 6*7+1, sums = 4*9+2*7, exps = 8, weighted = 6*9+1;
constexpr float log2e = 1.4426950408889634f;

inline void barrier(Item id) { sycl::group_barrier(id.get_group()); }

template<class T>
inline T reduce(Item id, Local<T> tmp, U lanes, bool adjacent, T value) {
    U lane = U(id.get_local_linear_id());
    tmp[lane] = value;
    for (U count = lanes/2; count; count >>= 1) {
        barrier(id);
        if (lane < count) {
            U jump = adjacent ? lanes/(2*count) : count;
            U dst = adjacent ? 2*lane*jump : lane;
            tmp[dst] = tmp[dst] + tmp[dst+jump];
        }
    }
    barrier(id);
    return tmp[0];
}

// mode selects lane count, contiguous vs strided partials, adjacent vs
// halving tree, and whether products get a separate rounding.
template<U powers, typename Pair>
inline float dot(Item id, Local<float> tmp, U n, U mode, Pair pair) {
    U lane = U(id.get_local_linear_id()), lanes = 1u << (mode % powers);
    U kind = mode / powers;
    bool contiguous = kind == 1 || kind == 3 || kind == 4;
    bool adjacent = kind == 1 || kind == 3 || kind == 5;
    U block = (n+lanes-1)/lanes;
    float total = 0;
    if (lane < lanes) {
        U first = contiguous ? lane*block : lane;
        U end = contiguous ? sycl::min(n, first+block) : n;
        for (U i=first; i<end; i+=contiguous ? 1u : lanes) {
            auto ab = pair(i);
            total = kind == 2 || kind == 3 ? total + ab.x()*ab.y() : sycl::fma(ab.x(), ab.y(), total);
        }
    }
    return reduce(id, tmp, lanes, adjacent, total);
}

inline float exponential(float x, float mx, U mode) {
    float a = x*log2e, b = mx*log2e;
    switch (mode) {
        case 1: return sycl::native::exp2(a-b);
        case 2: return sycl::exp(x-mx);
        case 3: return sycl::native::exp(x-mx);
        case 4: return sycl::exp2((x-mx)*log2e);
        case 5: return sycl::native::exp2(sycl::fma(x, log2e, -b));
        case 6: return sycl::native::exp2(sycl::fma(-mx, log2e, a));
        case 7: return sycl::exp2(a-b);
        default: return sycl::native::exp2((x-mx)*log2e);
    }
}

inline float normalize(float x, float sum, U mode) {
    switch (mode) {
        case 1: return x / sum;
        case 2: return x * sycl::native::recip(sum);
        case 3: return sycl::native::divide(x, sum);
        default: return x * (1.f/sum);
    }
}

// Cancellation triples determine the operand tree. The half-ULP probes
// identify the uncontracted second product within every group of four.
template<class Pair>
inline float four(U n, Pair pair) {
    float total = 0;
    for (U j=0; j<n; j+=4) {
        float s = 0;
        if (j+1<n) {
            auto b = pair(j+1);
            s = b.x()*b.y();
        }
        auto a = pair(j);
        s = sycl::fma(a.x(),a.y(),s);
        for (U k=j+2; k<j+4 && k<n; ++k) {
            auto c = pair(k);
            s = sycl::fma(c.x(),c.y(),s);
        }
        total += s;
    }
    return total;
}

inline void scores(sycl::queue &queue, const float *q, const float *keys, U n, U mode, U variants, float *out,
                   U pitch) {
    if (mode+variants==dots) {
        auto dest = out + (variants-1)*9*n;
        queue.parallel_for(sycl::range<1>{9*n}, [=](sycl::id<1> id) {
            U pos = U(id[0]), head = pos/n;
            U off = ((head/3)*pitch + pos%n)*64;
            dest[pos] = four(64,[=](U i) {
                return sycl::float2(q[head*64+i],keys[off+i]);
            })*0.125f;
        });
        if (!--variants) return;
    }
    queue.submit([&](sycl::handler &h) {
        Local<float> tmp(64, h);
        h.parallel_for(sycl::nd_range<1>{variants*9*n*64,64}, [=](Item id) {
            U pos = U(id.get_group_linear_id()), head = pos / n % 9;
            U off = ((head/3)*pitch + pos%n)*64;
            float acc = dot<7>(id, tmp, 64, mode + pos/(9*n), [=](U i) {
                return sycl::float2(q[head*64+i], keys[off+i]);
            });
            if (id.get_local_linear_id()==0) out[pos] = acc * 0.125f;
        });
    });
}

template<bool diagnostic>
inline void softmax(sycl::queue &queue, const float *scores, U n, U expo, U sum, U division,
                    float *output, const float *impulses = nullptr, U *differences = nullptr) {
    // Diagnostic output holds mismatch counts per head for all combinations.
    constexpr U variants = diagnostic ? dots*exps*sums : 1;
    queue.submit([&](sycl::handler &h) {
        Local<float> scratch(256,h), weights(limit,h);
        Local<sycl::uint4> errors(256,h);
        h.parallel_for(sycl::nd_range<1>{variants*9*256,256}, [=](Item id) {
            U index = U(id.get_group_linear_id()), lane = U(id.get_local_linear_id());
            U head = index % 9, m = index / 9;
            U e = diagnostic ? m/sums%exps : expo, s = diagnostic ? m%sums : sum;
            const float *src = scores + (head + (diagnostic ? m/(sums*exps)*9 : 0))*n;
            float top = -3.402823466e38f;
            for (U t=lane; t<n; t+=256) top = sycl::fmax(top, src[t]);
            top = sycl::reduce_over_group(id.get_group(), top, sycl::maximum<float>());
            for (U t=lane; t<n; t+=256) weights[t] = exponential(src[t],top,e);
            barrier(id);
            // Reuse dot with a multiplier of 1 for the sum, selecting all four trees.
            float denom;
            if (s < 36) {
                U mode = s < 18 ? s : s+18;
                denom = dot<9>(id, scratch, n, mode, [=](U t) { return sycl::float2(weights[t],1.f); });
            } else {
                U lanes = 1u << ((s-36)%7);
                float partial = 0;
                if (lane<lanes) {
                    for (U t=lane*4; t<n; t+=lanes*4) {
                        float a = 0;
                        for (U i=t; i<t+4 && i<n; ++i) a += weights[i];
                        partial += a;
                    }
                }
                denom = reduce(id,scratch,lanes,s>=43,partial);
            }
            if constexpr (diagnostic) {
                sycl::uint4 counts(0);
                for (U t=lane; t<n; t+=256) {
                    for (int j=0; j<4; ++j) {
                        auto got = normalize(weights[t],denom,j);
                        counts[j] += sycl::bit_cast<U>(got) != sycl::bit_cast<U>(impulses[head*n+t]);
                    }
                }
                auto total = reduce(id,errors,256,false,counts);
                if (!lane) for (int j=0; j<4; ++j) differences[index*4+j] = total[j];
            } else {
                for (U t=lane; t<n; t+=256) output[head*n+t] = normalize(weights[t],denom,division);
            }
        });
    });
}

inline sycl::event serial_values(sycl::queue &queue, const float *response, const float *values,
                                 U n, float *out, U pitch) {
    return queue.parallel_for(sycl::range<1>{576}, [=](sycl::id<1> id) {
        U i = U(id[0]), head = i/64, base = head/3*pitch*64 + i%64;
        out[i] = four(n,[=](U t) {
            return sycl::float2(response[head*n+t],values[base+t*64]);
        });
    });
}

template<bool diagnostic>
inline void combine(sycl::queue &queue, const float *response, const float *values, U n, U mode, float *out,
                    U pitch) {
    if (!diagnostic && mode==weighted-1) {
        serial_values(queue,response,values,n,out,pitch);
        return;
    }
    constexpr U variants = diagnostic ? weighted*3 : 1;
    queue.submit([&](sycl::handler &h) {
        Local<float> tmp(256,h);
        h.parallel_for(sycl::nd_range<1>{variants*576*256,256}, [=](Item id) {
            U index = U(id.get_group_linear_id()), i = index%576, k = index/576;
            U head = i/64, base = head/3*pitch*64 + i%64;
            U source = diagnostic ? k/weighted : 0;
            auto product = [=](U t) {
                float p = !source ? response[head*n+t] : source==1 ? 1.f/float(n) : 1.f;
                return sycl::float2(p,values[base+t*64]);
            };
            U select = diagnostic ? k%weighted : mode;
            float v;
            if (select==weighted-1) {
                if (id.get_local_linear_id()) return;
                v = four(n,product);
            } else v = dot<9>(id,tmp,n,select,product);
            if (id.get_local_linear_id()==0) out[index] = source==2 ? v*(1.f/float(n)) : v;
        });
    });
}
} // namespace attention
