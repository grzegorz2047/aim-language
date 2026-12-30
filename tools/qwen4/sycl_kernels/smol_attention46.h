// Dev6.46. Include after smol_sycl_prompt45.cpp. Empty-history prefill only.
// One row per position, all Q/K/V already projected on the same in-order queue.
#pragma once

namespace batch46 {
inline void attend(Unified &u, unsigned layer, float *rows, unsigned n, float *scratch) {
    using namespace attention;
    auto &b = u.body;
    if (!rows || !scratch || !u.rotations || !b.out || layer>=b.depth || !n || n>limit)
        throw std::runtime_error("Invalid batched attention buffers or extent");
    static_assert(q+576==k && qr+576==kr && kr+192==att && maxout==cache+384*limit);
    const auto angles = u.rotations;
    auto kv = b.out + layer*maxout + cache;
    // The first 192*pitch floats hold a transposed copy of active K.
    // Neighbouring score lanes can then read neighbouring time steps.
    const U pitch = (n+7u)&~7u;
    auto keys = scratch;
    auto response = scratch + 192*pitch;

    const auto rotated = b.queue.parallel_for(sycl::range<1>{n*12*32}, [=](sycl::id<1> id) {
        const U index = U(id[0]), t = index/(12*32), head = index/32%12, lane = index%32;
        auto row = rows + t*cache;
        auto rot = angles + 64*t;
        const U i = head*64 + lane;
        const float a = row[q+i], c = row[q+i+32];
        const float cosine = rot[lane], sine = rot[lane+32];
        const float lo = sycl::fma(a,cosine,(-c)*sine);
        const float hi = sycl::fma(c,cosine,a*sine);
        row[qr+i] = lo;
        row[qr+i+32] = hi;
        if (head>=9) {
            const U d = i-576, j = ((head-9)*limit+t)*64+lane;
            keys[d*pitch+t] = kv[j] = lo;
            keys[(d+32)*pitch+t] = kv[j+32] = hi;
            kv[192*limit+j] = row[v+d];
            kv[192*limit+j+32] = row[v+d+32];
        }
    });

    // One group per query position and head. No future key participates
    // in the maximum, exponentials or denominator, including the last tile.
    const auto normalized = b.queue.submit([&](sycl::handler &h) {
        h.depends_on(rotated);
        Local<float> weights(limit,h), tmp(256,h);
        h.parallel_for(sycl::nd_range<1>{n*9*256,256}, [=](Item id) {
            const U index = U(id.get_group_linear_id()), lane = U(id.get_local_linear_id());
            const U t = index/9, head = index%9, active = t+1;
            const auto query = rows + t*cache + qr + head*64;
            const auto key = keys + (head/3)*64*pitch;
            float top = -3.402823466e38f;
            for (U j=lane; j<active; j+=256) {
                const float score = four(64,[=](U i) {
                    return sycl::float2(query[i],key[i*pitch+j]);
                }) * 0.125f;
                weights[j] = score;
                top = sycl::fmax(top, score);
            }
            top = sycl::reduce_over_group(id.get_group(),top,sycl::maximum<float>());
            for (U j=lane; j<active; j+=256) weights[j] = exponential(weights[j],top,0);
            barrier(id);
            const float denom = dot<9>(id,tmp,active,8,[=](U j) {
                return sycl::float2(weights[j],1.f);
            });
            for (U j=lane; j<active; j+=256)
                response[index*limit+j] = normalize(weights[j],denom,0);
        });
    });

    // Same four-term partials and left fold as weighted41::parallel.
    // Short prefixes need fewer workers per channel, so each 256-lane group
    // covers 64, 32 or 16 adjacent channels without crossing a head.
    const U bits = n<=16 ? 6 : n<=32 ? 5 : 4;
    const U channels = 1u<<bits, workers = 256u>>bits;
    b.queue.submit([&](sycl::handler &h) {
        h.depends_on(normalized);
        Local<float> partials(((n+3)/4)*channels,h);
        h.parallel_for(sycl::nd_range<1>{n*576*workers,256}, [=](Item id) {
            const U lane = U(id.get_local_linear_id());
            const U channel = lane & (channels-1), worker = lane>>bits;
            const U index = (U(id.get_group_linear_id())<<bits) + channel;
            const U t = index/576, i = index%576, head = i/64;
            const U active = t+1, chunks = (active+3)/4;
            const auto p = response + (t*9+head)*limit;
            const auto values = kv + 192*limit + head/3*limit*64 + i%64;
            for (U j=worker; j<chunks; j+=workers) {
                const U pos = j*4;
                float s = pos+1<active ? p[pos+1]*values[(pos+1)*64] : 0.f;
                s = sycl::fma(p[pos],values[pos*64],s);
                if (pos+2<active) s = sycl::fma(p[pos+2],values[(pos+2)*64],s);
                if (pos+3<active) s = sycl::fma(p[pos+3],values[(pos+3)*64],s);
                partials[j*channels+channel] = s;
            }
            barrier(id);
            if (!worker) {
                float total = 0.f;
                for (U j=0; j<chunks; ++j) total += partials[j*channels+channel];
                rows[t*cache+att+i] = total;
            }
        });
    });
}
} // namespace batch46
