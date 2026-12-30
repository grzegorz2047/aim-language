// Persistent SmolLM2 transformer with device-resident KV cache.
// Compile with -fsycl -O3 -ffp-contract=off -fno-fast-math -shared
#include "smol_sycl_attention.h"
#include <cstdio>
#include <limits>
#include <string>

namespace {
using namespace smol;
using namespace attention;
enum Stage : U { norm=0, q=576, k=1152, v=1344, qr=1536, kr=2112, att=2304,
                 o=2880, residual=3456, post=4032, gate=4608, up=6144,
                 sig=7680, silu=9216, prod=10752, down=12288, next=12864,
                 hidden=13440, cache=14016 };
constexpr U maxout = cache+384*limit, nerrors = dots*exps*sums*9*4, nmixes = 3*weighted*576;
constexpr U norm_modes = 6*9*3*3*2 + 1;
static_assert(hidden+576 == cache && phases[0]+phases[1]+phases[2]+phases[3] == 81);

sycl::device arc() {
    std::vector<sycl::device> devices;
    for (const auto &d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            d.get_info<sycl::info::device::vendor_id>() == 0x8086 &&
            d.get_info<sycl::info::device::name>().find("Arc") != std::string::npos &&
            d.get_info<sycl::info::device::max_work_group_size>() >= 256 &&
            d.has(sycl::aspect::usm_device_allocations))
            devices.push_back(d);
    }
    if (devices.size()!=1) throw std::runtime_error("Expected a single Intel Arc GPU on SYCL Level Zero");
    return devices.front();
}

template<class Value>
inline float sum_squares(Item id, Local<float> tmp, U mode, Value value) {
    if (mode==972) {
        // A 1024-leaf halving tree, omitting 448 zero leaves.
        // Fold the first two levels into a single 256-lane work-group.
        U i = U(id.get_local_linear_id());
        float x = value(i);
        float sum = x*x;
        if (i<64) {
            float z = value(i+512);
            sum += z*z;
        }
        float y = value(i+256);
        sum += y*y;
        return reduce(id,tmp,256,false,sum);
    }
    return dot<9>(id,tmp,576,mode%54,[=](U i) {
        float x = value(i);
        return sycl::float2(x,x);
    });
}

inline float norm_factor(float total, U mode) {
    if (mode==972) mode=0;
    constexpr float eps = 1.e-5f, factor = 1.f/576.f;
    float ms = mode/54%3==0 ? total*factor + eps :
               mode/54%3==1 ? sycl::fma(total,factor,eps) : total/576.f + eps;
    return mode/162%3==0 ? sycl::native::rsqrt(ms) :
           mode/162%3==1 ? sycl::rsqrt(ms) : 1.f/sycl::sqrt(ms);
}
inline float scale(float x, float inv, float gamma, U mode) {
    return mode>=486 && mode<972 ? x*(inv*gamma) : (x*inv)*gamma;
}

struct Bridge {
    sycl::queue queue{arc(), [](sycl::exception_list errors) {
        for (auto e : errors) std::rethrow_exception(e);
#ifdef SMOL_WEIGHTED41_PROFILE
    }, sycl::property_list{sycl::property::queue::in_order{},sycl::property::queue::enable_profiling{}}};
    std::vector<sycl::event> values_trace;
    bool record_values = false;
#else
    }, sycl::property::queue::in_order{}};
#endif
    std::string name = queue.get_device().get_info<sycl::info::device::name>()+" / "+
                       queue.get_device().get_info<sycl::info::device::driver_version>();
    std::vector<void*> allocations;
    float *scales{}, *x{}, *out{}, *rope{}, *raw{}, *response{};
    U *weights{}, *mismatches{};
    float *mixes{};
    Job *jobs{};
    U depth{}, layer{};
    // No active session until kv_start. Zero is a valid empty prefix.
    U current = limit+1;
    bool ready = false;
#ifdef SMOL_WEIGHTED41
    bool parallel_values = false;
#endif
#ifdef SMOL_PROJECT43
    U tile_batch = 1;
    bool ordered = false;
#ifdef SMOL_PROMPT45
    U down_chunks = 1;
#ifdef SMOL_BATCH46
    U prompt_batch{}, *prompt_ids{}, prefill_length{};
    float *prompt_rows{}, *prompt_scratch{};
#endif
#endif
#ifdef SMOL_PROJECT43_TRACE
    bool record_projects = false;
    std::vector<sycl::event> project_events;
    std::vector<U> layer_starts;
#endif
#endif
#ifdef SMOL_UNIFIED_OWNER
    // The single-caller unified ABI keeps its queue alive until the last
    // dependent allocation is freed, even if the owner closes first.
    bool attached = false, closing = false;
#endif

    ~Bridge() {
        try { queue.wait(); } catch (...) {}
        for (void *p : allocations) try { sycl::free(p,queue); } catch (...) {}
    }
    template<class T> T *allocate(size_t size) {
        T *value = sycl::malloc_device<T>(size,queue);
        if (!value) throw std::bad_alloc();
        allocations.push_back(value);
        return value;
    }
#ifdef SMOL_PROJECT43
    template<U offset, U groups, bool parity, U batch, bool contiguous, U chunks=1>
    void submit_project(const float *input) {
        static_assert(chunks==1 || (offset==72 && groups==9 && parity && batch==4 && contiguous));
        auto src = out;
        auto w = weights;
        auto plan = jobs+81*layer+offset;
        auto event = queue.parallel_for(sycl::nd_range<1>{groups*64,32}, [=](Item id) {
            U group = U(id.get_group_linear_id());
            Job job = plan[group/2];
            if constexpr(offset==0) job.pairs = group < 18 ? 288 : 96;
            else job.pairs = offset==24 ? 768 : 288;
            Column col = column(job,group,U(id.get_local_linear_id()));
            src[col.output] = project43::calculate<batch,parity,contiguous,chunks>(job,col,w,input,
                [](float a,U bits,float acc) { return sycl::fma(a,sycl::bit_cast<float>(bits),acc); });
        });
#ifdef SMOL_PROJECT43_TRACE
        if (record_projects) project_events.push_back(event);
#else
        (void)event;
#endif
    }

    template<U offset, U groups, bool parity, bool contiguous>
    void dispatch_project(const float *input) {
        switch (tile_batch) {
            case 1: return submit_project<offset,groups,parity,1,contiguous>(input);
            case 2: return submit_project<offset,groups,parity,2,contiguous>(input);
            case 4: return submit_project<offset,groups,parity,4,contiguous>(input);
            case 8: return submit_project<offset,groups,parity,8,contiguous>(input);
            default: throw std::runtime_error("Invalid projection tile count");
        }
    }
#endif
    template<U offset, U groups, bool parity=false> void project(const float *input=nullptr) {
        auto src = out;
        if constexpr (offset!=0) {
            if (input && input!=src) throw std::runtime_error("Only QKV may read an external RMS vector");
        }
        if (!input) input = src;
#ifdef SMOL_PROJECT43
#ifdef SMOL_PROMPT45
        if constexpr (offset==72) {
            switch (down_chunks) {
                case 1: break;
                case 2: return submit_project<offset,groups,parity,4,true,2>(input);
                case 8: return submit_project<offset,groups,parity,4,true,8>(input);
                case 16: return submit_project<offset,groups,parity,4,true,16>(input);
                default: throw std::runtime_error("Invalid down projection split");
            }
        }
#endif
        if (ordered) return dispatch_project<offset,groups,parity,true>(input);
        return dispatch_project<offset,groups,parity,false>(input);
#else
        auto w = weights;
        auto plan = jobs+81*layer+offset;
        queue.parallel_for(sycl::nd_range<1>{groups*64,32}, [=](Item id) {
            U group = U(id.get_group_linear_id());
            Job job = plan[group/2];
            job.height = parity ? 1536 : 576;
            if constexpr(offset==0) job.pairs = group < 18 ? 288 : 96;
            else job.pairs = offset==24 ? 768 : 288;
            Column col = column(job,group,U(id.get_local_linear_id()));
            src[col.output] = scalar<tiles,parity>(job,col,w,input,[](float a,U bits,float acc) {
                return sycl::fma(a,sycl::bit_cast<float>(bits),acc);
            });
        });
#endif
    }

    template<U stage> void normalization(U mode) {
        constexpr U dst = stage==0 ? norm : stage==1 ? post : next;
        auto gamma = scales+(3*layer+stage)*576;
        auto data = out;
        auto a = stage==2 ? out+residual : x;
        auto b = stage==2 ? out+down : out+o;
        queue.submit([&](sycl::handler &h) {
            Local<float> tmp(256,h);
            h.parallel_for(sycl::nd_range<1>{256,256},[=](Item id) {
                float sum = sum_squares(id,tmp,mode,[=](U i) {
                    float t = a[i];
                    if constexpr(stage!=0) t += b[i];
                    return t;
                });
                float inv = norm_factor(sum,mode);
                for (U i=U(id.get_local_linear_id());i<576;i+=256) {
                    float t = a[i];
                    if constexpr(stage!=0) {
                        t += b[i];
                        data[(stage==1 ? residual : hidden)+i] = t;
                    }
                    data[dst+i] = scale(t,inv,gamma[i],mode);
                }
            });
        });
    }

    void rotate(U n, U pitch) {
        auto data = out;
        auto rot = rope;
        queue.parallel_for(sycl::range<1>{12*32}, [=](sycl::id<1> id) {
            U h = U(id[0])/32, lane = U(id[0])%32;
            U i = h*64+lane;
            float a = data[q+i], b = data[q+i+32];
            float cosine = rot[lane], sine = rot[lane+32];
            float lo = sycl::fma(a,cosine,(-b)*sine);
            float hi = sycl::fma(b,cosine,a*sine);
            data[qr+i] = lo;
            data[qr+i+32] = hi;
            if (h>=9) {
                U j = cache + ((h-9)*pitch+n-1)*64 + lane;
                U z = v + i-576;
                data[j] = lo;
                data[j+32] = hi;
                data[j+192*pitch] = data[z];
                data[j+192*pitch+32] = data[z+32];
            }
        });
    }

    void tail(const U *modes) {
        project<15,9>();
        normalization<1>(modes[1]);
        project<24,48>();
        auto data = out;
        queue.parallel_for(sycl::range<1>{1536}, [=](sycl::id<1> id) {
            U i = U(id[0]);
            float g = data[gate+i];
            float s = 1.f/(1.f+sycl::native::exp2((-g)*log2e));
            float t = g*s;
            data[sig+i] = s;
            data[silu+i] = t;
            data[prod+i] = t*data[up+i];
        });
        project<72,9,true>();
        normalization<2>(modes[2]);
    }

    void decode(U n, const U *modes, U pitch) {
        project<0,15>();
        rotate(n,pitch);
        scores(queue,out+qr,out+cache,n,modes[3],1,raw,pitch);
        softmax<false>(queue,raw,n,modes[4],modes[5],modes[6],response);
#ifdef SMOL_WEIGHTED41_PROFILE
        if (record_values) values_trace.push_back(parallel_values
            ? weighted41::parallel(queue,response,out+cache+192*pitch,n,out+att,pitch)
            : serial_values(queue,response,out+cache+192*pitch,n,out+att,pitch));
        else
#endif
#ifdef SMOL_WEIGHTED41
        if (parallel_values) weighted41::parallel(queue,response,out+cache+192*pitch,n,out+att,pitch);
        else
#endif
            combine<false>(queue,response,out+cache+192*pitch,n,modes[7],out+att,pitch);
        tail(modes);
    }

    void layers(U n, U pitch, U mode) {
        const U modes[] = {mode,mode,mode,42,0,8,0,54};
        const U stride = cache + 384*pitch;
        auto base = out, embedding = x;
        for (layer=0; layer<depth; ++layer) {
            out = base+layer*stride;
            if (layer==0) normalization<0>(modes[0]);
            else {
                auto previous = out-stride;
                x = previous+hidden;
                queue.memcpy(out+norm,previous+next,576*4);
            }
            decode(n,modes,pitch);
        }
        out=base;
        x=embedding;
        layer=0;
    }

    // Compact host history, fixed device pitch. Positions past the
    // active length are never exposed.
    void start(const float *past, size_t count) {
        if (!ready || depth!=30 || (count && !past) || count%(30*384) || count>=30*384*limit)
            throw std::runtime_error("Invalid initial KV, expected 0..256 positions");
        U n=U(count/(30*384));
        if (n) {
            for (U i=0; i<depth; ++i)
                for (U h=0; h<6; ++h)
                    queue.memcpy(out+i*maxout+cache+h*limit*64,past+(6*i+h)*n*64,n*64*4);
            queue.wait_and_throw();
        }
        current=n;
        prefill_length=0;
    }

    void read(float *dst, size_t count) {
        if (!ready || depth!=30 || current>limit || (count && !dst) || count!=30*384*current)
            throw std::runtime_error("Incorrect active KV extent or missing kv_start");
        if (!count) return;
        for (U i=0; i<depth; ++i)
            for (U h=0; h<6; ++h)
                queue.memcpy(dst+(6*i+h)*current*64,out+i*maxout+cache+h*limit*64,current*64*4);
        queue.wait_and_throw();
    }

};

thread_local char error[1024]{};
template<class F> int attempt(Bridge *b,F fn) noexcept {
    try { fn(); return 1; }
    catch (const std::exception &e) { std::snprintf(error,sizeof(error),"%s",e.what()); }
    catch (...) { std::snprintf(error,sizeof(error),"Unknown SYCL error"); }
    // Complete pending host transfers on failure before releasing Python arrays.
    if (b) {
        b->ready = false;  // Out and x may have advanced to a later layer.
        try { b->queue.wait(); } catch (...) {}
    }
    return 0;
}
} // namespace

#define API extern "C" __declspec(dllexport)
API const char *smol_error() { return error; }
API Bridge *smol_create() {
    Bridge *p=nullptr;
    attempt(nullptr,[&]() { p=new Bridge(); });
    return p;
}
API void smol_destroy(Bridge *p) {
#ifdef SMOL_UNIFIED_OWNER
    if (p && p->attached) {
        p->closing = true;
        p->ready = false;
        return;
    }
#endif
    delete p;
}
API const char *smol_device(Bridge *p) { return p ? p->name.c_str() : nullptr; }
API int kv_start(Bridge *p,const float *past,size_t count) {
    return p && attempt(p,[&]() { p->start(past,count); });
}
API int kv_read(Bridge *p,float *dst,size_t count) {
    return p && attempt(p,[&]() { p->read(dst,count); });
}

// Read one layer for bounded-memory verification. Same order as kv_read.
API int kv_read_layer(Bridge *p, size_t i, float *dst, size_t count) {
    return p && attempt(p,[&]() {
        const U n = p->current;
        if (!p->ready || !p->attached || p->closing || i>=p->depth ||
            n==0 || n>limit || !dst || count!=6*n*64)
            throw std::runtime_error("Expected one active KV layer");
        for (U h=0; h<6; ++h)
            p->queue.memcpy(dst+h*n*64,p->out+i*maxout+cache+h*limit*64,n*64*sizeof(float));
        p->queue.wait_and_throw();
    });
}
