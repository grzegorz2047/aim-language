// Native CPU lowering of AIM IQ1: no model loader or graph from libllama.
// Linux x86-64, fixed Qwen2.5 32B IQ1_M ABI, ggml 46974534e2.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>
#include <filesystem>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__BMI2__) && defined(__F16C__) && defined(__FMA__) && !defined(AIM_PORTABLE)
#include "qwen2_iq_vnni.h"
#else
namespace aim_iq {
struct Queue {};
static ggml_tensor *project(ggml_context *c,ggml_tensor *w,ggml_tensor *x,Queue &) {
    return ggml_mul_mat(c,w,x);
}
}
#endif

namespace {
using T = ggml_tensor *;
using Clock = std::chrono::steady_clock;
constexpr int capacity=256, vocab=152064, layers=64, dim=5120, inner=27648, kv=1024, hd=128;
constexpr size_t nbytes=7932161440ULL;
constexpr const char *sha="f844733912ba8e3f70f5ad3e95e913f6e65c4803c66578a4adab487ec8e7e334";
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559 && sizeof(size_t)==8);
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Mapping {
    char *data=nullptr;
    void open_file(const std::filesystem::path &path) {
        const int fd=open(path.c_str(), O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
        check(fd>=0, "cannot open weights");
        struct stat st{};
        if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size!=off_t(nbytes)) {
            close(fd); throw std::runtime_error("wrong weight file size or type");
        }
        void *ptr=mmap(nullptr,nbytes,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        check(ptr!=MAP_FAILED,"mmap failed");
        data=static_cast<char*>(ptr);
    }
    ~Mapping() { if (data) munmap(data,nbytes); }
};
using Context=std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer=std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
// Keep the full 256-column flash-attention layout. A partially masked tile
// may read future columns, so their contents must be defined and zero.
// Anonymous zero pages satisfy that contract without writing unused rows.
struct CachePages {
    static constexpr size_t bytes=2ULL*layers*capacity*kv*sizeof(ggml_fp16_t);
    void *base=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    CachePages() { check(base!=MAP_FAILED,"KV mmap failed"); }
    CachePages(const CachePages &)=delete;
    CachePages &operator=(const CachePages &)=delete;
    ~CachePages() { munmap(base,bytes); }
};
struct Block {
    T bk,k,anorm,o,bq,q,bv,v,down,gate,fnorm,up,keys,values;
};
struct Weights {
    Mapping file;
    Context tensors{ggml_init({(12*layers+3)*ggml_tensor_overhead(),nullptr,true}),ggml_free};
    Buffer mapped{nullptr,ggml_backend_buffer_free};
    Context cache{ggml_init({2*layers*ggml_tensor_overhead(),nullptr,true}),ggml_free};
    CachePages pages;
    Buffer memory{nullptr,ggml_backend_buffer_free};
    T head,norm,emb;
    Block blocks[layers];
    Weights(const std::filesystem::path &path,int active) {
        check(active>=1 && active<=capacity,"invalid cache length");
        check(tensors && cache,"metadata allocation");
        std::ifstream plan(path);
        std::string magic,name,hash;
        size_t bytes; int vsize;
        check((plan>>magic>>name>>bytes>>hash>>vsize) && magic=="AIMIQ1" && bytes==nbytes
            && vsize==vocab && hash==sha && name.find_first_not_of(
               "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-._")==std::string::npos
            && name!="." && name!="..", "bad AIM IQ header");
        file.open_file(path.parent_path()/name);
        mapped.reset(ggml_backend_cpu_buffer_from_ptr(file.data,nbytes));
        check(mapped!=nullptr,"mmap buffer");
        ggml_backend_buffer_set_usage(mapped.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        size_t offset=5979552;
        auto get=[&](const std::string &key, ggml_type type, int in, int out=1) {
            size_t pos,size; int x,y,code;
            std::string field,digest;
            check((plan>>field>>code>>x>>y>>pos>>size>>digest) && field==key && type==code
                && x==in && y==out && pos==offset && pos<nbytes && size<=nbytes-pos
                && digest.size()==64 && digest.find_first_not_of("0123456789abcdef")==std::string::npos,
                "unexpected tensor, type, shape, offset or digest in plan");
            T t=ggml_new_tensor_2d(tensors.get(),type,x,y);
            check(size==ggml_nbytes(t),"invalid length");
            check(ggml_backend_tensor_alloc(mapped.get(),t,file.data+pos)==GGML_STATUS_SUCCESS,"binding failed");
            offset+=size;
            return t;
        };
        head=get("output.weight",GGML_TYPE_Q5_K,dim,vocab);
        norm=get("output_norm.weight",GGML_TYPE_F32,dim);
        emb=get("token_embd.weight",GGML_TYPE_Q2_K,dim,vocab);
        for (int i=0;i<layers;i++) {
            Block &b=blocks[i];
            std::string p="blk."+std::to_string(i)+".";
            b.bk=get(p+"attn_k.bias",GGML_TYPE_F32,kv);
            b.k=get(p+"attn_k.weight",GGML_TYPE_IQ1_M,dim,kv);
            b.anorm=get(p+"attn_norm.weight",GGML_TYPE_F32,dim);
            b.o=get(p+"attn_output.weight",GGML_TYPE_IQ2_XXS,dim,dim);
            b.bq=get(p+"attn_q.bias",GGML_TYPE_F32,dim);
            b.q=get(p+"attn_q.weight",GGML_TYPE_IQ1_M,dim,dim);
            b.bv=get(p+"attn_v.bias",GGML_TYPE_F32,kv);
            b.v=get(p+"attn_v.weight",GGML_TYPE_Q4_K,dim,kv);
            b.down=get(p+"ffn_down.weight",i<8?GGML_TYPE_Q2_K:GGML_TYPE_IQ1_M,inner,dim);
            b.gate=get(p+"ffn_gate.weight",GGML_TYPE_IQ1_M,dim,inner);
            b.fnorm=get(p+"ffn_norm.weight",GGML_TYPE_F32,dim);
            b.up=get(p+"ffn_up.weight",GGML_TYPE_IQ1_M,dim,inner);
            b.keys=ggml_new_tensor_2d(cache.get(),GGML_TYPE_F16,kv,capacity);
            b.values=ggml_new_tensor_2d(cache.get(),GGML_TYPE_F16,kv,capacity);
        }
        plan>>std::ws;
        check(plan.eof() && offset==nbytes, "trailing plan/data");
#ifdef MADV_POPULATE_READ
        // Pre-fault the two dense spans during startup, as in the CPU
        // reference. Token embeddings are demand-loaded one row at a time.
        const auto page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const auto head_end=static_cast<char*>(emb->data)-file.data;
        const auto body_start=static_cast<char*>(blocks[0].bk->data)-file.data;
        if (page>0 && page<=65536) {
            const size_t start=size_t(body_start)/page*page;
            // The tokenized runner never consumes the GGUF metadata prefix.
            const auto begin=static_cast<char*>(head->data)-file.data;
            const size_t page_begin=size_t(begin)/page*page;
            madvise(file.data+page_begin,size_t(head_end)-page_begin,MADV_POPULATE_READ);
            madvise(file.data+start,nbytes-start,MADV_POPULATE_READ);
        }
#endif
        // Avoid faulting in a 2 MiB huge page for each small active prefix.
#ifdef MADV_NOHUGEPAGE
        if (active<capacity) madvise(pages.base,pages.bytes,MADV_NOHUGEPAGE);
#endif
        memory.reset(ggml_backend_cpu_buffer_from_ptr(pages.base,pages.bytes));
        check(memory!=nullptr,"cache allocation");
        auto cursor=ggml_tallocr_new(memory.get());
        for (auto &b : blocks) {
            for (T cache_tensor : {b.keys,b.values}) {
                check(ggml_tallocr_alloc(&cursor,cache_tensor)==GGML_STATUS_SUCCESS,"KV allocation");
                // Pre-fault the rows needed by this invocation before timing.
                std::memset(cache_tensor->data,0,active*cache_tensor->nb[1]);
            }
        }
    }
};
struct Executor {
    static constexpr size_t nodes=4096; // < 48 operations per layer + inputs and head
    Context arena{ggml_init({ggml_graph_overhead_custom(nodes,false)+nodes*ggml_tensor_overhead(),
                             nullptr,true}),ggml_free};
    std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> alloc;
    ggml_cgraph *graph;
    ggml_cplan plan;
    T ids,pos,index,mask,output;
    aim_iq::Queue queue;
    int count;
    Executor(const Weights &w,int n,ggml_gallocr_t parent=nullptr) :
        alloc(parent?ggml_gallocr_new_child(parent):ggml_gallocr_new(ggml_backend_cpu_buffer_type()),
              ggml_gallocr_free),count(n) {
        auto c=arena.get();
        check(c && alloc,"graph allocation");
        graph=ggml_new_graph_custom(c,nodes,false);
        auto input=[&](ggml_type type) {
            auto t=ggml_new_tensor_1d(c,type,n);
            ggml_set_input(t); return t;
        };
        ids=input(GGML_TYPE_I32);
        pos=input(GGML_TYPE_I32);
        index=input(GGML_TYPE_I64);
        mask=ggml_new_tensor_2d(c,GGML_TYPE_F16,capacity,n);
        ggml_set_input(mask);
        auto project=[&](T w,T x) {return aim_iq::project(c,w,x,queue);};
        T h=ggml_get_rows(c,w.emb,ids);
        auto norm=[&](T x,T gain) {return ggml_mul(c,ggml_rms_norm(c,x,1e-6f),gain);};
        auto rope=[&](T x,int heads) {
            return ggml_rope_ext(c,ggml_reshape_3d(c,x,hd,heads,n),pos,nullptr,hd,GGML_ROPE_TYPE_NEOX,
                                 32768,1000000.f,1.f,0.f,1.f,32.f,1.f);
        };
        auto store=[&](T x,T dest) {
            T write=ggml_set_rows(c,dest,ggml_reshape_2d(c,x,kv,n),index);
            ggml_build_forward_expand(graph,write);
            return ggml_permute(c,ggml_reshape_3d(c,write,hd,kv/hd,capacity),0,2,1,3);
        };
        for (int i=0;i<layers;i++) {
            const Block &b=w.blocks[i];
            T ln=norm(h,b.anorm);
            auto proj=[&](T weight,T bias) {return ggml_add(c,project(weight,ln),bias);};
            T q=rope(proj(b.q,b.bq),dim/hd);
            T k=rope(proj(b.k,b.bk),kv/hd);
            T v=proj(b.v,b.bv);
            ggml_build_forward_expand(graph,q);
            ggml_build_forward_expand(graph,v);
            ggml_build_forward_expand(graph,k);
            T keys=store(k,b.keys);
            T values=store(v,b.values);
            T attn=ggml_flash_attn_ext(c,ggml_permute(c,q,0,2,1,3),keys,values,mask,
                                      1.f/std::sqrt(float(hd)),0.f,0.f);
            ggml_prec_set_acc(attn,GGML_PREC_F32);
            T mix=project(b.o,ggml_reshape_2d(c,attn,dim,n));
            if (i==layers-1 && n>1) {
                // Last FFN and classifier use only the last position.
                mix=ggml_view_1d(c,mix,dim,(n-1)*mix->nb[1]);
                h=ggml_view_1d(c,h,dim,(n-1)*h->nb[1]);
            }
            h=ggml_add(c,mix,h);
            T z=norm(h,b.fnorm);
            auto ffn=[&](T input) {
                T gated=ggml_swiglu_split(c,project(b.gate,input),project(b.up,input));
                return project(b.down,gated);
            };
            T result;
#if defined(AIM_IQ_SPLIT)
            // Opt-in experiment. Each half still uses the same tiled math.
            // Keep the entire attention operation and causal KV layout intact.
            if (z->ne[1]>=160) {
                const int left=((int(z->ne[1])+31)/32)*16;
                T part1=ffn(ggml_view_2d(c,z,dim,left,z->nb[1],0));
                T part2=ffn(ggml_view_2d(c,z,dim,z->ne[1]-left,z->nb[1],left*z->nb[1]));
                result=ggml_concat(c,part1,part2,1);
            } else
#endif
            {
                result=ffn(z);
            }
            h=ggml_add(c,result,h);
        }
        output=project(w.head,norm(h,w.norm));
        ggml_set_output(output);
        ggml_build_forward_expand(graph,output);
        check(ggml_gallocr_reserve(alloc.get(),graph),"graph reserve failed");
    }
    void bind(int threads,ggml_threadpool_t pool) {
        check(ggml_gallocr_alloc_graph(alloc.get(),graph),"graph allocation failed");
        plan=ggml_graph_plan(graph,threads,pool);
    }
    const float* compute(const int32_t *tokens,int start) {
        auto m=static_cast<uint16_t*>(mask->data);
        for (int i=0;i<count;i++) {
            static_cast<int32_t*>(ids->data)[i]=tokens[i];
            static_cast<int32_t*>(pos->data)[i]=start+i;
            static_cast<int64_t*>(index->data)[i]=start+i;
            for (int j=0;j<capacity;j++) m[i*capacity+j]=j<=start+i ? 0 : 0xfc00;
        }
        check(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"compute failure");
        return static_cast<const float*>(output->data);
    }
};
int number(const std::string &text, int low, int high) {
    int value = 0;
    const auto end = text.data() + text.size();
    const auto r = std::from_chars(text.data(), end, value);
    if (r.ec != std::errc{} || r.ptr != end || value < low || value > high)
        throw std::runtime_error("Invalid token ID, thread count or step count");
    return value;
}

std::vector<int32_t> prompt(const char *path, int steps) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open prompt file");
    std::vector<int32_t> tokens;
    std::string word;
    while (input >> word) {
        if (static_cast<int>(tokens.size()) >= capacity - steps)
            throw std::runtime_error("Prompt length plus decode steps exceeds 256");
        tokens.push_back(number(word, 0, std::numeric_limits<int32_t>::max()));
    }
    if (!input.eof() || input.bad() || tokens.empty())
        throw std::runtime_error("Unreadable or empty prompt");
    return tokens;
}

uint64_t read_bytes() {
    // Process-wide Linux I/O accounting, not the logical size of mapped data.
    std::ifstream io("/proc/self/io");
    std::string field;
    uint64_t value;
    while (io >> field >> value)
        if (field == "read_bytes:") return value;
    throw std::runtime_error("Cannot read read_bytes from /proc/self/io");
}

void run(char **argv) {
    const int threads = number(argv[3], 1, GGML_MAX_N_THREADS);
    const int steps = number(argv[4], 0, capacity - 1);
    const auto tokens = prompt(argv[2], steps);
    const int length = static_cast<int>(tokens.size());
    const auto start = Clock::now();
    for (int t: tokens) check(t<vocab, "ID outside vocabulary");
    ggml_cpu_init();
    Weights weights(argv[1],length+steps);
    auto cfg=ggml_threadpool_params_default(threads);
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool{
        ggml_threadpool_new(&cfg),ggml_threadpool_free};
    check(pool!=nullptr,"threadpool allocation failed");
    // Both graphs run synchronously. Reserve the shared activation buffer for
    // both shapes before binding either graph, since growth invalidates views.
    Executor prefill(weights,length);
    std::unique_ptr<Executor> decode;
    if (steps && length>1) decode=std::make_unique<Executor>(weights,1,prefill.alloc.get());
    prefill.bind(threads,pool.get());
    if (decode) decode->bind(threads,pool.get());
    check(ggml_gallocr_can_reuse(prefill.alloc.get()),"shared graph allocation invalidated");
    std::vector<uint8_t> work(std::max(prefill.plan.work_size,decode?decode->plan.work_size:0));
    prefill.plan.work_data=work.data();
    if (decode) decode->plan.work_data=work.data();
    const double load_s = std::chrono::duration<double>(Clock::now() - start).count();

    using File = std::unique_ptr<std::FILE, int (*)(std::FILE *)>;
    File output(std::fopen(argv[5], "wbx"), std::fclose);
    if (!output) throw std::runtime_error("Cannot create new logits file");
    std::vector<int32_t> ids;
    ids.reserve(steps + 1);
    double prefill_s = 0, decode_s = 0;
    for (int step = 0; step <= steps; ++step) {
        auto &graph=(step && decode)?*decode:prefill;
        auto input=step ? &ids.back() : tokens.data();
        const auto t=Clock::now();
        auto row=graph.compute(input,step ? length+step-1 : 0);
        const double seconds=std::chrono::duration<double>(Clock::now()-t).count();
        if (step==0) prefill_s=seconds;
        else decode_s+=seconds;
        int best = 0;
        for (int j = 0; j < vocab; ++j) {
            if (!std::isfinite(row[j])) throw std::runtime_error("Non-finite logit");
            if (row[j] > row[best]) best = j;
        }
        ids.push_back(best);
        const auto size = static_cast<size_t>(vocab);
        if (std::fwrite(row, sizeof(float), size, output.get()) != size)
            throw std::runtime_error("Short logits write");
    }
    if (std::fclose(output.release()) != 0) throw std::runtime_error("Could not close logits file");
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
    const auto io = read_bytes();
    std::cout << std::setprecision(12) << "{\"ids\":[";
    for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
    std::cout << "],\"load_s\":" << load_s << ",\"prefill_s\":" << prefill_s
              << ",\"decode_s\":" << decode_s << ",\"peak_kib\":" << usage.ru_maxrss
              << ",\"read_bytes\":" << io << ",\"n_prompt\":" << length
              << ",\"steps\":" << steps << ",\"vocab\":" << vocab << "}\n";
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 6)
            throw std::runtime_error("Usage: aim32 model.plan prompt.txt threads steps new-logits.f32");
        run(argv);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "AIM IQ CPU: " << error.what() << '\n';
        return 1;
    }
}
