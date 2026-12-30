// Decode one token. A single caller owns each bridge.
#define SMOL_PROMPT45
#include "smol_sycl_project43.cpp"
#undef SMOL_PROMPT45

// Configure 4x1 once, then use kv_start (zero elements for an empty prefix).
// The caller passes the same chunk count for every position of the prompt,
// chosen from its full length. Decode can independently select its own count.
API int prompt_step(Unified *p,U token,float *scores,size_t count,U chunks) {
    return p && attempt(&p->body,[&]() {
        auto &b=p->body;
        if (!b.ready || !b.attached || b.closing || b.depth!=30 || b.current>=limit)
            throw std::runtime_error("Missing or full prompt state");
        if (b.tile_batch!=4 || !b.ordered || (chunks!=1 && chunks!=2 && chunks!=8 && chunks!=16))
            throw std::runtime_error("Expected project_configure(4,1) and 1, 2, 8 or 16 chunks");
        struct Restore {
            Bridge &b;
            bool parallel;
            U chunks;
            ~Restore() {
                b.parallel_values=parallel;
                b.down_chunks=chunks;
            }
        } restore{b,b.parallel_values,b.down_chunks};
        b.parallel_values=true;
        b.down_chunks=chunks;
        // step checks token, output and size, waits for all 49,152 logits,
        // and advances current once. attempt poisons the bridge on failure.
        p->step(token,scores,count);
    });
}
