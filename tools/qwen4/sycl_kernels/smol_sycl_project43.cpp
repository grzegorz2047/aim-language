// Projection layout and batch selection.
#include "smol_sycl_project43.h"
#define SMOL_PROJECT43
#ifdef SMOL_PROJECT43_TRACE
#define SMOL_WEIGHTED41_PROFILE
#endif
#include "smol_sycl_weighted41.cpp"

API int project_configure(Unified *p,U batch,U ordered) {
    return p && attempt(&p->body,[&]() {
        auto &b = p->body;
        if (!b.ready || b.depth!=30 || (batch!=1 && batch!=2 && batch!=4 && batch!=8) || ordered>1)
            throw std::runtime_error("Invalid projection configuration");
#ifdef SMOL_PROJECT43_TRACE
        b.project_events.clear();
#endif
        if (b.ordered != bool(ordered)) {
            auto weights=b.weights;
            auto plan=b.jobs;
            b.queue.submit([&](sycl::handler &h) {
                // One active group per matrix. Stage only the descriptors,
                // bounded by 576*1536/512 words for these 210 projections.
                Local<U> scratch(1728,h);
                h.parallel_for(sycl::nd_range<1>{81*30*64,64},[=](Item id) {
                    Job job=plan[id.get_group_linear_id()];
                    if (job.col) return;
                    auto matrix=weights+job.base;
                    U rows8=job.height/8, groups=job.pairs/32;
                    U lane=U(id.get_local_linear_id());
                    for (U i=lane; i<rows8*groups; i+=64) {
                        U j=project43::ordered_index(i,rows8,groups);
                        scratch[i]=matrix[ordered ? i : j];
                    }
                    barrier(id);
                    for (U i=lane; i<rows8*groups; i+=64) {
                        U j=project43::ordered_index(i,rows8,groups);
                        matrix[ordered ? j : i]=scratch[i];
                    }
                });
            }).wait_and_throw();
            b.ordered=bool(ordered);
        }
        b.tile_batch=batch;
    });
}
