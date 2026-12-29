/* Synthetic graph only. Build like engine.c, replacing filenames with engine_check.c and engine_check.dll */
#include "engine.c"
API int synthetic(const char *dir, observer fn, float *results) {
    initialize(dir);
    watch = fn;
    failed = false;
    struct ggml_init_params p = { 8 << 20, NULL, true };
    struct ggml_context *g = ggml_init(p);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    ggml_backend_sched_t sch = ggml_backend_sched_new(&cpu, NULL, 1, 128, false, false);
    ggml_backend_sched_set_eval_callback(sch, eval_node, NULL);
    struct ggml_tensor *rows = ggml_new_tensor_2d(g, GGML_TYPE_F32, 1024, 8);
    struct ggml_tensor *exps = ggml_new_tensor_3d(g, GGML_TYPE_F32, 1024, 2, 8);
    struct ggml_tensor *router = ggml_new_tensor_2d(g, GGML_TYPE_F32, 8, 2);
    ggml_set_name(rows,"test_embd.weight");
    ggml_set_name(exps,"test_exps.weight");
    ggml_set_name(router,"test_router");
    ggml_set_input(rows); ggml_set_input(exps); ggml_set_input(router);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, cpu);
    struct ggml_tensor *ids = ggml_argsort_top_k(g, router, 2);
    struct ggml_tensor *ids1 = ggml_reshape_1d(g, ggml_cont(g, ids), 4);
    struct ggml_tensor *r = ggml_get_rows(g, rows, ids1);
    struct ggml_tensor *out = ggml_mul_mat_id(g, exps, ggml_reshape_3d(g, r, 1024, 2, 2), ids);
    ggml_set_name(out,"test_result");
    ggml_set_output(out);
    struct ggml_cgraph *cg = ggml_new_graph_custom(g, 128, false);
    ggml_build_forward_expand(cg, out);
    float scores[16] = {0, 1, 7, 2, 3, 4, 5, 6, 8, 4, 7, 2, 3, 5, 1, 6};
    ggml_backend_tensor_set(router,scores,0,sizeof(scores));
    memset(rows->data,0,ggml_nbytes(rows));
    memset(exps->data,0,ggml_nbytes(exps));
    int status = ggml_backend_sched_graph_compute(sch,cg);
    restore();
    watch = NULL;
    if (failed) status = -5;
    if (status == 0) ggml_backend_tensor_get(out,results,0,8*sizeof(float));
    ggml_backend_sched_free(sch);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(cpu);
    ggml_free(g);
    return status;
}
