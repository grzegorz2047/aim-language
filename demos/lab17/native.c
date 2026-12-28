/* Jednowątkowa referencja z jedną granicą Node-API na całą partię. */
#include <node_api.h>
#include <stdint.h>
#include <stddef.h>

enum { SIZE = 96, STARTS = 93 };
enum { DIRECT, PROFILE, INDEX };

static inline uint32_t minimum(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

static inline uint32_t penalty(uint32_t x) {
    return x + (((x + 1u) >> 8u) << 10u);
}

static inline uint32_t key(const uint8_t *d, uint32_t i) {
    uint32_t sum = penalty(d[i]) + penalty(d[i+1]) + penalty(d[i+2]) + penalty(d[i+3]);
    return (sum << 7u) + i;
}

static inline uint32_t best_direct(const uint8_t *d, unsigned lo, unsigned hi) {
    uint32_t best = UINT32_MAX;
    for (unsigned i = lo; i <= hi; ++i) best = minimum(best, key(d, i));
    return best;
}

static inline uint32_t best_profile(const uint32_t *p, unsigned lo, unsigned hi) {
    uint32_t best = UINT32_MAX;
    for (unsigned i = lo; i <= hi; ++i) best = minimum(best, p[i]);
    return best;
}

static void batch(const uint8_t *restrict input, uint32_t *restrict out,
                  size_t rows, uint32_t q, unsigned method) {
    uint32_t table[7][SIZE];
    for (size_t r=0; r<rows; ++r) {
        const uint8_t *d = input + r*(SIZE + 2u*(size_t)q);
        if (method != DIRECT) {
            for (unsigned i=0; i<STARTS; ++i) table[0][i]=key(d,i);
            if (method == INDEX) {
                for (unsigned k=1; k<7; ++k) {
                    unsigned half = 1u << (k-1);
                    for (unsigned i=0; i<=STARTS-2*half; ++i)
                        table[k][i]=minimum(table[k-1][i], table[k-1][i+half]);
                }
            }
        }
        for (size_t j=0; j<q; ++j) {
            unsigned lo = d[SIZE+2*j];
            unsigned hi = minimum(d[SIZE+2*j+1], STARTS-1);
            uint32_t best = UINT32_MAX;
            if (lo <= hi) {
                if (method == DIRECT) best = best_direct(d,lo,hi);
                else if (method == PROFILE) best = best_profile(table[0],lo,hi);
                else {
                    unsigned k = 31u - (unsigned)__builtin_clz(hi-lo+1u);
                    best = minimum(table[k][lo], table[k][hi+1-(1u<<k)]);
                }
            }
            out[r*q+j] = best < 131072u ? best : UINT32_MAX;
        }
    }
}

static napi_value run(napi_env env, napi_callback_info info) {
    size_t argc=4, xlen, ylen;
    napi_value args[4], undefined;
    napi_typedarray_type xt, yt;
    uint32_t q, method;
    void *x, *y;
    if (napi_get_cb_info(env,info,&argc,args,NULL,NULL)!=napi_ok || argc!=4 ||
        napi_get_typedarray_info(env,args[0],&xt,&xlen,&x,NULL,NULL)!=napi_ok ||
        napi_get_typedarray_info(env,args[1],&yt,&ylen,&y,NULL,NULL)!=napi_ok ||
        napi_get_value_uint32(env,args[2],&q)!=napi_ok ||
        napi_get_value_uint32(env,args[3],&method)!=napi_ok ||
        xt!=napi_uint8_array || yt!=napi_uint32_array || q==0 || q>65536 || method>INDEX ||
        !x || !y || xlen%(SIZE+2*q)!=0 || xlen/(SIZE+2*q)!=ylen/q || ylen%q!=0 ||
        ((uintptr_t)x < (uintptr_t)y + ylen*4 && (uintptr_t)y < (uintptr_t)x+xlen)) {
        napi_throw_type_error(env,NULL,"Oczekiwano rozłącznych tablic Uint8Array i Uint32Array, Q i metody.");
        return NULL;
    }
    /* Stała metody w miejscu wywołania pozwala na specjalizację każdej ścieżki. */
    size_t rows = ylen/q;
    if (method==DIRECT) batch(x,y,rows,q,DIRECT);
    else if (method==PROFILE) batch(x,y,rows,q,PROFILE);
    else batch(x,y,rows,q,INDEX);
    napi_get_undefined(env,&undefined);
    return undefined;
}

static napi_value init(napi_env env, napi_value exports) {
    napi_value fn;
    if (napi_create_function(env,"run",NAPI_AUTO_LENGTH,run,NULL,&fn)!=napi_ok ||
        napi_set_named_property(env,exports,"run",fn)!=napi_ok) return NULL;
    return exports;
}

NAPI_MODULE(lab17,init)
