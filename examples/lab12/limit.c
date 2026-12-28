/* Maximum feasible duration in [1,255] of a chosen job on two workers.
   Row: n, 24 durations (including original), deadline low/high, index.
   Output 0 means no feasible duration. Invalid rows also return 0. */
#include <stdint.h>
#include <stddef.h>

enum { WIDTH=28, WORDS=(23*255+64)/64 };

static unsigned gcd_u(unsigned a,unsigned b) {
    while (b) {unsigned t=a%b; a=b; b=t;}
    return a;
}

/* Largest reachable sum <= cap. Each original duration is used at most once.
   Avoid scanning trailing zero words and stop at first perfect hit. */
static inline unsigned best(const uint8_t *v,unsigned n,unsigned cap) {
    if (cap<64) {
        uint64_t bits=1,limit=UINT64_MAX>>(63-cap);
        for (unsigned j=0;j<n;j++)
            if (v[j]<=cap) bits|=bits<<v[j];
        return 63u-(unsigned)__builtin_clzll(bits&limit);
    }
    uint64_t bits[WORDS];
    const unsigned last=cap>>6;
    for (unsigned k=1;k<=last;k++) bits[k]=0;
    bits[0]=1;
    unsigned top=0;
    for (unsigned j=0;j<n;j++) {
        unsigned t=v[j];
        if (t>cap) continue;
        top+=t;
        if (top>cap) top=cap;
        const unsigned delta=t>>6, shift=t&63;
        unsigned i=top>>6;
        if (!shift) {
            for (;i>=delta;i--) bits[i]|=bits[i-delta];
        } else {
            for (;i>delta;i--)
                bits[i]|=(bits[i-delta]<<shift)|(bits[i-delta-1]>>(64-shift));
            bits[delta]|=bits[0]<<shift;
        }
        if (bits[last]&(UINT64_C(1)<<(cap&63))) return cap;
    }
    bits[last]&=UINT64_MAX>>(63-(cap&63));
    unsigned k=last;
    while (!bits[k]) --k;
    return k*64+63u-(unsigned)__builtin_clzll(bits[k]);
}

static inline uint8_t query(const uint8_t *row,int mode) {
    const unsigned n=row[0],slot=row[27],d=row[25]+256u*row[26];
    if (n>24 || slot>=n || !d || d==65535) return 0;
    uint8_t v[24];
    unsigned count=0,total=0,max=0;
    for (unsigned i=0;i<24;i++) {
        unsigned t=row[1+i];
        if (i>=n) { if (t) return 0; continue; }
        if (!t) return 0;
        if (i==slot) continue;
        total+=t;
        if (t>max) max=t;
        v[count++]=(uint8_t)t;
    }
    unsigned ceiling=d>255?255:d;
    if (mode==0) {
        /* Same monotone search as the web app, with an exact feasibility test. */
        unsigned lo=0,hi=ceiling;
        while (lo<hi) {
            unsigned mid=(lo+hi+1)/2;
            if (max<=d && total+mid<=2*d &&
                (total<=d || best(v,count,d)+d>=total+mid)) lo=mid;
            else hi=mid-1;
        }
        return (uint8_t)lo;
    }
    if (max>d || total>=2*d) return 0;
    if (total<=d) return (uint8_t)ceiling;
    /* Here d < total <= 23*255. Optionally shrink to the common unit. */
    unsigned unit=1;
    if (mode==2) {
        unit=v[0];
        for (unsigned i=1;i<count && unit>1;i++) unit=gcd_u(unit,v[i]);
        if (unit>1) for (unsigned i=0;i<count;i++) v[i]/=unit;
    }
    unsigned reachable=best(v,count,d/unit)*unit;
    if (reachable+d<=total) return 0;
    unsigned available=reachable+d-total;
    return (uint8_t)(available<ceiling?available:ceiling);
}

#define KERNEL(name, mode) \
void name(const uint8_t *restrict rows, size_t count, uint8_t *restrict out) { \
    for (size_t i=0;i<count;i++) out[i]=query(rows+i*WIDTH,mode); \
}
KERNEL(search,0)
KERNEL(direct,1)
KERNEL(reduced,2)
