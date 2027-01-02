"""Własny test jąder A/B/C na kształtach Qwen3-0.6B i SmolLM2 (inny generator i wzorzec niż w paczce)."""
import sys, struct, ctypes as ct, time, numpy as np
lib, seed, limit = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
import os
G=os.path.dirname
p,i=ct.c_void_p,ct.c_int32
A=ct.CDLL(lib+"/ref.so").d1_linear_g32_mant; L=ct.CDLL(lib+"/abc20.so"); B=L.d1_linear_m4_dense; C=L.d1_linear_m4_packed
A.argtypes=B.argtypes=[p,p,i,i,p,p,p,i,i,i,p]; A.restype=None; C.argtypes=[p,p,i,i,p,ct.c_size_t,i,i,p]
r=np.random.default_rng(seed); t=time.time(); n_case=vals=0; paths=dict(brak=0,rzadkie=0,ogolne=0); bad=0
def rne(v,s):  # floor + dwie reszty, własny zapis na liczbach Pythona
    if s<=0: return v<<-s
    q=v>>s; d=2*(v-(q<<s))-(1<<s); return q+(d>0 or (d==0 and q&1))
while time.time()-t<limit:
    k=int(r.choice([576,768,960,1024,1536,2048,2560,3072,4096,4128])); ng=k//32; m=int(r.choice([1,1,1,2,3,5,7,8,11])); n=int(r.integers(1,9))
    x=r.integers(-32768,32768,(m,k)).astype("i2"); 
    if r.random()<.2: x[:]=r.choice([-32768,32767,0,1,-1],(m,k))
    w=r.integers(-7,8,(n,ng,32)).astype("i1"); mt=r.integers(16,32,(n,ng)).astype("u1")
    base=int(r.integers(-12,16)); s=base+r.integers(0,min(16,25-base),(n,ng)); 
    kind=r.integers(4)
    if kind<3 and base<=12:
        s=np.minimum(s,12); q=[0,.02,.06][kind]; e=r.random((n,ng))<q; hi=min(base+15,24)
        if hi>12: s[e]=r.integers(13,hi+1,int(e.sum()))
    s[int(r.integers(n)),int(r.integers(ng))]=base; s=s.astype("i1"); base=int(s.min()); assert s.max()-base<=15
    xs=r.integers(-4,27,m).astype("i4"); out=[np.empty((m,n),"i8") for _ in range(3)]
    c=(w+8).astype("u1").reshape(-1,2); blob=np.frombuffer(struct.pack("<IIbbH",n,k,base,4,0)+(c[:,0]|c[:,1]<<4).astype("u1").tobytes()+(((s-base).astype("u1")<<4)|(mt-16)).astype("u1").tobytes(),"u1")
    f=lambda a:a.ctypes.data
    A(f(x),f(xs),m,k,f(w),f(s),f(mt),4,n,12,f(out[0])); assert B(f(x),f(xs),m,k,f(w),f(s),f(mt),base,n,12,f(out[1]))==0; assert C(f(x),f(xs),m,k,f(blob),blob.size,n,12,f(out[2]))==0
    bad+=int((out[0]!=out[1]).sum()+(out[0]!=out[2]).sum()); vals+=m*n; n_case+=1
    a,j=int(r.integers(m)),int(r.integers(n)); d=(x[a].reshape(ng,32).astype("i8")*w[j]).sum(1)*mt[j]
    bad+=rne(sum(rne(int(v),int(z)-12) for v,z in zip(d,s[j])),int(xs[a])+4)!=int(out[0][a,j])
    if m==1:
        for row in s>12:
            c_=[row[o:o+32].sum() for o in range(0,ng,32)]; paths["brak" if max(c_)==0 else "rzadkie" if max(c_)<=2 else "ogolne"]+=1
print(lib[-6:],"ziarno",seed,"przypadki",n_case,"wartości",vals,"różnice",bad,paths)
