import numpy as np, ctypes as C, collections
from m import *
A=lambda a:C.c_void_p(a.ctypes.data)
rng=np.random.default_rng(3)
# synthetic edges: random words, NaN/Inf/subnormal/signed zero, exact E limits 255/256, high/low exponent bases
def chk(w,name):
    b,E,mode,_,_=encode(w); r=D.check(b.ctypes.data,*w.shape,w.ctypes.data); print(name,'exact' if r==0 else r,'modes',np.bincount(mode,minlength=3),'E',E.min(),E.max())
chk(rng.integers(0,65536,(64,256),dtype='<u2'),'random')
s=np.array([0,0x8000,0x7f80,0xff80,0x7fc1,0xffff,1,0x8001,0x3f80],'<u2'); chk(rng.choice(s,(64,256)),'special')
for k in(255,256,257):
    w=np.full((8,64),100<<7,'<u2').ravel(); w[7::11]=106<<7; w[rng.permutation(512)[:k]]=(rng.integers(150,250,k)<<7).astype('<u2'); chk(w.reshape(8,64).copy(),f'E~{k}')
chk((rng.integers(248,256,(16,128))<<7).astype('<u2'),'top8'); chk((rng.integers(0,8,(16,128))<<7).astype('<u2'),'low8'); chk((rng.integers(253,256,(16,128))<<7).astype('<u2'),'top3')
# header geometry
o=(C.c_uint64*5)()
for r,c in[(2560,9728),(9728,2560),(2560,151936),(4096,100352),(2560,1024),(2560,32),(4096,262144),(8192,131072),(8192,262144),(8,2**31),(2**32-8,2**32-64),(2**32-8,64)]:
    ok=D.geom(C.c_uint32(r),C.c_uint32(c),o); print('geometry',r,c,ok,list(o))
f=lambda n,k:(n+31)//32+k*(n-1)<=0xffffff
for k in(6,8):
    lo,hi=1,1<<24
    while lo<hi:
        m=(lo+hi+1)//2
        lo,hi=(m,hi) if f(m,k) else (lo,m-1)
    n=lo; print('max tiles',k,n,'weights',n*512, 'bytes', ((n+31)//32+k*n)*128, [bool(D.geom(8,n*64+64*d,o)) for d in(0,1)] if n*64+64<2**32 else '', o[4])
print('smol validate 2560x9728',D.smolvalid(2560,9728),'576x1536',D.smolvalid(576,1536))
# parity stream and transposed shape accepted?
q=[s for s in P['ranges'] if s['key']=='q3' and s['role']=='mlp.gate_proj'][0]
w=np.fromfile(S/q['name'],'<u2').reshape(q['rows'],q['cols']).T[:256,:128].copy(); z=aimenc(w)
D.valid.argtypes=[C.c_void_p,C.c_size_t,C.c_uint32,C.c_uint32,C.c_int]; D.diff.restype=C.c_uint64
v=lambda z,r,c:D.valid(z.ctypes.data,z.nbytes,r,c,0)
print('plain valid',v(z,256,128),'diff',D.diff(A(z),256,128,A(w)))
p=np.zeros_like(z); D.parity.argtypes=[C.c_void_p,C.c_size_t,C.c_uint32,C.c_uint32,C.c_void_p]; print('parity rc',D.parity(z.ctypes.data,z.nbytes,256,128,p.ctypes.data),'valid',v(p,256,128),'wrong words',D.diff(A(p),256,128,A(w)),'of',w.size)
print('shapes accepted for the 256x128 stream',[(r,c) for r,c in((128,256),(32,1024),(512,64),(64,512)) if v(z,r,c)], 'wrong as 128x256',D.diff(A(z),128,256,A(w)))
# section alignment in a real hybrid stream
al=collections.Counter(); tot=0
for role in('mlp.gate_proj','self_attn.q_proj','mlp.down_proj','self_attn.o_proj'):
    q=[s for s in P['ranges'] if s['key']=='q3' and s['role']==role][0]
    w=np.fromfile(S/q['name'],'<u2').reshape(q['rows'],q['cols']).T.copy(); e=H.encode(w); off=14
    for g,co,seed in H._batches(w,(8,64)):
        L=int.from_bytes(e[off:off+4],'little'); al[off%4]+=1; off+=8+L
    assert off==len(e)
print('hybrid block start mod 4',dict(al))
