import sys,json,time,ctypes as C,collections
import numpy as np
from pathlib import Path
T='E:/AIM/work/dev6/aim-work-25.0-dev6.56'; sys.path.insert(0,T)
from tools.qwen4 import bf16_hybrid56 as H, sycl_prepare
S=Path('E:/AIM/results/dev6.55'); P=json.load(open(S/'samples.json',encoding='utf8'))
D=C.CDLL(str(Path(__file__).parent/'g.dll')); D.check.restype=C.c_uint64
D.check.argtypes=[C.c_void_p,C.c_uint32,C.c_uint32,C.c_void_p]
D.project.argtypes=[C.c_void_p,C.c_void_p,C.c_uint32,C.c_uint32,C.c_void_p,C.c_void_p]
PERM=np.r_[0:64:2,1:64:2]
def encode(w):
    h,c=w.shape; n=h*c//512
    t=w.reshape(h//8,8,c//64,64).transpose(2,0,3,1).reshape(n,64,8)[:,PERM]   # [tile, storage column, row]
    e=(t>>7)&255; f=e.reshape(n,512)
    lo,hi=f.min(1),f.max(1); fit=hi-lo<=7
    hist=np.bincount((f+np.arange(n)[:,None]*256).ravel(),minlength=n*256).reshape(n,256)
    pre=np.zeros((n,257),np.int32); np.cumsum(hist,1,out=pre[:,1:])
    win=pre[:,7:]-pre[:,:-7]; b=win.argmax(1); E=np.where(fit,0,512-win[np.arange(n),b])
    base=np.where(fit,np.minimum(lo,248),b); lit=E>255
    mode=np.where(fit,0,np.where(lit,2,1)); base[lit]=0
    d=e.astype(np.int32)-base[:,None,None]
    rare=(mode==1)[:,None,None]&((d<0)|(d>=7)); d[rare]=7
    per=rare.reshape(n,8,64).sum(2); rank=np.cumsum(per,1)-per
    size=np.where(lit,80,(np.where(lit,0,E)+3)//4); off=np.cumsum(size)-size
    F=(12*n+127)//128*128; used=F+704*n+4*int(size.sum())+12; total=(used+127)//128*128
    buf=np.zeros(total,'u1'); desc=buf[:12*n].view('<u4').reshape(n,3)
    desc[:,0]=off|(mode<<30); db=buf[:12*n].reshape(n,12); db[:,4]=base; db[:,5:12]=rank[:,1:]
    fx=buf[F:F+704*n].reshape(n,704)
    sm=((t&127)|((t>>8)&128)).astype('u1')
    # word plane (half, rows 0-3 / 4-7), 32 lanes
    fx[:,:512]=sm.reshape(n,2,32,2,4).transpose(0,1,3,2,4).reshape(n,512)
    pl=lambda bit,sel: np.packbits(((d[sel]>>bit)&1).astype('u1'),axis=2,bitorder='little').reshape(-1,8,1,8)
    al=slice(None)
    fx[:,512:]=np.concatenate([pl(i,al) for i in range(3)],2).reshape(n,192)
    ov=buf[F+704*n:]
    # exceptions in (storage column, row) order, each tile padded to 4 bytes
    ti,co,ro=np.nonzero(rare); start=np.cumsum(E*(mode==1))-E*(mode==1)
    ov[off[ti]*4+np.arange(len(ti))-start[ti]]=e[ti,co,ro]
    li=np.flatnonzero(lit)
    if len(li): ov[(off[li]*4)[:,None]+np.arange(320)]=np.concatenate([pl(i,li) for i in range(3,8)],2).reshape(-1,320)
    return buf,E,mode,size,rare
def aimenc(w):
    x=np.zeros((*w.shape,2),'<u2'); x[...,1]=w
    return np.ascontiguousarray(sycl_prepare._encode(x.view('<f4').reshape(w.shape)))
if __name__=='__main__':
    key,per=sys.argv[1],int(sys.argv[2]); t0=time.time(); R=collections.OrderedDict(); cnt=collections.Counter()
    spans=[s for s in P['ranges'] if s['key']==key and P['models'][key]['roles'][s['role']]['tiled']]
    by=collections.defaultdict(list)
    for s in spans: by[s['role']].append(s)
    rng=np.random.default_rng(1)
    for role,L in by.items():
        L=[L[i] for i in np.unique(np.linspace(0,len(L)-1,min(per,len(L))).round().astype(int))]
        a=collections.Counter(); hist=np.zeros(513,np.int64)
        for q,s in enumerate(L):
            w=np.fromfile(S/s['name'],'<u2').reshape(s['rows'],s['cols']).T.copy()
            buf,E,mode,size,rare=encode(w); h,c=w.shape
            assert D.check(buf.ctypes.data,h,c,w.ctypes.data)==0,s['name']
            hy=H._hybrid(w,(8,64)); am=H._aim(w); n=len(E)
            if q==0:
                x=rng.standard_normal(h).astype('<f4'); z=aimenc(w)
                assert D.project(buf.ctypes.data,z.ctypes.data,h,c,w.ctypes.data,x.ctypes.data)==0
                a['fma_cols']+=c
            assert buf.nbytes==((((12*n+127)//128*128)+704*n+int(np.where(E>255,320,(E+3)//4*4).sum())+12)+127)//128*128
            hist+=np.bincount(E,minlength=513)
            a.update(w=w.size,g=buf.nbytes,hy=hy['bytes'],am=am['bytes'],n=n,lit=int((mode==2).sum()),fit=int((mode==0).sum()),
                hlit=hy['literal_tiles'],hrep=hy['repeat_tiles'],hcon=hy['constant_tiles'],files=1,E=int(E[mode==1].sum()),
                lanes=int(rare.any(2).sum()),halves=int(rare.reshape(n,2,-1).any(2).sum()),
                al64=int(((716+np.where(E>255,320,E)+63)//64*64).sum()),
                **{'d'+k:v for k,v in hy['delta_bits'].items()})
        f=lambda k:a[k]*8/a['w']; cs=np.cumsum(hist)/hist.sum()
        R[role]=f('g'); W=P['models'][key]['roles'][role]['weights']
        for k in('g','hy','am'): cnt[k]+=a[k]/a['w']*W
        cnt['w']+=W
        print(f"{role:18} files {a['files']:2} aim {f('am'):.3f} hybrid {f('hy'):.3f} GPU {f('g'):.3f} pad64 {f('al64'):.3f} | E mean {a['E']/a['n']:.1f} p50 {np.searchsorted(cs,.5)} p90 {np.searchsorted(cs,.9)} p99 {np.searchsorted(cs,.99)} lit {a['lit']}/{a['n']} fit {a['fit']} halves w/exc {a['halves']/2/a['n']:.2f} lanes {a['lanes']/64/a['n']:.3f} | hybrid d0-4 {[a['d%d'%i] for i in range(5)]} lit {a['hlit']} rep {a['hrep']} con {a['hcon']} fma {a['fma_cols']}",flush=True)
    print(key,'weighted bpw',{k:round(cnt[k]*8/cnt['w'],3) for k in('am','hy','g')},'bytes',{k:round(cnt[k]) for k in('am','hy','g')},round(time.time()-t0,1),'s')
