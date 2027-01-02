import json,hashlib,time,collections,numpy as np
from pathlib import Path
t0=time.time(); D=Path('E:/AIM/results'); P=json.loads((D/'dev6.55/samples.json').read_bytes()); g=json.loads((D/'dev6.58/gpu.json').read_bytes())
C={c['case']:c['results'] for c in g['cases']}; sha=lambda b:hashlib.sha256(b).hexdigest()
b=hashlib.shake_256(b'AIM SYCL probes 58 v1').digest(3*11008); b=np.frombuffer(b,'u1').reshape(-1,3).astype(np.int64)
i=np.arange(len(b)); X=np.stack([np.where(i%2,-1.,1.)*2.0**-(i//2%8),(2*(b[:,0]+256*b[:,1])-65535)/65536,np.where(b[:,2]%2,-1.,1.)/4]).astype('<f4')
bad=collections.Counter(); tot=collections.Counter(); n=0
for t in P['ranges']:
    raw=(D/'dev6.55'/t['name']).read_bytes(); w=np.frombuffer(raw,'<u2').reshape(t['rows'],t['cols']).T.copy(); r=C[t['name']]; h=sha(w.tobytes())
    f=(w.astype('<u4')<<16).view('<f4'); acc=np.zeros((3,w.shape[1]),'f4'); x=X[:,:w.shape[0]]
    if time.time()-t0<85:   # wlasny wzorzec: iloczyny dokladne w FP32, suma FP32 po kolei
        for k in range(w.shape[0]): acc+=x[:,k,None]*f[k]
        y=sha(acc.tobytes()); n+=1
    else: y=None
    e=((w>>7)&255).astype(np.int64); sizes=[w.nbytes]
    if w.shape[1]%64==0:
        a,c=w.shape; q=e.reshape(a//8,8,c//64,64).transpose(0,2,1,3).reshape(-1,512); m=len(q); rg=q.max(1)-q.min(1)
        sizes.append((m+31)//32*128+int(np.where(rg<16,768,1024).sum()))
        H=np.bincount((q+np.arange(m)[:,None]*256).ravel(),minlength=m*256).reshape(m,256).cumsum(1); H=np.pad(H,((0,0),(1,0)))
        E=np.where(rg<8,0,512-(H[:,7:]-H[:,:-7]).max(1)); sizes.append((m*8+15)//16*16+int(np.where(E>255,1024,np.where(E>0,720+(E+15)//16*16,704)).sum()))
    bad['drogi']+=len(sizes)!=len(r)
    for (name,v),s in zip(r.items(),sizes):
        bad['slowa']+=v['bf16_sha256']!=h; bad['matvec']+=y is not None and v['fp32_sha256']!=y; bad['bajty']+=sorted(x['weight_bytes'] for x in r.values())!=sorted(sizes); tot[name]+=v['weight_bytes']
print('probek',len(P['ranges']),'matvec przeliczone',n,'niezgodne',dict(bad),dict(tot),'czas',round(time.time()-t0))
print('skok lancucha kolumny: probka',2*733,'B, pelne wyjscia 9728:',152*733//1024,'KiB, 2560:',40*733//1024,'KiB')
s=json.loads((D/'dev6.58/build.json').read_bytes()); print(json.dumps(s)[:700])
