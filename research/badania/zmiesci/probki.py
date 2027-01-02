import sys,os,numpy as np,time
sys.path.insert(0,sys.argv[1])
from pathlib import Path
from tools.qwen4 import aimonnx_sharing as sh
p=Path('E:/AIM/models/HuggingFaceTB/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac/onnx/model.onnx'); f=p.open('rb')
sp={s.name:s for s in sh._index(f,p,p.stat().st_size)[0]}
def get(n):
    s=sp[n]; f.seek(s.offset); return (np.frombuffer(f.read(s.length),'<u4').reshape(s.shape)>>16).astype('<u2')
def raw(w):  # udzial kafli doslownych 8x64
    h,c=w.shape; e=((w[:h//8*8,:c//64*64]>>7)&255).reshape(h//8,8,-1,64); return ((e.max((1,3))-e.min((1,3)))>15)
bits=lambda r:12+4*r+32/512
roles='attn.q attn.k attn.v attn.o mlp.gate mlp.up mlp.down'.split(); T={}; O={}; Z=0; N=0; smp=[]; full=[]
for l in range(30):
    for r in roles:
        w=get(f'model.layers.{l}.{r}_proj.MatMul.weight'); a=raw(w); T[l,r]=a.mean(); O[l,r]=raw(w.T.copy()).mean(); Z+=(w&0x7fff==0).sum(); N+=w.size
        if l in(0,1,14,15,28,29): smp.append((a[:,:1].mean(),a.mean(),w.size,l,r))
print('zera',Z,'z',N)
sz={r:sp[f'model.layers.0.{r}_proj.MatMul.weight'].shape for r in roles}
for r in roles: v=[T[l,r] for l in range(30)]; print(r,sz[r],'doslowne % sr/min/max',*(round(100*x,1) for x in(np.mean(v),min(v),max(v))),'| odwrotna orientacja',round(100*np.mean([O[l,r] for l in range(30)]),1))
wt=[np.prod(sz[r]) for r in roles]; L=[np.average([T[l,r] for r in roles],weights=wt) for l in range(30)]
print('warstwy %',[round(100*x,1) for x in L]); g=np.average(L); print('calosc bity',round(bits(g),3))
for name,ls in(('0,1',(0,1)),('0,14,29',(0,14,29)),('0,1,7,14,22,28,29',(0,1,7,14,22,28,29)),('srodek 10-19',range(10,20))): print('proba warstw',name,round(bits(np.mean([L[i] for i in ls])),3))
print('64 kolumny wyjsciowe zamiast calej macierzy, blad bitow max',round(max(abs(4*(a-b)) for a,b,*_ in smp),3))
e=get('model.embed_tokens.weight'); print('slownik',e.shape,'bity',round(bits(raw(e if e.shape[0]%64 else e).mean()),3),'odwrotnie',round(bits(raw(e.T.copy()).mean()),3))
rng=np.random.default_rng(1); x=rng.normal(size=(4096,4096)).astype('<f4'); print('czysty rozklad normalny bity',round(bits(raw((x.view('<u4')>>16).astype('<u2')).mean()),3))
