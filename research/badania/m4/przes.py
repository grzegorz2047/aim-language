"""Rozkład przesunięć s formatu D1 M4 (17 B na 32 wagi) i tabeli int8 g32 na wagach SmolLM2-135M. Tylko odczyt."""
import hashlib, json, sys, time
from collections import Counter
import numpy as np, onnx
from onnx import numpy_helper as nh
F="E:/AIM/models/HuggingFaceTB/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac/onnx/model.onnx"
LO,HI=-12,24
def m4(w):
    """Jak _compute_mant_scale_ceil + pack/unpack w run_t4a_mantissa.py (top 7, 4 bity mantysy)."""
    g=w.astype("f8").reshape(len(w),-1,32); a=np.abs(g).max(2); s=np.zeros(a.shape,"i8"); m=np.full(a.shape,16,"i8"); nz=a>0
    t=np.clip(np.ceil(np.log2(7/a[nz])).astype("i8"),LO,HI); r=np.ceil(a[nz]/7*np.ldexp(1.0,t+4)-1e-12).astype("i8"); o=r>31
    t=np.where(o&(t>LO),t-1,t); r=np.where(o,16,r); s[nz]=t; m[nz]=np.clip(r,16,31)
    q=np.clip(np.rint(g*(np.ldexp(1.0,s+4)/m)[...,None]),-7,7); z=(q==0).all(2)
    base=int(s[~z].min()); e=np.where(z,base,s); cl=int((e>base+15).sum()); return np.minimum(e,base+15),base,cl,int(z.sum()),a
def int8(w):
    a=np.abs(w.astype("f8").reshape(len(w),-1,32)).max(2); s=np.zeros(a.shape,"i8"); nz=a>0
    s[nz]=np.clip(np.floor(np.log2(127/a[nz])).astype("i8"),LO,HI); return s,a
def droga(s):
    """Ścieżki m4_sparse.c: bez wyjątków, do 2 wyjątków na 32 grupy, ogólna."""
    x=s>12; seg=np.stack([x[:,i:i+32].sum(1) for i in range(0,x.shape[1],32)],1)
    return int((~x.any(1)).sum()),int((x.any(1)&(seg<=2).all(1)).sum()),int((seg>2).any(1).sum())
t0=time.time(); g=onnx.load(F).graph
uses={}
for n in g.node:
    for i in n.input: uses.setdefault(i,[]).append((n.op_type,n.name))
out={"plik":F,"macierze":[],"slownik":None}; hist=Counter(); tot=Counter(); seen=Counter()
for t in g.initializer:
    if t.data_type!=1 or len(t.dims)!=2 or "cache" in t.name: continue
    w=nh.to_array(t)
    if 49152 in w.shape:
        if w.shape[0]!=49152: w=w.T
        s,a=int8(w); d=droga(s)
        out["slownik"]=dict(nazwa=t.name,grup=s.size,grup_ponad12=int((s>12).sum()),wierszy=len(s),drogi=d,hist={str(k):int(v) for k,v in zip(*np.unique(s,return_counts=True))},kontrola_ponad12=int(((a<=127/2**13)&(a>0)).sum()))
        continue
    k=next((r for r in("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj") if r in t.name),None)
    if k is None: print("pominięto",t.name,w.shape,uses.get(t.name)); continue
    assert all(u[0]=="MatMul" for u in uses[t.name]),(t.name,uses[t.name])
    w=w.T; s,base,cl,z,a=m4(w); d=droga(s); seen[k]+=1
    # Drugi sposób, bez log2: s>12 dokładnie wtedy, gdy max < 7*31.x/16... patrz granica niżej.
    gr=int(((a>0)&(a<=7*2.0**-13*31/16*(16/16))).sum())
    out["macierze"].append(dict(nazwa=t.name,ksztalt=list(w.shape),grup=s.size,ponad12=int((s>12).sum()),max_s=int(s.max()),min_s=int(s.min()),baza=base,obciete=cl,zerowe=z,drogi=d,min_max=float(a[a>0].min()),kontrola=gr))
    hist.update({int(x):int(c) for x,c in zip(*np.unique(s,return_counts=True))}); tot.update(grup=s.size,ponad12=int((s>12).sum()),wierszy=len(s),czyste=d[0],do2=d[1],ogolna=d[2],obciete=cl,zerowe=z,kontrola=gr)
out.update(razem=dict(tot),hist={str(k):hist[k] for k in sorted(hist)},rodzaje=dict(seen),sekundy=round(time.time()-t0,1))
json.dump(out,open(sys.argv[1],"w",encoding="utf8",newline="\n"),ensure_ascii=False,indent=1)
print(json.dumps({k:out[k] for k in("razem","hist","rodzaje","slownik","sekundy")},ensure_ascii=False,indent=1))
print("najmniejsze maksimum grupy:",min(m["min_max"] for m in out["macierze"]),"granica s>12 około",7*2**-12)
