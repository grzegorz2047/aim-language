"""Druga droga: oryginalne funkcje laboratorium, z prawdziwym pakowaniem i rozpakowaniem."""
import ast, json, math, struct, sys, types, time
from collections import Counter
from typing import Any
import numpy as np, onnx
from onnx import numpy_helper as nh
L="E:/AIM/antigravity-lab/cloud_lab/"
def funkcje(plik,nazwy,ns):
    src=open(L+plik,encoding="utf8").read()
    for n in ast.parse(src).body:
        if isinstance(n,ast.FunctionDef) and n.name in nazwy: exec("from __future__ import annotations\n"+ast.get_source_segment(src,n),ns)
    assert all(n in ns for n in nazwy)
    return ns
sub2=types.SimpleNamespace(SHIFT_MIN=-12,SHIFT_MAX=24)
r4=funkcje("round4/run_t4a_mantissa.py",["_compute_mant_scale_ceil","pack_d1_int4_m4","unpack_d1_int4_m4","quantize_weight_d1_sym_mant"],dict(np=np,struct=struct,sub2=sub2,Any=Any))
r2=funkcje("round2/run_sub2_d1_large.py",["quantize_weight_d1_g32"],dict(np=np,math=math,GROUP_SIZE=32,SHIFT_MIN=-12,SHIFT_MAX=24))
w0=json.load(open(sys.argv[1],encoding="utf8")); c=int(sys.argv[2]); N=int(sys.argv[3])
rec={m["nazwa"]:m for m in w0["macierze"]}; t0=time.time(); h=Counter(); n=0; zle=[]
for t in onnx.load(w0["plik"]).graph.initializer:
    if t.name in rec:
        n+=1
        if n%N!=c: continue
        q,s,m,info=r4["quantize_weight_d1_sym_mant"](nh.to_array(t).T,7,4); r=rec[t.name]
        if (int(s.max()),int(s.min()),int((s>12).sum()),info["base_shift"],info["clamped_groups"])!=(r["max_s"],r["min_s"],r["ponad12"],r["baza"],r["obciete"]): zle.append(t.name)
        h.update({int(a):int(b) for a,b in zip(*np.unique(s,return_counts=True))})
    elif t.name==w0["slownik"]["nazwa"] and c==0:
        q,s=r2["quantize_weight_d1_g32"](nh.to_array(t)); print("slownik",{str(a):int(b) for a,b in zip(*np.unique(s,return_counts=True))}==w0["slownik"]["hist"])
json.dump(h,open(sys.argv[4],"w")); print("część",c,"niezgodne",zle,round(time.time()-t0,1),"s")
