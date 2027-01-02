"""Zamrożony kod M4-ABC-20 na prawdziwych wagach SmolLM2-135M: A, B, C i pełny R4. Tylko bity, bez pomiaru czasu."""
import sys, json, gc, time, hashlib
from pathlib import Path
S=Path(sys.argv[1]); sys.path.insert(0,str(S/"pkg"))
import numpy as np, onnx
from onnx import numpy_helper as nh
import fixtures as fx
from pinned import d1, r4
from decoder import Decoder, Kernels
t0=time.time(); say=lambda *a: print(round(time.time()-t0,1),*a,flush=True)
D=Path("E:/AIM/models/HuggingFaceTB/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac"); j=json.loads((D/"config.json").read_text())
cfg=dict(hidden_size=576,intermediate_size=1536,vocab_size=49152,num_hidden_layers=30,num_attention_heads=9,num_key_value_heads=3,head_dim=64,has_qk_norm=False,eps_q24=int(round(j["rms_norm_eps"]*2**24)),rms_norm_eps=j["rms_norm_eps"],rope_theta=float(j["rope_theta"]))
src={}
for t in onnx.load(D/"onnx/model.onnx").graph.initializer:
    n=t.name
    if t.data_type!=1 or len(t.dims)==0 or "cache" in n: continue
    if "embed" in n: src["embed_tokens"]=src["lm_head"]=nh.to_array(t)
    elif "final_norm" in n or n=="model.norm.weight" or ".30." in n: src["final_norm"]=nh.to_array(t)
    elif n.startswith("model.layers."):
        i=n.split(".")[2]; k="in_norm" if "input_layernorm" in n else "post_norm" if "post_attention" in n else n.split(".")[4]
        a=nh.to_array(t); src[f"layers.{i}.{k}"]=np.ascontiguousarray(a.T) if a.ndim==2 else a
say(len(src),cfg["eps_q24"])
ab,c,info=fx.prepare_arrays(src,cfg); del src; gc.collect(); say("spakowane",info["stored"]["projections"],info["stored"]["head_int8"])
lib=S/"lib_avx2"; K=Kernels(lib,"avx2",{n:d1.sha256_file(lib/n) for n in("abc20.so","ref.so")})
dec=[Decoder(m,cfg,v,K) for m,v in((ab,"A"),(ab,"B"),(c,"C"))]; say("tablice B",[d.array_bytes for d in dec])
lut=d1.build_d1_luts(264,64,cfg["rope_theta"]); r=np.random.default_rng(20270101); cmp_=0
for L in (32,200,32,200):
    p=r.integers(0,49152,L); toks=[]; rows=[]; caches=[d.cache() for d in dec]; ids=p
    for step in range(64):
        o=[d.forward(ids,q,only_last=True) for d,q in zip(dec,caches)]
        assert o[0].tobytes()==o[1].tobytes()==o[2].tobytes(),(L,step); cmp_+=1
        rows.append(o[0][0]); toks.append(int(o[0][0].argmax())); ids=np.array(toks[-1:])
    full=np.concatenate([p,toks[:-1]]); ref=r4.d1_r4_forward(full,ab,cfg,lut,K.ref,m_bits=4)
    assert np.array_equal(ref[L-1:],np.stack(rows))
    for d in dec: assert np.array_equal(d.forward(full),ref)
    u=caches[0].used
    for q in caches[1:]: assert np.array_equal(q.keys[:,:u],caches[0].keys[:,:u]) and np.array_equal(q.values[:,:u],caches[0].values[:,:u])
    say("wejście",L,"64 kroki i pełny R4 zgodne, różnych tokenów",len(set(toks)))
say("koniec, decyzji",cmp_)
