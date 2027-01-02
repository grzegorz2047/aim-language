"""Kontrole E2 i E3 z paczki M4-E14 na prawdziwych wagach SmolLM2-135M i na ustalonych tekstach. Tylko bity."""
import sys,json,gc,time,copy,runpy,io,contextlib
from pathlib import Path
S=Path(sys.argv[1]); LAB=sys.argv[2]; sys.path.insert(0,str(S/"e14/pkg"))
import numpy as np, onnx
from onnx import numpy_helper as nh
import importlib.util
import fixtures as fx
audit = sys.modules.get("audit")
if audit is None:
    _audit_path = S / "e14/pkg/audit.py"
    if not _audit_path.is_file():
        raise ModuleNotFoundError(f"No module named 'audit' in {_audit_path.parent}", name="audit", path=str(_audit_path))
    _audit_spec = importlib.util.spec_from_file_location("audit", _audit_path)
    if _audit_spec is None or _audit_spec.loader is None:
        raise ImportError(f"Cannot load M4-E14 audit module from {_audit_path}")
    audit = importlib.util.module_from_spec(_audit_spec)
    sys.modules["audit"] = audit
    try:
        _audit_spec.loader.exec_module(audit)
    except BaseException:
        sys.modules.pop("audit", None)
        raise
import prepare, sources, memory_e4 as me
from pinned import d1
from decoder import Decoder, Kernels
t0=time.time(); say=lambda *a: print(round(time.time()-t0,1),*a,flush=True)
D=Path("E:/AIM/models/HuggingFaceTB/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac"); j=json.loads((D/"config.json").read_text())
sys.argv=["x",LAB,str(D/"tokenizer.json")]
with contextlib.redirect_stdout(io.StringIO()): enc=runpy.run_path(str(S/"abc20/teksty.py"))["enc"]
rec=sources.make_prompts(enc,49152); prompts=[r["ids"] for r in rec]; say("teksty",[(len(p),r["parts"]) for p,r in zip(prompts,rec)])
cfg=dict(hidden_size=576,intermediate_size=1536,vocab_size=49152,num_hidden_layers=30,num_attention_heads=9,num_key_value_heads=3,head_dim=64,has_qk_norm=False,eps_q24=int(round(j["rms_norm_eps"]*2**24)),rms_norm_eps=j["rms_norm_eps"],rope_theta=float(j["rope_theta"]))
src={}; g=onnx.load(D/"onnx/model.onnx")
for t in g.graph.initializer:
    n=t.name
    if t.data_type!=1 or len(t.dims)==0 or "cache" in n: continue
    if "embed" in n: src["embed_tokens"]=src["lm_head"]=nh.to_array(t)
    elif "final_norm" in n or n=="model.norm.weight" or ".30." in n: src["final_norm"]=nh.to_array(t)
    elif n.startswith("model.layers."):
        i=n.split(".")[2]; k="in_norm" if "input_layernorm" in n else "post_norm" if "post_attention" in n else n.split(".")[4]
        a=nh.to_array(t); src[f"layers.{i}.{k}"]=np.ascontiguousarray(a.T) if a.ndim==2 else a
ab,c,info=fx.prepare_arrays(src,cfg); del src,g; gc.collect(); say("spakowane",info["stored"]["projections"]["rounded"],info["stored"]["head_int8"])
lib=S/"abc20/lib_avx2"; K=Kernels(lib,"avx2",{n:d1.sha256_file(lib/n) for n in("abc20.so","ref.so")})
make=lambda c_=c:[Decoder(m,cfg,v,K) for m,v in((ab,"A"),(ab,"B"),(c_,"C"))]
audit.decoders=lambda *a:make(); desc=dict(cfg=cfg)
def attempt(name,fn):
    try: r=fn(); say("PRZESZŁO",name); return r
    except Exception as e: say("zatrzymane",name,"->",type(e).__name__,str(e).strip().replace("\n"," ")[:110])
mode=sys.orig_argv[-1]
n=8
if mode=="pelny":
    e2=audit.e2(None,desc,prompts,K); say("E2",e2["comparisons"])
    e3=audit.e3(None,desc,prompts,K,e2); say("E3",[(r["input_tokens"],r["distinct_ids"],r["changes"]) for r in e3["per_prompt"]])
    import hashlib,struct
    for v,d in zip("ABC",make()):   # Ta sama pętla co w procesie E4.
        cache=d.cache(); lh,th=hashlib.sha256(),hashlib.sha256()
        for p in prompts:
            cache.reset(); ids=np.asarray(p,np.int64)
            for s in range(64):
                last=d.forward(ids,cache,only_last=True); lh.update(last); x=d.ck.argmax_i32(last[0]); th.update(struct.pack("<i",x)); ids=np.array([x],np.int64)
        say("E4 pętla",v,lh.hexdigest()==e3["logits_sha256"],th.hexdigest()==e3["tokens_sha256"],d.array_bytes==me._sizes(cfg)[0][v])
else:
    audit.validate_ids=lambda *a:None; few=[prompts[3]]
    e2=audit.e2(None,desc,few,K); say("wzorzec E2")
    assert attempt("bez zmian",lambda:audit.e3(None,desc,few,K,e2))
    def blob(layer,name,pos,xor):
        m=dict(c,layers=list(c["layers"])); l=dict(m["layers"][layer]); b=l[name].copy(); b[pos]^=xor; l[name]=b; m["layers"][layer]=l; return m
    for nm,m in(("1 mantysa, warstwa 29 down",blob(29,"down_blob",5000,1)),("1 przesunięcie, warstwa 0 q",blob(0,"q_blob",12+576*576//2+77,16))):
        audit.decoders=lambda *a,m=m:make(m); attempt("E2: "+nm,lambda:audit.e2(None,desc,few,K)); attempt("E3: "+nm,lambda:audit.e3(None,desc,few,K,e2))
    def patched(f):
        def mk(*a):
            ds=make(); f(ds[2]); return ds
        audit.decoders=mk
    def feed(d):
        o=d.ck
        class W:
            n=0
            def __getattr__(s,k): return getattr(o,k)
            def argmax_i32(s,x): W.n+=1; r=o.argmax_i32(x); return r+1 if W.n==30 else r
        d.ck=W()
    def oldkv(d):
        o=d.forward
        def f(t,cache=None,**k):
            r=o(t,cache,**k)
            if cache is not None and cache.used==60: cache.keys[7,3,1,5]+=1
            return r
        type(d).bad=None; d.__class__=type("X",(type(d),),{"forward":lambda s,*a,**k:f(*a,**k)})
    def swap(d): d.__class__=type("Y",(type(d),),{"variant":property(lambda s:"B",lambda s,v:None)})
    for nm,f in(("zły token w kroku 30",feed),("zmieniony dawny K",oldkv)): patched(f); attempt("E3: "+nm,lambda:audit.e3(None,desc,few,K,e2))
say("koniec")
