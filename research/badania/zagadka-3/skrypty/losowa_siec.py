import sys, json, time, types, numpy as np
sys.path.insert(0,"research/debugger")
import zagadka as z
from netdbg import causes
from netdbg.model import Model, Config
V=300
class Tok:
    def get_vocab(self): return {("Ġ"+"".join(chr(97+(i//26**k)%26) for k in range(3)) if i>1 else f"<{i}>"):i for i in range(V)}
def rnd(width=48, head=16, neurons=32, layers=30, heads=9, groups=3, vocab=V, size=.08, seed=0):
    r=np.random.default_rng(seed); c=Config(layers,heads,groups,head,width,neurons,vocab,1e-5,1e5)
    w={"model.embed_tokens.weight":r.standard_normal((vocab,width))/4,"model.norm.weight":np.ones(width)}
    for l in range(layers):
        for n,s in {"self_attn.q_proj":(heads*head,width),"self_attn.k_proj":(groups*head,width),"self_attn.v_proj":(groups*head,width),"self_attn.o_proj":(width,heads*head),"mlp.gate_proj":(neurons,width),"mlp.up_proj":(neurons,width),"mlp.down_proj":(width,neurons)}.items(): w[f"model.layers.{l}.{n}.weight"]=r.standard_normal(s)*size
        for n in ("input_layernorm","post_attention_layernorm"): w[f"model.layers.{l}.{n}.weight"]=np.ones(width)
    return Model(c,{k:np.ascontiguousarray(v,np.float32) for k,v in w.items()},Tok(),"rnd")
if __name__=="__main__":
    t=time.time(); m=rnd(); half=6; old=causes.repeated
    def rep(model,seed,n):
        rng=np.random.default_rng(seed); s=np.stack([rng.choice(np.arange(2,V),half,replace=False) for _ in range(n)]); return np.concatenate([np.zeros((n,1),int),s,s],1)
    causes.repeated=rep
    words,other=z.texts(m,z.SEED,4); cfg=dict(z.SMOL,block=3)
    sent=[[5,6,7,8],[9,10],[11,12,13,14,15,16]]
    snap=[]; oc=z.Batch.clean
    def clean(self,ids,see=None):
        c=oc(self,ids); 
        if len(ids)<=4: snap.append((c,[[a.copy() for a in g] for g in (c.resid,c.mid,c.z,c.mlp)],c.last.copy()))
        return c
    z.Batch.clean=clean
    out,plain,chk,geo,parts=z.measure(m,words,other,sent,cfg,lambda *_:None)
    print("clean never modified:",all(np.array_equal(a,b) for c,g,l in snap for A,B in zip((c.resid,c.mid,c.z,c.mlp),g) for a,b in zip(A,B)) and all(np.array_equal(c.last,l) for c,_,l in snap), len(snap))
    print("nan anywhere:",[ (c,k) for c,x in out.items() for k,v in x.items() if not np.isfinite(v).all()])
    print("conditions",len(out)+len(plain)); 
    r=z.judge(out,plain,geo,parts,cfg); json.dumps(r,allow_nan=False); z.report(r,out,chk,parts,cfg); print("secs",time.time()-t)
