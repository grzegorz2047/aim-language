"""Own recount of the main shares from tabela5.txt, without the program of the trial: ratio of means, 10000 draws of texts."""
import numpy as np
from pathlib import Path
L=(Path(__file__).parent/"tabela5.txt").read_text("utf-8").split("\n"); names=L[0].split(" | "); T=np.array([l.split() for l in L[1:65]],float); c=dict(zip(names,T.T)); n=len(T); assert n==64
ix=np.random.default_rng(77).integers(n,size=(10000,n)); h=c["harm"]; q=lambda v:np.round(np.percentile(v,[2.5,97.5]),3).tolist()
print("harm",round(h.mean(),3),q(h[ix].mean(1)))
c["four other texts"]=np.mean([c[f"pair of text +{d}"] for d in range(1,5)],0)
for k in ("pair","mark only","other neurons","random direction","four other texts"):
    v=c[k]; print(k,round(v.mean()/h.mean(),3),q(v[ix].mean(1)/h[ix].mean(1)),"absolute",round(v.mean(),3),"texts where it harms less than the pair",int((v<c["pair"]).sum()))
rank=lambda v:np.argsort(np.argsort(v)).astype(float)
for a,b in (("own marks","harm"),("own marks","random direction"),("harm","random direction"),("harm","pair")): print("rank correlation",a,"/",b,round(float(np.corrcoef(rank(c[a]),rank(c[b]))[0,1]),3))
