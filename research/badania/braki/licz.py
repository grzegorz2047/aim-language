"""Które działania prawdziwych sieci zna zwykły `net`. Tylko odczyt grafów, bez wag i uruchamiania."""
import sys,json
from collections import Counter
from pathlib import Path
import onnx
sys.path.insert(0,sys.argv[1])
from aim_lang.net.build import OPS,GRAPH_OPS
N=set(OPS.values()); tot={}; names={}
KSZT={"Shape","Range","ConstantOfShape","Size"}
for f in Path(sys.argv[2]).read_text(encoding="utf-8").split("\n"):
    if not f.strip(): continue
    lab,p=f.split("|"); m=onnx.load(p,load_external_data=False); g=m.graph; c=Counter()
    sub=0
    for n in g.node:
        d="" if n.domain in("","ai.onnx") else n.domain+"."; c[d+n.op_type]+=1
        sub+=any(a.type==5 for a in n.attribute)
    init={i.name for i in g.initializer}; inp=[i for i in g.input if i.name not in init]
    dyn=sum(any(not d.HasField("dim_value") for d in i.type.tensor_type.shape.dim) for i in inp)
    multi=sum(len([o for o in n.output if o])>1 for n in g.node); opt=sum(any(not x for x in n.input) for n in g.node)
    ok=sum(v for k,v in c.items() if k in N); gr=sum(v for k,v in c.items() if k in GRAPH_OPS); t=sum(c.values())
    bad={k:v for k,v in c.most_common() if k not in N and k not in GRAPH_OPS}
    print(f"{lab:14} dz {t:5} net {100*ok/t:5.1f}% graph {gr:3} we {len(inp):3} zm {dyn:3} wy {len(g.output):3} wielowyj {multi:3} pusty_arg {opt:3} podgrafy {sub} | "+", ".join(f"{k.replace('com.microsoft.','ms.')} {v}" for k,v in bad.items()))
    tot[lab]=dict(t=t,bad=bad,we=len(inp),wy=len(g.output),dyn=dyn)
w=Counter()
for d in tot.values():
    for k in d["bad"]: w[k]+=1
print("\nw ilu sieciach:",w.most_common())
Path(sys.argv[3]).write_text(json.dumps(tot,ensure_ascii=False,indent=1),encoding="utf-8")
