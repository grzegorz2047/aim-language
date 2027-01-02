import sys,json,collections,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from tools.qwen4 import bf16_output56 as o, bf16_hybrid56 as h
D=Path('E:/AIM/results/dev6.55'); P=json.loads((D/'plan.json').read_bytes()); T=collections.defaultdict(lambda:[0,0,0]); bad=0
seen=collections.Counter()
for t in P['ranges']:
    r=t['role'].split('.')[-1]
    if r not in('q_proj','k_proj') or t['cols']%512: continue
    w=np.frombuffer((D/t['name']).read_bytes(),'<u2').reshape(t['rows'],t['cols']).T.copy(); c=o.encode(w); b=h.encode(w)
    # wlasny odczyt porzadku: kafel fizyczny (blok wejsc, wyjscie)
    bad+=not np.array_equal(o.decode(c,w.shape),w); a=T[t['key'],r]; a[0]+=len(b); a[1]+=len(c); a[2]+=w.size; seen[t['key'],r]+=1
print('bledy',bad,'zakresow',sum(seen.values()))
for k,(b,c,n) in T.items(): print(k,'8x64',round(8*b/n,3),'512 wejsc',round(8*c/n,3),f'{100*(1-c/b):.2f}%')
