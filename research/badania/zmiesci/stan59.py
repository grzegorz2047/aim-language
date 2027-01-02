import json,numpy as np
from itertools import permutations
from pathlib import Path
D=Path('E:/AIM/results/dev6.59'); plan=json.loads((D/'gpu-plan.json').read_bytes())
print('zadania w kolejnosci czasu; mediany ms D,A,I,N,A2; GB/s A; I/A')
for n,(i,m) in enumerate(plan['jobs']):
    r=json.loads((D/f'gpu/{i:02}-{m}.json').read_bytes()); o=[]
    for q in r['records']:
        x=np.array([[next(c['event_ns'] for c in row if c['mode']==k) for k in range(5)] for row in q['rounds']])/1e6
        md=np.median(x,0); h=np.median(x[:80],0)[1]/np.median(x[80:],0)[1]
        o.append(f"B{q['batch']:<2} {np.round(md,3)} I/A {md[1]/md[2]:.2f} pol1/pol2 A {h:.2f}")
    print(f"{n:2} {i:2} {m:6} zapis {r['upload']} CPU {r['cpu']:.2f} |",' | '.join(o))
# Rozne slowa pamieci dla jednej kolumny kafla (8 wag), bez wyjatkow
def aim(c): return {('d',0)}|{('p',32*(p//4)+c//2) for p in(2*r+c%2 for r in range(8))}|{('p',32*(4+p//8)+c//2) for p in(2*r+c%2 for r in range(8))}
def idx(c,f):
    w={('d',0),('d',1)}
    for r in range(8):
        i=f(r,c); w|={('p',i//4),('p',128+i//32),('p',144+i//32),('p',160+i//32)}
    return w
for n,g in(('AIM',aim),('index58',lambda c:idx(c,lambda r,c:r*64+c)),('index58 kolumnami',lambda c:idx(c,lambda r,c:c*8+r))):
    k=[g(c) for c in range(64)]; s=[set().union(*k[a:a+32]) for a in(0,32)]
    print(n,'slow na kolumne',{len(x) for x in k},'roznych slow na 32 kolumny',{len(x) for x in s})
