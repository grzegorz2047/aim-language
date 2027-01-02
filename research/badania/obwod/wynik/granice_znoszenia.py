# Co wynika z samych agregatow masek: c=a+b+r. Znamy srednie ||a||2,||b||2,||c||2,||r||2, nie znamy <a,b>.
# 2<a,b> = C-A-B+R - 2<c,r>... z Cauchy'ego |<c,r>| <= sqrt(C*R)
import json,math
from pathlib import Path
d=json.load(open(Path(__file__).with_name('C.json'),encoding='utf-8'))['main']
M={tuple(x['sources']):x for x in d['masks']}
for it in d['interactions'][:3]:
    p=it['sources']
    for co,w in (('q','Q'),('h','Q'),('h','pelna')):
        A,B,C=(M[k][co]['D'][w] for k in ((p[0],),(p[1],),tuple(p))); R=it[co]['wektory'][w]
        g=2*math.sqrt(C*R); base=C-A-B+R     # a+b=c-r => 2<a,b>=||c-r||2-A-B=C+R-2<c,r>-A-B
        lo,hi=base-g,base+g; n=2*math.sqrt(A*B)
        print('+'.join(p),co,w,f'A={A:.3f} B={B:.3f} C={C:.3f} R={R:.3f} slabsza od obu={C<min(A,B)} 2<a,b> w [{lo:.2f},{hi:.2f}] cos w [{max(-1,lo/n):.2f},{min(1,hi/n):.2f}]')
