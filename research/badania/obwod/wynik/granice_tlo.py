# Sprawdzenie #2935: naroznik 11 dokladnie, tlo z podmieniona trzecia glowica tylko przez ograniczenia.
import json,math,itertools
from pathlib import Path
import numpy as np
C0=json.load(open(Path(__file__).with_name('C.json'),encoding='utf-8'))['main']
n=lambda *h:tuple(f'L15.H{i}' for i in sorted(h))
D={tuple(x['sources']):x for x in C0['masks']}; I={tuple(x['sources']):x for x in C0['interactions']}
s=math.sqrt
for i,j in ((6,7),(6,8),(7,8)):
    k=({6,7,8}-{i,j}).pop()
    for co,w in (('q','Q'),('h','Q'),('h','pelna')):
        d=lambda *h:D[n(*h)][co]['D'][w]; r=lambda *h:I[n(*h)][co]['wektory'][w]
        A,B,C,R=d(i),d(j),d(i,j),r(i,j); base=C+R-A-B; g=2*s(C*R); cap=2*s(A*B)
        lo,hi=max(-cap,base-g),min(cap,base+g)
        luz=2*(s(A*r(j,k))+s(B*r(i,k))+s(r(i,k)*r(j,k)))
        # drugie ograniczenie: a'+b' = (x_ijk-x_k) - r', r'=r_ij+r_ijk ; ||x_ijk-x_k|| <= sqrt(D7)+sqrt(Dk)
        print(f'H{i}+H{j} {co} {w}: 00 [{lo:.3f},{hi:.3f}]  11 dokladnie {base:.5f}  tlo H{k}: [{lo-luz:.3f},{hi+luz:.3f}]')
# losowa kontrola wzorow na wektorach (8 stanow, osobne probki)
g=np.random.default_rng(3); zle=0
for _ in range(3000):
    x=g.standard_normal((8,20,3))*g.exponential(1,(8,1,1)); x=x-x[0]; E=lambda u,v=None:float((u*(u if v is None else v)).sum(-1).mean())
    a,b,k=x[1],x[2],x[4]; rab=x[3]-a-b; rak=x[5]-a-k; rbk=x[6]-b-k
    zle+=abs(2*E(a+rab,b+rab)-(E(x[3])-E(a)-E(b)+E(rab)))>1e-9*(1+E(x[3])+E(a)+E(b))
    ap,bp=x[5]-k,x[6]-k; luz=2*(s(E(a)*E(rbk))+s(E(b)*E(rak))+s(E(rak)*E(rbk)))
    zle+=not (2*E(a,b)-luz-1e-9<=2*E(ap,bp)<=2*E(a,b)+luz+1e-9)
print('losowe bledy',zle)
