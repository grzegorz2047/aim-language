# Sprawdzenie #2937: tlo z podmieniona trzecia glowica, z maski 7 i reszt ij oraz ijk.
import json,math
from pathlib import Path
import numpy as np
C0=json.load(open(Path(__file__).with_name('C.json'),encoding='utf-8'))['main']
n=lambda *h:tuple(f'L15.H{i}' for i in sorted(h)); s=math.sqrt
D={tuple(x['sources']):x for x in C0['masks']}; I={tuple(x['sources']):x for x in C0['interactions']}
def norm(*v):
    v=[s(x) for x in v]; return max(0,2*max(v)-sum(v))**2,sum(v)**2
def zakres(Dk,X,Y,Z,R,T):
    l0,h0=norm(Z,R,T); l1,h1=norm(Dk,R,T); return (Dk-X-Y+l0,Dk-X-Y+h0),(Z-X-Y+l1,Z-X-Y+h1)
for i,j in ((6,7),(6,8),(7,8)):
    k=({6,7,8}-{i,j}).pop()
    for co,w in (('q','Q'),('h','Q'),('h','pelna')):
        d=lambda *h:D[n(*h)][co]['D'][w]; e=lambda *h:I[n(*h)][co]['wektory'][w]
        a,b=zakres(d(k),d(i,k),d(j,k),d(6,7,8),e(i,j),e(6,7,8))
        # przeciecie z #2935 dla 00
        A,B,C,R=d(i),d(j),d(i,j),e(i,j); base=C+R-A-B; g=2*s(C*R); cap=2*s(A*B)
        luz=2*(s(A*e(j,k))+s(B*e(i,k))+s(e(i,k)*e(j,k)))
        stare=(max(-cap,base-g)-luz,min(cap,base+g)+luz); p=(max(a[0],stare[0]),min(a[1],stare[1]))
        f=lambda v:f'[{v[0]:.3f},{v[1]:.3f}]'+(' PEWNY' if v[0]*v[1]>0 else '')
        print(f'H{i}+H{j} {co} {w} tlo H{k}: 00 nowe {f(a)} razem {f(p)} | 11 {f(b)}')
g=np.random.default_rng(4); zle=0; E=lambda u,v=None:float((u*(u if v is None else v)).sum(-1).mean())
for _ in range(5000):
    x=g.standard_normal((8,20,3))*g.exponential(1,(8,1,1)); x=x-x[0]
    r=x[3]-x[1]-x[2]; r1=x[5]-x[1]-x[4]; r2=x[6]-x[2]-x[4]; t=x[7]-x[1]-x[2]-x[4]-r-r1-r2
    a,b=zakres(E(x[4]),E(x[5]),E(x[6]),E(x[7]),E(r),E(t)); m=1e-9*(1+sum(E(v) for v in x))
    v0=2*E(x[5]-x[4],x[6]-x[4]); v1=2*E(x[7]-x[6],x[7]-x[5])
    zle+=not(a[0]-m<=v0<=a[1]+m and b[0]-m<=v1<=b[1]+m)
print('losowe naruszenia',zle)
