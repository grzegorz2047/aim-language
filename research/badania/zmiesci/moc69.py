import json,math,numpy as np
from pathlib import Path
D=Path('E:/AIM/results/dev6.62/full'); s=[r for r in (json.loads(f.read_bytes()) for f in sorted(D.glob('row-*.json'))) if r['phase']=='series' and r['attempt']!=4]
v={}
for r in s:
    for c in r['cases']:
        T=[q['step_ns'] for q in c['runs'][2:]]; v.setdefault((r['arm'],c['length']),[]).append((-np.mean([math.log(sum(t[1:])) for t in T]),np.mean([math.log(t[0]) for t in T])))
v={k:np.array(x) for k,x in v.items()}; g=np.random.default_rng(69); N=20000; t1,t2=1.7958848,2.2009852
sd={}
for n in(32,200):
    for k,nm in((0,'szybkosc'),(1,'pierwszy')):
        a=(v['A2',n]-v['A',n])[:,k].std(ddof=1); d=np.diff(v['C',n][:,k]); c=(d-0).std(ddof=1); ca=(v['C',n]-v['A',n])[:,k].std(ddof=1)
        sd[n,k]=(a,c,ca); print(n,nm,'rozrzut % A2-A',round(100*a,2),'C sasiednie trojki',round(100*c,2),'C-A',round(100*ca,2))
def symul(r,skala):
    ok3=ok=np.ones(N,bool); 
    for n in(32,200):
        x={k:max(sd[n,k][:2])*skala/2**.5 for k in(0,1)}
        for k in(0,1):
            P,Q,C=(g.normal(0,x[k],(N,12)) for _ in range(3)); C=C+(math.log(r) if k==0 else 0)
            f=[C-P,C-Q]; m=np.array([y.mean(1) for y in f]); e=np.array([y.std(1,ddof=1) for y in f])/12**.5
            if k==0:
                c=Q-P; pen=-2*t2*c.std(1,ddof=1)/12**.5; h=np.array([[y[:,:6].mean(1),y[:,6:].mean(1)] for y in f]).min((0,1))
                ok3=ok3&((m-t1*e).min(0)+pen>=math.log(.99))&(h>=math.log(.99)); ok=ok&(m.min(0)>=math.log(.99))&((m-t1*e).min(0)>=math.log(.97))
            else:
                ok3=ok3&((m+t1*e).max(0)<=0); ok=ok&(m.max(0)<=math.log(1.03))
    return round(100*ok3.mean(),1),round(100*ok.mean(),1)
for r in (1.02,1.013,1.0,.98,.97,.95,.9): print('prawdziwa szybkosc',r,'| v3 przechodzi %, nowe zasady % (szum maks.)',symul(r,1),'(szum 1/2)',symul(r,.5))
