# Zasady v3 na dawnych seriach oraz przy sztucznie spowolnionym C
import json,math,numpy as np
from pathlib import Path
T95,T975=1.7958848187036691,2.200985160082949; rng=np.random.default_rng(63)
def v3(g,tt):   # g: log tok/s, tt: log TTFT, [..,12,3] A,A2,C ; zwraca spelnione dla jednej dlugosci
    k=12**.5; m=lambda x:x.mean(-1); s=lambda x:x.std(-1,ddof=1)
    e=[g[...,2]-g[...,j] for j in(0,1)]; low=np.minimum(*[m(x)-T95*s(x)/k for x in e])
    c=g[...,1]-g[...,0]; val=low-2*T975*s(c)/k
    half=np.min([m(x[...,h]) for x in e for h in(slice(0,6),slice(6,12))],0)
    u=np.maximum(*[m(tt[...,2]-tt[...,j])+T95*s(tt[...,2]-tt[...,j])/k for j in(0,1)])
    L=math.log(.99); return val,half,u,(val>=L)&(half>=L)&(u<=0)
D={}
for ver in('dev6.47b','dev6.49-integrated-18'):
    att={}
    for f in sorted((Path('E:/AIM/results')/ver/'paired').glob('*-??.json')):
        d=json.loads(f.read_bytes())
        for c in d['requests']:
            ts=[r['step_ns'] for r in c['runs'][2:]]; i,k,u=(b-a for a,b in zip(c['cpu_start'],c['cpu_end']))
            att.setdefault((d['block'],d['attempt']),{})[d['arm'],c['length']]=(sum(math.log(55e9/sum(t[1:])) for t in ts)/2,sum(math.log(t[0]) for t in ts)/2,1-i/(k+u))
    good=[k for k in sorted(att) if all(v[2]<=.4 for v in att[k].values())]
    for n in(32,200):
        G=np.array([[att[k][a,n][:2] for a in('A','A2','C')] for k in good]); g,tt=G[...,0],G[...,1]; D[ver,n]=g,tt
        val,h,u,ok=v3(g,tt); print(ver,n,'wartosc',round(math.exp(val),3),'polowki min',round(math.exp(h),3),'TTFT gorna',round(math.exp(u),3),'spelnia',bool(ok))
print('Ta sama zmiennosc, ale prawdziwa szybkosc C/A ustawiona sztucznie (TTFT pominiety): udzial serii, ktore przechodza')
for (ver,n),(g,tt) in D.items():
    out=[]
    for r in(.95,.97,.98,.99,1.0,1.03,1.05,1.1,1.2):
        x=g-g.mean(1,keepdims=True); ids=rng.integers(0,12,(4000,12)); b=(g-g[:,:2].mean(1,keepdims=True)); b=b-b.mean(0); b[:,2]+=math.log(r)
        out.append((r,round(float(v3(b[ids],np.zeros((4000,12,3)))[3].mean()),3)))
    print(ver,n,out)
