# Czy bramki v2 (57 + 62) przeszlyby na dwoch dawnych seriach pelnego SmolLM2?
import json,math,numpy as np
from pathlib import Path
T95,T975=1.7958848187036691,2.200985160082949
rng=np.random.default_rng(62)
for ver in('dev6.47b','dev6.49-integrated-18'):
    p=Path('E:/AIM/results')/ver/'paired'; docs=[json.loads(f.read_bytes()) for f in sorted(p.glob('*-??.json'))]
    att={}
    for d in docs:
        for c in d['requests']:
            ts=[r['step_ns'] for r in c['runs'][2:]]; i,k,u=(b-a for a,b in zip(c['cpu_start'],c['cpu_end']))
            sp=math.sqrt(math.prod(55e9/sum(t[1:]) for t in ts)); tt=math.sqrt(math.prod(t[0] for t in ts))
            meas=sum(map(sum,ts)); gap=(k+u)*100/8-meas; sl=min(31.25e6,meas/10)
            att.setdefault((d['block'],d['attempt']),{})[d['arm'],c['length']]=(sp,tt,100*(1-i/(k+u)),gap/1e6,sl/1e6,d['pid'])
    keys=sorted(att); first=[k for k in keys if k[1]==0]
    hot=[(k,a,n,round(v[2],1)) for k in keys for (a,n),v in att[k].items() if v[2]>40]
    good=[k for k in keys if all(v[2]<=40 for v in att[k].values())]
    gaps=[v for k in keys for v in att[k].values()]
    print('=====',ver,'proby',len(keys),'wazne',len(good),'okna >40%',hot)
    print('okno CPU minus zadania ms: min',round(min(v[3] for v in gaps),1),'max',round(max(v[3] for v in gaps),1),'poza dozwolonym luzem',sum(abs(v[3])>v[4] for v in gaps),'z',len(gaps))
    for n in(32,200):
        g=np.log(np.array([[att[k][a,n][0] for a in('A','A2','C')] for k in good])); tt=np.log(np.array([[att[k][a,n][1] for a in('A','A2','C')] for k in good]))
        c=g[:,1]-g[:,0]; r=T975*c.std(ddof=1)/12**.5; f=lambda x:round(math.exp(x),4)
        low=[f((g[:,2]-g[:,j]).mean()-T95*(g[:,2]-g[:,j]).std(ddof=1)/12**.5) for j in(0,1)]
        hr=[f(g[6:,j].mean()-g[:6,j].mean()) for j in(0,1,2)]
        ttup=[f((tt[:,2]-tt[:,j]).mean()+T95*(tt[:,2]-tt[:,j]).std(ddof=1)/12**.5) for j in(0,1)]
        sd=c.std(ddof=1); s1=g.std(0,ddof=1)
        print(n,'A2/A',f(c.mean()-r),f(c.mean()+r),'stabilne',c.mean()-r>=math.log(.99) and c.mean()+r<=math.log(1.01),'SD pary',round(sd,4),'| dolna C/A,C/A2',low,'| polowki A,A2,C',hr,'| SD proces',np.round(s1,3),'| TTFT gorna C/A',ttup)
        print('   tok/s trojki A',np.round(np.exp(g[:,0]),0).astype(int),'C',np.round(np.exp(g[:,2]),0).astype(int))
def szansa(sd_pair,sd_proc,N=20000):
    c=rng.normal(0,sd_pair,(N,2,12)); m=c.mean(2); r=T975*c.std(2,ddof=1)/12**.5
    a=((m-r>=math.log(.99))&(m+r<=math.log(1.01))).all(1).mean()
    h=rng.normal(0,sd_proc*(2/6)**.5,(N,4)); b=((h>=math.log(.99))&(h<=math.log(1.01))).all(1).mean(); return round(a,3),round(b,3)
print('szansa przejscia przy ZEROWEJ roznicy i zerowym trendzie: (A2/A dla obu dlugosci, cztery kontrole polowek)')
for sp,sc in((.005,.005),(.01,.01),(.015,.02),(.02,.03),(.025,.05)): print('SD pary',sp,'SD procesu',sc,szansa(sp,sc))
