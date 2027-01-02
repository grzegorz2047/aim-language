# Niezalezne przeliczenie serii 6.70 z child-NN.json i row-NN.json, bez modulow tools.qwen4
import json,math,hashlib,numpy as np
from pathlib import Path
D=Path('E:/AIM/results/dev6.70/full'); g=lambda n:json.loads((D/n).read_bytes()); h=lambda n:hashlib.sha256((D/n).read_bytes()).hexdigest()
m=g('../freeze.json'); pl=m['routes']['b']['plans']['full']; rep=g('report.json'); rv=g('gpu-review.json')
print('skroty freeze/raport',h('../freeze.json')[:8],h('report.json')[:8],'| zrodla zmienione:',[k for k,v in m['source_hashes'].items() if hashlib.sha256((Path(k) if Path(k).is_absolute() else Path('E:/AIM/work/dev6/aim-work-25.0-dev6.70')/k).read_bytes()).hexdigest()!=v])
print('zasilanie',{k:rv[k] for k in('complete','restored','no_standby','ac','rows','start','end')},'zdarzenia po',rv['after']['events'])
N=len(list(D.glob('row-*.json'))); rows=[g(f'row-{i:02}.json') for i in range(N)]; ch=[g(f'child-{i:02}.json') for i in range(N)]
assert all(r[k]==c[k] for r,c in zip(rows,ch) for k in c); print('procesow',N,'rozne PID',len({r['pid'] for r in rows}),'dodatkowe pliki child',len(list(D.glob('child-*.json')))-N,'niepuste logi',[f.name for f in D.glob('child-*.log') if f.stat().st_size])
ok=0; zle=0; cov=[]; odch=[]; peak={}; v={}
end=0
for r in rows:
    assert r['start_ns']>=end; end=r['end_ns']; peak[r['arm']]=max(peak.get(r['arm'],0),r['peak_bytes'])
    for c,w in zip(r['cases'],r['clocks']):
        n=c['length']; ref=pl['references'][str(n)]
        for q in c['runs']:
            good=all(q[k]==ref[k] for k in('prompt_ids','tokens','logits_sha256','final_kv_sha256')); ok+=good; zle+=not good
        T=[q['step_ns'] for q in c['runs'][2:]]; assert all(len(t)==56 for t in T) and [b-a for a,b in w['spans']]==[sum(t) for t in T]
        L=w['end_ns']-w['start_ns']; cov.append(sum(map(sum,T))/L); i,k,u=(b-a for a,b in zip(c['cpu_start'],c['cpu_end'])); odch.append(((k+u)*100/pl['logical_cpus']-L)/1e6)
        v[r['index'],n]=(sum(math.log(55e9/sum(t[1:])) for t in T)/2,sum(math.log(t[0]) for t in T)/2,sum(math.log(sum(t)) for t in T)/2,100*(k+u-i)/(k+u))
print('odpowiedzi zgodne',ok,'niezgodne',zle,'pokrycie min',round(min(cov),4),'odchylenie okna ms',round(min(odch),1),round(max(odch),1),'szczyt MiB',{a:round(x/2**20,2) for a,x in peak.items()})
s=[r for r in rows if r['phase']=='series']; tr=[s[i:i+3] for i in range(0,len(s),3)]; good=[]
for k,t in enumerate(tr):
    cpu={(r['arm'],n):v[r['index'],n][3] for r in t for n in(32,200)}; mx=max(cpu,key=cpu.get); slot=len(good); want=[j['arm'] for j in pl['jobs'][3*slot:3*slot+3]]
    assert [r['arm'] for r in t]==want and all([c['length'] for c in r['cases']]==pl['jobs'][3*slot]['lengths'] for r in t)
    if cpu[mx]>40: print('odrzucona proba',k+1,mx,round(cpu[mx],2))
    else: good.append({r['arm']:r['index'] for r in t})
print('wazne',len(good),'z',len(tr))
def lic(G):
    N=len(G); t1,t2={12:(1.7958848,2.2009852),13:(1.7822876,2.1788128),14:(1.7709334,2.1603687)}[N]; out={}
    for n in(32,200):
        X=np.array([[v[b[a],n][:3] for a in('A','A2','C')] for b in G]); q=N**.5; e=math.exp; sd=lambda x:x.std(ddof=1)
        sp=[X[:,2,0]-X[:,j,0] for j in(0,1)]; tt=[X[:,2,1]-X[:,j,1] for j in(0,1)]; el=[X[:,2,2]-X[:,j,2] for j in(0,1)]; c=X[:,1,0]-X[:,0,0]
        adj=min(x.mean()-t1*sd(x)/q for x in sp)-2*t2*sd(c)/q
        out[n]=dict(tok=[round(e(x),2) for x in X[:,:,0].mean(0)],ttft_ms=[round(e(x)/1e6,2) for x in X[:,:,1].mean(0)],calosc_ms=[round(e(x)/1e6,1) for x in X[:,:,2].mean(0)],zysk=[round(e(x.mean()),4) for x in sp],skoryg=round(e(adj),4),polowki=round(e(min(x[p].mean() for x in sp for p in(slice(0,6),slice(6,None)))),4),ttft_gora=round(e(max(x.mean()+t1*sd(x)/q for x in tt)),4),A2_A=[round(e(c.mean()+z*t2*sd(c)/q),4) for z in(-1,1)],min_trojka=round(e(min(x.min() for x in sp)),3),calosc=[round(e(x.mean()),3) for x in el])
    return out
for n,o in lic(good).items():
    r=rep['by_length'][str(n)]; print(n,o); print('   raport',r['decision'],round(r['adjusted_speed'],4),{k:[round(x,4) for x in z] for k,z in r['half_ratios'].items()})
print('decyzja raportu',rep['decision'],'v2',rep['v2']['decision'],rep['v2']['with_absolute_controls'],'strict',rep['v2']['strict_eligible'])
al=[{r['arm']:r['index'] for r in t} for t in tr]
if len(al)==14: print('z odrzuconymi wlacznie:',{n:(o['skoryg'],o['ttft_gora']) for n,o in lic(al).items()})
print('tok/s C w trojkach',{n:[round(math.exp(v[b['C'],n][0])) for b in good] for n in(32,200)},'A',{n:[round(math.exp(v[b['A'],n][0])) for b in good] for n in(32,200)})
