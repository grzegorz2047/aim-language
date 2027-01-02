# Niezalezne przeliczenie bramek 3 i 4 Dev6.69 z surowych plikow. Bez kodu Codexa.
import json,hashlib,math,numpy as np
from pathlib import Path
E=Path('E:/AIM/results'); D=E/'dev6.69'; J=lambda f:json.loads(Path(f).read_bytes()); M=1<<20
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest(); g=lambda x:math.exp(sum(map(math.log,x))/len(x))
m=J(D/'freeze.json'); print('manifest',sha(D/'freeze.json')[:8],'raport par',sha(D/'pairs/report.json')[:8],'zrodla zmienione',sum(sha((Path('E:/AIM/work/dev6/aim-work-25.0-dev6.69')/f) if not Path(f).is_absolute() else f)!=d for f,d in m['source_hashes'].items()),'pliki zmienione',sum(sha(f)!=d for f,d in m['files'].items()))
# bramka 3
a=J(D/'audit/row-00.json'); t=np.memmap(E/'sycl-opt-in/wagi próbne/extra.bin','<u2','r',offset=273152,shape=(576,49152))
print('kolumny zgodne',sum(hashlib.sha256(np.ascontiguousarray(t[:,p['first']:p['first']+p['n']]).tobytes()).hexdigest()==p['sha256'] for p in a['column_proofs']),'z 192, pokrycie',sorted(p['first'] for p in a['column_proofs'])==list(range(0,49152,256)))
w={(c['name'],c['length']):c for f in ('dev6.45/native.json','dev6.48/extra-native.json') for c in J(E/f)['cases']}
ok=sum(c['tokens']==(b:=w[c['name'],c['length']])['tokens'] and c['logits']==b['logits_sha256'] and c['kv']==b['kv_sha256'] and c['full_prefill_sha256']==b['prefill_sha256'] for c in a['cases'])
print('przypadki',ok,'z',len(a['cases']),'wzorcow',len(w),'kroki',sum(len(c['tokens']) for c in a['cases']),'szczyt',round(a['peak_bytes']/M,2))
# bramka 4
R=[J(D/f'pairs/row-{i:02d}.json') for i in range(12)]; K=m['plans']['pairs']['jobs']; ref=m['plans']['pairs']['references']
print('kolejnosc',all((r['arm'],r['block'],[c['length'] for c in r['cases']])==(k['arm'],k['block'],k['lengths']) for r,k in zip(R,K)),'wiersz=proces',all(all(r[k]==v for k,v in J(D/f'pairs/child-{i:02d}.json').items()) for i,r in enumerate(R)),'szczyt=po wyjsciu',all(r['peak_bytes']==J(D/f'pairs/post-{i:02d}.json')['peak_ws'] for i,r in enumerate(R)))
runs=[(r['arm'],c['length'],x) for r in R for c in r['cases'] for x in c['runs']]
print('odpowiedzi zgodne',sum(all(x[k]==ref[str(n)][k] for k in ('prompt_ids','tokens','logits_sha256','final_kv_sha256')) for _,n,x in runs),'z',len(runs))
pk={s:[r['peak_bytes']/M for r in R if r['arm']==s] for s in 'BC'}; cm={s:[J(D/f"pairs/post-{r['index']:02d}.json")['peak_commit']/M for r in R if r['arm']==s] for s in 'BC'}
for n,q in (('WS',pk),('commit',cm)): print(n,{s:(round(min(v),2),round(max(v),2)) for s,v in q.items()},'maxB-maxC',round(max(q['B'])-max(q['C']),2),'minB-maxC',round(min(q['B'])-max(q['C']),2),'pary',[round(b-c,2) for b,c in zip(q['B'],q['C'])])
T={}; F0={}; cpu=[]
for r in R:
    for c in r['cases']:
        x=c['runs'][2:]; T[r['arm'],c['length'],r['block']]=g([sum(y['step_ns'][1:]) for y in x]); F0[r['arm'],c['length'],r['block']]=g([y['step_ns'][0] for y in x])
        i,k,u=[e-s for s,e in zip(c['cpu_start'],c['cpu_end'])]; cpu.append(100*(k+u-i)/(k+u))
print('CPU max %',round(max(cpu),2),'okien',len(cpu))
for n in (32,200):
    q=[T['B',n,b]/T['C',n,b] for b in range(6)]; l=np.log(q); h=2.015*l.std(ddof=1)/6**.5; v={s:55e9/g([T[s,n,b] for b in range(6)]) for s in 'BC'}
    print(n,{s:round(x,2) for s,x in v.items()},'C/B',round(g(q),4),'bez pary 1',round(g(q[1:]),4),'pary',[round(x,4) for x in q],'90% CI',round(math.exp(l.mean()-h),4),round(math.exp(l.mean()+h),4),'| krok ms +',round(1000/v['C']-1000/v['B'],3),'| TTFT C/B',round(g([F0['C',n,b]/F0['B',n,b] for b in range(6)]),4))
for q in ('audit','pairs'): z=J(D/q/'gpu-review.json'); print(q,z['complete'],z['restored'],z['no_standby'],z['start'][11:19],z['end'][11:19])
