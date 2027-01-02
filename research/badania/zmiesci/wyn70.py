# Niezalezne przeliczenie bramek 4-6 Dev6.70 z surowych plikow. Bez kodu Codexa.
import json,hashlib,math,numpy as np
from pathlib import Path
E=Path('E:/AIM/results'); D=E/'dev6.70'; J=lambda f:json.loads(Path(f).read_bytes()); M=1<<20
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest(); g=lambda x:math.exp(sum(map(math.log,x))/len(x))
W=Path('E:/AIM/work/dev6/aim-work-25.0-dev6.70'); m=J(D/'freeze.json')
print('manifest',sha(D/'freeze.json')[:8],'raport par',sha(D/'pairs/report.json')[:8],'zrodla zmienione',sum(sha(f if Path(f).is_absolute() else W/f)!=d for f,d in m['source_hashes'].items()),'pliki',sum(sha(f)!=d for f,d in m['files'].items()))
# glowica
r=J(D/'head/row-00.json'); h=r['head_data']; u=h['runs']; sk=8*(1+len(h['warmup']['ends_ns'])); O=(['dense','69','a','b','b','a','69','dense'],['dense','69','b','a','a','b','69','dense'])
print('glowica: wywolan',len(u),'rozgrzewka s',round(h['warmup']['elapsed_ns']/1e9,2),'cykli',len(h['warmup']['ends_ns']),'kolejnosc',all(x[0]==O[(i//8)%2][i%8] for i,x in enumerate(u)),'rozne wyniki',len({x[3] for x in u}),'oceniane',len(u)-sk,'szczyt',round(r['peak_bytes']/M,1))
for k in ('69','dense','a','b'):
    t=np.array([x[2]-x[1] for x in u[sk:] if x[0]==k]); w=np.array([x[2]-x[1] for x in u[8:sk] if x[0]==k]); print('  ',k,len(t),'mediana us',np.median(t)/1e3,'polowki',np.median(t[:200])/1e3,np.median(t[200:])/1e3,'p5/p95',[round(x/1e3,1) for x in np.percentile(t,[5,95])],'poczatek rozgrzewki',np.median(w[:200])/1e3)
# zgodnosc
a=J(D/'audit/row-00.json'); t=np.memmap(E/'sycl-opt-in/wagi próbne/extra.bin','<u2','r',offset=273152,shape=(576,49152))
print('kolumny',sum(hashlib.sha256(np.ascontiguousarray(t[:,p['first']:p['first']+p['n']]).tobytes()).hexdigest()==p['sha256'] for p in a['column_proofs']),'z 192',sorted(p['first'] for p in a['column_proofs'])==list(range(0,49152,256)))
w={(c['name'],c['length']):c for f in ('dev6.45/native.json','dev6.48/extra-native.json') for c in J(E/f)['cases']}
print('przypadki',sum(c['tokens']==(b:=w[c['name'],c['length']])['tokens'] and c['logits']==b['logits_sha256'] and c['kv']==b['kv_sha256'] and c['full_prefill_sha256']==b['prefill_sha256'] for c in a['cases']),'z',len(a['cases']),len(w),'kroki',sum(len(c['tokens']) for c in a['cases']),'DLL',a['artifact_sha256'][:8],'szczyt',round(a['peak_bytes']/M,2))
# pary
pl=m['routes']['b']['plans']['pairs']; R=[J(D/f'pairs/row-{i:02d}.json') for i in range(16)]; ref=pl['references']
print('kolejnosc',all((r['arm'],r['block'],[c['length'] for c in r['cases']])==(k['arm'],k['block'],k['lengths']) for r,k in zip(R,pl['jobs'])),'wiersz=proces',all(all(r[k]==v for k,v in J(D/f'pairs/child-{i:02d}.json').items()) for i,r in enumerate(R)),'szczyt po wyjsciu',all(r['peak_bytes']==J(D/f'pairs/post-{i:02d}.json')['peak_ws'] for i,r in enumerate(R)),'odpowiedzi',sum(all(x[k]==ref[str(c['length'])][k] for k in ('prompt_ids','tokens','logits_sha256','final_kv_sha256')) for r in R for c in r['cases'] for x in c['runs']))
S=R[4:]
for n,q in (('WS',{s:[r['peak_bytes']/M for r in S if r['arm']==s] for s in 'BC'}),('commit',{s:[J(D/f"pairs/post-{r['index']:02d}.json")['peak_commit']/M for r in S if r['arm']==s] for s in 'BC'})): print(n,{s:[round(x,2) for x in v] for s,v in q.items()},'max-max',round(max(q['B'])-max(q['C']),3),'min-max',round(min(q['B'])-max(q['C']),3))
T={}; F0={}; cpu=[]
for r in R:
    for c in r['cases']:
        x=c['runs'][2:]; T[r['arm'],c['length'],r['block']]=g([sum(y['step_ns'][1:]) for y in x]); F0[r['arm'],c['length'],r['block']]=g([y['step_ns'][0] for y in x]); i,k,v=[e-s for s,e in zip(c['cpu_start'],c['cpu_end'])]; cpu.append(100*(k+v-i)/(k+v))
print('CPU max %',round(max(cpu),2))
for n in (32,200):
    q=[T['B',n,b]/T['C',n,b] for b in range(2,8)]; l=np.log(q); H=2.015*l.std(ddof=1)/6**.5
    print(n,{s:round(55e9/g([T[s,n,b] for b in range(2,8)]),2) for s in 'BC'},'C/B',round(g(q),5),'90% CI',round(math.exp(l.mean()-H),4),round(math.exp(l.mean()+H),4),'pary',[round(x,3) for x in q],'rozgrzewka',[round(T['B',n,b]/T['C',n,b],3) for b in (0,1)],'TTFT',round(g([F0['C',n,b]/F0['B',n,b] for b in range(2,8)]),3)); print('    tok/s kolejno',[(r['arm'],round(55e9/T[r['arm'],n,r['block']])) for r in R])
for q in ('head','audit','pairs','full'): z=J(D/q/'gpu-review.json'); print(q,z['complete'],z['restored'],z['no_standby'],z['start'][11:19],z['end'][11:19])
