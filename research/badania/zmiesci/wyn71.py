# Niezalezne przeliczenie bramek 7-9 Dev6.71 z surowych plikow. Bez kodu Codexa.
import json,hashlib,math,subprocess,numpy as np
from pathlib import Path
E=Path('E:/AIM/results'); D=E/'dev6.71'; J=lambda f:json.loads(Path(f).read_bytes()); M=1<<20
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest(); g=lambda x:math.exp(sum(map(math.log,x))/len(x))
W=Path('E:/AIM/work/dev6/aim-work-25.0-dev6.71'); m=J(D/'freeze.json'); q=J(D/'pairs-freeze.json'); A='7a54dfabe0bff15c887557a15894dae63b297d4bb7b07cfa9384ae2ff17aa667'
print('manifest',sha(D/'freeze.json')[:8],'raport par',sha(D/'pairs/report.json')[:8],'zmienione po probie:',[f for k in (m['sha256'],q['sources'],q['files']) for f,d in k.items() if sha(f)!=d])
G=['git','-C','<dom>/Documents/<projekt>/aim']; n=z=0
for f,d in m['sha256'].items():
    if Path(f).is_relative_to(W):
        n+=1; t=subprocess.run(G+['show','a7190475:'+Path(f).relative_to(W).as_posix()],capture_output=True).stdout; z+=t.replace(b'\r\n',b'\n')==Path(f).read_bytes().replace(b'\r\n',b'\n')
print('commit = zamrozony kod',z,'z',n)
a=J(D/'audit.json'); t=np.memmap(E/'sycl-opt-in/wagi próbne/extra.bin','<u2','r',offset=273152,shape=(576,49152))
print('kolumny',sum(hashlib.sha256(np.ascontiguousarray(t[:,p['first']:p['first']+p['n']]).tobytes()).hexdigest()==p['sha256'] for p in a['column_proofs']),'z 192',sorted(p['first'] for p in a['column_proofs'])==list(range(0,49152,256)))
w={(c['name'],c['length']):c for f in ('dev6.45/native.json','dev6.48/extra-native.json') for c in J(E/f)['cases']}
print('przypadki',sum(c['tokens']==(b:=w[c['name'],c['length']])['tokens'] and c['logits']==b['logits_sha256'] and c['kv']==b['kv_sha256'] and c['full_prefill_sha256']==b['prefill_sha256'] for c in a['cases']),'z',len(a['cases']),len(w),'kroki',sum(len(c['tokens']) for c in a['cases']),'DLL',a['dll']==A)
for k in ('checks','memory'):
    c=J(D/(k+'-result.json')); o=J(E/'sycl-opt-in-rev2'/(k+'-result.json')); print(k,'dlugosci',[len(x['prompt_ids']) for x in c['completions']],'odpowiedzi jak wczesniej',c['completions']==o['completions'],c['provider'],c['build_status'],'z oryginalem',c['verified_against_original'],'DLL',c['dll_sha256']==A)
print('szczyty MiB (WS, commit)',{k:[round(J(D/(k+'-post.json'))[x]/M,2) for x in ('peak_ws','peak_commit')] for k in ('audit','checks','memory')})
pl=q['plan']; R=[J(D/f'pairs/row-{i:02d}.json') for i in range(16)]; ref=pl['references']
print('kolejnosc',all((r['arm'],r['block'],[c['length'] for c in r['cases']])==(k['arm'],k['block'],k['lengths']) for r,k in zip(R,pl['jobs'])),'wiersz=proces',all(all(r[k]==v for k,v in J(D/f'pairs/child-{i:02d}.json').items()) for i,r in enumerate(R)),'szczyt po wyjsciu',all(r['peak_bytes']==J(D/f'pairs/post-{i:02d}.json')['peak_ws'] for i,r in enumerate(R)),'odpowiedzi',sum(all(x[k]==ref[str(c['length'])][k] for k in ('prompt_ids','tokens','logits_sha256','final_kv_sha256')) for r in R for c in r['cases'] for x in c['runs']),'DLL',{r['arm']+r['artifact_sha256'][:8] for r in R})
S=R[4:]
for n,u in (('WS',{s:[r['peak_bytes']/M for r in S if r['arm']==s] for s in 'BC'}),('commit',{s:[J(D/f"pairs/post-{r['index']:02d}.json")['peak_commit']/M for r in S if r['arm']==s] for s in 'BC'})): print(n,{s:[round(x,2) for x in v] for s,v in u.items()},'min-max',round(min(u['B'])-max(u['C']),3))
T={}; F0={}; cpu={}
for r in R:
    for c in r['cases']:
        x=c['runs'][2:]; k0=(r['arm'],c['length'],r['block']); T[k0]=g([sum(y['step_ns'][1:]) for y in x]); F0[k0]=g([y['step_ns'][0] for y in x]); i,k,v=[e-s for s,e in zip(c['cpu_start'],c['cpu_end'])]; cpu[k0]=100*(k+v-i)/(k+v)
print('CPU >40%',{k:round(v,1) for k,v in cpu.items() if v>40})
for n in (32,200):
    u=[T['B',n,b]/T['C',n,b] for b in range(2,8)]; l=np.log(u); H=2.015*l.std(ddof=1)/6**.5; ok=[b for b in range(2,8) if max(cpu['B',n,b],cpu['C',n,b])<=40]
    print(n,{s:round(55e9/g([T[s,n,b] for b in range(2,8)]),2) for s in 'BC'},'C/B',round(g(u),5),'90% CI',round(math.exp(l.mean()-H),4),round(math.exp(l.mean()+H),4),'pary',[round(x,3) for x in u],'bez CPU>40',len(ok),round(g([u[b-2] for b in ok]),4),'TTFT',round(g([F0['C',n,b]/F0['B',n,b] for b in range(2,8)]),3)); print('    tok/s kolejno',[(r['arm'],round(55e9/T[r['arm'],n,r['block']])) for r in R])
for z in ('','pairs/'): x=J(D/(z+'gpu-review.json')); print(z or 'glowne',x['complete'],x['restored'],x['no_standby'],x['start'][11:19],x['end'][11:19])
