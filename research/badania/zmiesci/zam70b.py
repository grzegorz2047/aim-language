import sys,json,hashlib; sys.path.insert(0,'.')
from pathlib import Path
h=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
F=Path('E:/AIM/results/dev6.70/freeze.json'); m=json.loads(F.read_bytes()); o=json.loads(Path('E:/AIM/results/dev6.69/freeze.json').read_bytes())
print('manifest',h(F),'commit',m['commit'],'DLL',m['dll'][:8],'limity',m['limits_s'])
print('zrodla zmienione',[f for f,d in m['source_hashes'].items() if h(f)!=d],'z',len(m['source_hashes']),'| pliki',[f for f,d in m['files'].items() if h(f)!=d],'z',len(m['files']))
print('pliki 6.69 te same',all(m['files'].get(f)==d for f,d in o['files'].items()),'| zrodla 6.69 zmienione',[f for f,d in o['source_hashes'].items() if m['source_hashes'].get(f)!=d])
from tools.qwen4 import sycl_pairs70 as q, sycl_series69 as z, sycl_protocol57 as p, sycl_head70 as g, sycl_series62 as v
print('glowica',p.plan_digest(m['head'])==m['head_sha256'],m['head']==g.plan())
for k,r in m['routes'].items():
    print(k,'tryb',r['mode'],p.plan_digest(r)==m['route_sha256'][k],{n:p.plan_digest(x)==r['plan_sha256'][n] for n,x in r['plans'].items()})
    q.check_plan(r['plans']['pairs'],r['plan_sha256']['pairs']); z.check_plan(r['plans']['full'],r['plan_sha256']['full'],m['dll'])
a,b=(m['routes'][k]['plans'] for k in 'ab'); w=lambda x:{k:y for k,y in x.items() if k!='argv_sha256'}
print('trasy rowne poza komenda',all(w(a[n])==w(b[n]) for n in a)); pl=a['pairs']; print('pary',''.join(j['arm'] for j in pl['jobs']),[j['lengths'][0] for j in pl['jobs']],pl['scored_indices'],pl['memory_rule'],pl['speed_floor'],pl['min_saved_bytes']/2**20)
f62=json.loads(Path('E:/AIM/results/dev6.62/full/freeze.json').read_bytes())['plan']; print('v3 inne niz 6.62:',[k for k in a['full'] if a['full'][k]!=f62.get(k)])
