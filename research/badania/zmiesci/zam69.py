# Niezalezna kontrola zamrozenia 6.69: sumy, pliki, reguly par na sztucznych danych
import sys,json,hashlib; sys.path.insert(0,'.')
from pathlib import Path
from copy import deepcopy
h=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
m=json.loads(Path('E:/AIM/results/dev6.69/freeze.json').read_bytes())
print('zrodla zmienione:',[f for f,d in m['source_hashes'].items() if h(f)!=d],'z',len(m['source_hashes']))
print('pliki zmienione:',[f for f,d in m['files'].items() if h(f)!=d],'z',len(m['files']))
from tools.qwen4 import sycl_pairs69 as q, sycl_series69 as z, sycl_protocol57 as p
print('plany:',{k:p.plan_digest(v)==m['plan_sha256'][k] for k,v in m['plans'].items()}); q.check_plan(m['plans']['pairs'],m['plan_sha256']['pairs']); z.check_plan(m['plans']['full'],m['plan_sha256']['full'],m['dll'])
pl=m['plans']['pairs']; print(pl['memory_rule'],[(j['arm'],j['lengths'][0]) for j in pl['jobs']])
from tests.test_sycl_pairs69 import PairsTests,runs_for,set_decode
M=1<<20
def proba(nazwa,B,C,ns=None):
    t=PairsTests(); t.setUp(); b=iter(B); c=iter(C)
    for r in t.rows:
        r['peak_bytes']=next(b) if r['arm']=='B' else next(c)
        if ns:
            for run in runs_for(r,ns[0]):
                x=sum(run['step_ns'])//2
                set_decode(run, round(x*ns[1]) if r['arm']=='C' else x)
    try: w=t.evaluate(); print(nazwa,'->',w['decision'],w['saved_bytes']/M,w['min_b_minus_max_c_bytes']/M,{k:round(v['ratio'],5) for k,v in w['by_length'].items()})
    except ValueError as e: print(nazwa,'-> STOP',e)
proba('min-max rowno 10',[650*M]*6,[640*M]*6)
proba('min-max 10 bez bajta',[650*M]*5+[650*M-1],[640*M]*6)
proba('max-max 10 bez bajta',[650*M-1]*6,[640*M]*6)
proba('3,2% wolniej na 32',[660*M]*6,[640*M]*6,(32,1.0331))
proba('3,2% wolniej na 200',[660*M]*6,[640*M]*6,(200,1.0331))
proba('2,9% wolniej na 200',[660*M]*6,[640*M]*6,(200,1.0299))
proba('wolniej i pamiec krucha',[650*M]*5+[649*M],[640*M]*6,(32,1.05))
