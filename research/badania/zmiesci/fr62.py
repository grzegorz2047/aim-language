import json,hashlib,subprocess,sys,math
from pathlib import Path
from collections import Counter
sys.path.insert(0,'.')
from tools.qwen4 import sycl_series62 as s, sycl_protocol57 as p
O=Path('E:/AIM/results/dev6.62'); h=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
m=json.loads((O/'full/freeze.json').read_bytes()); pl=m['plan']
print('plan',p.plan_digest(pl)==m['plan_sha256']=='9343d08b284fe35014746536bd77566b390932642767f737eabc014814e538b2'); s.check_plan(pl,m['plan_sha256'])
bad=[f for f,v in m['source_hashes'].items() if h(f)!=v]; print('zrodla',len(m['source_hashes']),'zmienione',bad)
nc=[]
for f in m['source_hashes']:
    if not Path(f).is_absolute():
        b=subprocess.run(['git','-C','<dom>/Documents/<projekt>/aim','show','9722c2f:'+Path(f).as_posix()],capture_output=True).stdout
        if b.replace(b'\r\n',b'\n')!=Path(f).read_bytes().replace(b'\r\n',b'\n'): nc.append(f)
print('rozne od commita',nc)
J=pl['jobs']; print('porzadki w polowkach',[len({tuple(j['arm'] for j in J[3*b:3*b+3]) for b in r}) for r in(range(6),range(6,12))],'kolejnosc dlugosci',[Counter(tuple(J[3*b]['lengths']) for b in r) for r in(range(6),range(6,12))])
R=Path('E:/AIM/results')
for n,o in((32,'dev6.33/auditA.json'),(200,'dev6.33/history/auditA.json')):
    a=json.loads((R/o).read_bytes())['runs'][0]; r=pl['references'][str(n)]; print(n,'odpowiedz jak w dawnych seriach: tokeny',a['tokens']==r['tokens'],'logity po pierwszym',a['logits_sha256'][1:]==r['logits_sha256'][1:],'pierwszy',a['logits_sha256'][0]==r['logits_sha256'][0],'KV',a['kv_sha256'][-1]==r['final_kv_sha256'])
for f,v in m['history'].items():
    d=json.loads((O/'history/v3'/(f+'.json')).read_bytes()); print(f,h(O/'history/v3'/(f+'.json'))==v,d['retrospective']['decision'],[round(x['adjusted_speed'],3) for x in d['retrospective']['by_length'].values()])
