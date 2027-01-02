# sycl_statistics62.summarize kontra niezalezny rachunek v3 (v3proba.py) na dawnych seriach
import sys,json,math,numpy as np
from pathlib import Path
sys.path.insert(0,'E:/AIM/work/dev6/aim-work-25.0-dev6.62')
from tools.qwen4 import sycl_statistics62 as q
exec(open(Path(__file__).with_name('v3proba.py'),encoding='utf8').read().split('D={}')[0])
mx=0; zg=0; ile=0
for ver in('dev6.47b','dev6.49-integrated-18'):
    att={}
    for f in sorted((Path('E:/AIM/results')/ver/'paired').glob('*-??.json')):
        d=json.loads(f.read_bytes())
        for c in d['requests']:
            ts=[r['step_ns'] for r in c['runs'][2:]]; i,k,u=(b-a for a,b in zip(c['cpu_start'],c['cpu_end']))
            att.setdefault((d['block'],d['attempt']),{})[d['arm'],c['length']]=([sum(t[1:]) for t in ts],[t[0] for t in ts],[sum(t) for t in ts],1-i/(k+u))
    good=[k for k in sorted(att) if all(v[3]<=.4 for v in att[k].values())]
    for sp,st in((100,100),(110,100),(125,100),(130,100),(140,100),(100,130),(100,200)):      # % czasu kroku i pierwszego tokenu C
        B=[{a:{n:dict(tokens_s=math.prod(x*(sp if a=='C' else 100) for x in att[k][a,n][0]),ttft_ns=math.prod(x*(st if a=='C' else 100) for x in att[k][a,n][1]),elapsed_ns=math.prod(x*100 for x in att[k][a,n][2])) for n in(32,200)} for a in('A','A2','C')} for k in good]
        z=q.summarize(B); o=[]
        for n in(32,200):
            L=lambda m,s:np.array([[s*math.log(b[a][n][m])/2 for a in('A','A2','C')] for b in B]); g,tt=L('tokens_s',-1),L('ttft_ns',1)
            v,h,u,ok=v3(g,tt); r=z['by_length'][str(n)]; c=r['v2'] if 'v2' in r else z['v2']['by_length'][str(n)]['comparisons']
            his=(r['adjusted_speed'],min(x for y in r['half_ratios'].values() for x in y),max(c['ttft_ns'][p]['upper95'] for p in('C_vs_A','C_vs_A2')))
            mx=max(mx,*[abs(a-math.exp(b)) for a,b in zip(his,(v,h,u))]); ile+=1; zg+=(r['decision']=='within_limits')==bool(ok); o.append((n,np.round(his,3).tolist(),r['decision'],list(r['checks'].values())))
        print(ver,'krok C',sp,'% pierwszy token',st,'% ->',z['decision'],o)
print('najwieksza roznica liczb',mx,'zgodne decyzje',zg,'z',ile)
