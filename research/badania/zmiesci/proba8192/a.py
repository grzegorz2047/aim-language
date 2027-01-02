import json
R='E:/AIM/results/'
t={}
for i in range(3):
    h=json.load(open(R+f'dev6.55/q3_{i}.header',encoding='utf8')); h.pop('__metadata__',0)
    for k,v in h.items(): t[k]=(v['dtype'],v['shape'],v['data_offsets'][1]-v['data_offsets'][0])
G=2**30
tot=sum(v[2] for v in t.values()); print('total',tot,tot/G,len(t),{v[0] for v in t.values()},'lm_head' , [k for k in t if 'lm_head' in k])
from collections import defaultdict
d=defaultdict(int); sh={}
for k,v in t.items():
    p=k.split('.'); r='.'.join(p[3:-1]) if 'layers' in k else k
    d[r]+=v[2]; sh[r]=v[1]
for r in d: print(r,sh[r],d[r],round(d[r]/G,4))
r=json.load(open(R+'dev6.56/results.json'))
def walk(o,p='',dep=0):
    if isinstance(o,dict):
        for k,v in o.items():
            if isinstance(v,(dict,list)):
                if dep<3: print('  '*dep+str(k),type(v).__name__,len(v)); 
                if dep<3 and k not in('olmo_i','q35'): walk(v,p+'/'+k,dep+1)
            elif dep<3: print('  '*dep+k,v)
walk(r)
print(json.dumps(r['models']['q3'],indent=0)[:6000])
