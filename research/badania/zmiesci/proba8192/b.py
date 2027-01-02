import json,math
R='E:/AIM/results/'
G=2**30
r55=json.load(open(R+'dev6.55/results.json')); 
print({k:(v if not isinstance(v,(dict,list)) else type(v).__name__) for k,v in r55.items()})
def show(o,d=0,p=''):
    if isinstance(o,dict):
        for k,v in o.items():
            if isinstance(v,(int,float,str)) : print(p+k,v)
            elif d<3 and k not in('olmo_i','q35','ranges','samples'): show(v,d+1,p+k+'.')
if isinstance(r55.get('models'),dict): show(r55['models'].get('q3'),0)
w={'mlp.down_proj':1793064960,'mlp.gate_proj':1793064960,'mlp.up_proj':1793064960,'self_attn.k_proj':188743680,'self_attn.v_proj':188743680,'self_attn.o_proj':754974720,'self_attn.q_proj':754974720,'embedding':777912320}
other=8044936192-sum(w.values()); print('other',other)
r=json.load(open(R+'dev6.56/results.json'))['models']['q3']['roles']
for m in ('aim_8x64','hybrid_8x64'):
  for sel in (('fit_bytes',),('test_bytes',),('fit_bytes','test_bytes')):
    ra={k:sum(r[k][s][m] for s in sel)/sum(r[k][s]['dense'] for s in sel) for k in w}
    pr=sum(w[k]*ra[k] for k in w if k!='embedding'); e=w['embedding']
    print(m,sel,'proj',(pr+e+other)/G,'all',(pr+e*ra['embedding']+other)/G, 'emb ratio',ra['embedding'])
kv=2*1024*36*4; print('kv/token',kv,kv/1024,'8192:',kv*8192/G)
B=.3*G
for n,x in (('raw',7.492430686950684),('proj',5.886),('all',5.713)):
    print(n,'total8192',x+2.25+.3,'maxtok@9.0/.3',int((9-x-.3)*G/kv),'no buffers',int((9-x)*G/kv),'budget left for buffers',9-x-2.25)
