import sys,json,time,hashlib,pathlib,numpy as np
B='<brudnopis>/'
sys.path[:0]=[B+'obwod/research/debugger',B+'etapa/aim-151617-A-fsum-2901-AG-2904',B+'etapa/aim-2904-verification']
from netdbg.model import Config,Model
from netdbg.paths import Paths
import score,oceniacz_ag as ag
c=Config(layers=18,heads=9,groups=3,head=64,width=576,neurons=48,vocab=500,eps=1e-5,theta=1e5)
r=np.random.default_rng(7); w={'model.embed_tokens.weight':r.standard_normal((500,576)),'model.norm.weight':np.ones(576)}
for l in range(18):
    for n,s in(('self_attn.q_proj',(576,576)),('self_attn.k_proj',(192,576)),('self_attn.v_proj',(192,576)),('self_attn.o_proj',(576,576)),('mlp.gate_proj',(48,576)),('mlp.up_proj',(48,576)),('mlp.down_proj',(576,48))): w[f'model.layers.{l}.{n}.weight']=r.standard_normal(s)*(.05 if l<15 else .12)
    for n in('input_layernorm','post_attention_layernorm'): w[f'model.layers.{l}.{n}.weight']=np.ones(576)
m=Model(c,{k:np.ascontiguousarray(v,np.float32) for k,v in w.items()},None,'losowa')
# rejestr w ukladzie z A5.1: 96 wpisow, dev i eval przeplecione wewnatrz typu
reg=[];ids=[]
for k,d,e in(('A',10,20),('B',11,22),('C',11,22)):
    for i in range(d+e):
        reg.append(dict(document_id=f'{k}{i+1:03}',typ=k,rodzina=hashlib.sha256(f'{k}{i}'.encode()).hexdigest(),content_sha256='x',window_sha256='y',n=62,role='dev' if i<d else 'eval')); ids.append([int(t) for t in r.integers(0,500,64)])
dev=[i for i,x in enumerate(reg) if x['role']=='dev']; ev=[i for i,x in enumerate(reg) if x['role']=='eval']
t=time.time()
out=Paths(m).run([ids[i] for i in ev],['L15.H6','L15.H7','L15.H8'],'L17.H0','srednia',groups={'M':['L16.uwaga','L16.MLP'],'reszta':['L15.uwaga','L15.MLP']},fit_rows=[ids[i] for i in dev],rodziny=[reg[i]['rodzina'] for i in ev])
print('debugger',round(time.time()-t,1),'s',out['checks'],out['notes'])
rows=out['wiersze']; print(len(rows),'wierszy; grupy',sorted({tuple(x['components']) for x in rows})); print(sorted(rows[0])); print({k:rows[0][k] for k in score.FIXED},rows[0]['document_id'])
idx=score.draw_indices()
J=lambda x:json.dumps(x).encode()
def proba(nazwa,R,W):
    try: a=score.evaluate(J(R),J(W),idx); a=(a['werdykt'],a['powod'],a['miary'])
    except Exception as e: a=('STOP',str(e))
    try: b=ag.evaluate(R,W); b=(b['code'],b['reason'],b['intervals'])
    except Exception as e: b=('STOP',str(e))
    print('\n'+nazwa,'\n Codex',a[:2],'\n AG   ',b[:2]); return a,b
proba('surowo: rejestr 96 i wszystkie wiersze',reg,rows)
M=[x for x in rows if x['components']==['attn16','ffn16']]
R4=[{k:reg[i][k] for k in('document_id','rodzina','typ','n')} for i in ev]
proba('64 wpisy, wiersze M bez zmiany nazw',R4,M)
named=[dict(x,document_id=reg[i]['document_id']) for i,x in zip(ev,M)]
proba('dodane document_id, pola dodatkowe zostaja',R4,named)
F=[{k:x[k] for k in score.ROW} for x in named]
a,b=proba('pelne przeksztalcenie',R4,F)
for k,v in a[2].items(): print(k,(v['L'],v['U'])==tuple(b[2].get(k,())),round(v['L'],4),round(v['wartosc'],4),round(v['U'],4))
proba('zly rejestr: pole pelna z grupy reszta',R4,[{k:dict(x,document_id=reg[i]['document_id'])[k] for k in score.ROW} for i,x in zip(ev,[x for x in rows if x['components']!=['attn16','ffn16']])])
