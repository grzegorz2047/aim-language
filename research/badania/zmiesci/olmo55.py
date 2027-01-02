import json,collections,numpy as np
from pathlib import Path
D=Path('E:/AIM/results/dev6.55'); P=json.loads((D/'plan.json').read_bytes())
def load(t): return np.frombuffer((D/t['name']).read_bytes(),'<u2').reshape(t['rows'],t['cols'])
def lit(e,h,w):
    r,c=e.shape; q=e[:r//h*h,:c//w*w].reshape(r//h,h,c//w,w).astype(np.int16); return ((q.max((1,3))-q.min((1,3)))>15).mean()
rt=0; top=0; n=0
for t in P['ranges']:   # wlasny zapis i odczyt kafla
    w=load(t)
    if w.shape[0]%64 or w.shape[1]%8: continue
    q=w.reshape(w.shape[0]//64,64,-1,8); e=(q>>7)&255; b=e.min((1,3),keepdims=True); d=e-b; ok=d.max((1,3),keepdims=True)<=15
    sm=((q>>8)&128)|(q&127); back=((sm&128)<<8)|((b+(d&15))<<7)|(sm&127); rt+=int(((back!=q)&ok).sum()); top=max(top,int(b.max())); n+=q.size
print('slowa',n,'bledy odczytu kafli',rt,'najwyzsza podstawa',top,'(granica 239)')
for role in('self_attn.q_proj','self_attn.k_proj'):
    L=collections.defaultdict(list)
    for t in P['ranges']:
        if t['key']=='olmo_i' and t['role']==role:
            w=load(t); e=(w>>7)&255; f=(w.astype('<u4')<<16).view('<f4').astype(float)
            rn=np.sqrt((f**2).mean(1)); cn=np.sqrt((f**2).mean(0)); L[t['layer']].append((lit(e,64,8),lit(e,8,64),lit(e,1,512),rn.max()/rn.min(),np.median(rn)/rn.min(),cn.max()/cn.min()))
    print(role,'warstwa: doslowne% 64wy x 8we | 8wy x 64we | 1wy x 512we | rozrzut wierszy max/min, med/min | kolumn')
    for l,v in L.items(): print('  ',l,*(np.round(x,1) for x in np.array(v).mean(0)*[100,100,100,1,1,1]))
G=2**30; cap=9.0
for name,raw,pk,kv in(('Qwen3-4B',7.492,5.713,2*1024*36*4),('Qwen3.5-4B',7.834,5.973,2*1024*8*4),('OLMo-2-7B',13.595,10.549,2*4096*32*4)):
    print(name,'KV KiB/token',kv/1024,'| zmiesci tokenow przy 9,0 GiB i 0,3 GiB na bufory: surowy',max(0,int((cap-.3-raw)*G/kv)),'po kompresji',max(0,int((cap-.3-pk)*G/kv)),'| 8192 tok: surowy',round(raw+.3+8192*kv/G,2),'po',round(pk+.3+8192*kv/G,2))
print('zakres rozmiaru modelu, ktory sam przekracza limit i miesci sie po kompresji: mld wag',round((cap-.6)*G/2e9,2),'-',round((cap-.6)*G/2e9/(12.2/16),2))
