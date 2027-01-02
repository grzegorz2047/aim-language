import json,collections,time,numpy as np
from pathlib import Path
t0=time.time(); D=Path('E:/AIM/results/dev6.55'); P=json.loads((D/'plan.json').read_bytes())
R={s['name']:s for s in json.loads((D/'../dev6.56/results.json').read_bytes())['samples']}
def H(c): c=c[c>0]/c.sum(); return float(-(c*np.log2(c)).sum())
def groups(e,h,w):  # e: [wejscia, wyjscia]
    r,c=e.shape; return e.reshape(r//h,h,c//w,w).transpose(0,2,1,3).reshape(-1,h*w)
def stats(g):
    n,k=g.shape; hist=np.bincount((g+np.arange(n)[:,None]*256).ravel(),minlength=n*256).reshape(n,256); p=np.zeros((n,257),np.int32); np.cumsum(hist,1,out=p[:,1:])
    rg=g.max(1)-g.min(1); m={b:np.where(rg<2**b,0,k-(p[:,2**b-1:]-p[:,:-(2**b-1)]).max(1)) for b in(2,3,4)}; return rg,m
acc=collections.defaultdict(lambda:collections.defaultdict(float)); bad=0; nt=0
for t in P['ranges']:
    if t['rows']==32 : continue
    s=R[t['name']]; test=s['test']; w=np.frombuffer((D/t['name']).read_bytes(),'<u2').reshape(t['rows'],t['cols']).T; e=((w>>7)&255).astype(np.int64)
    a=acc[t['key'],t['role']]; W=w.size
    g=groups(e,8,64); rg,m=stats(g); k=512
    hyb=np.minimum.reduce([k+k*b//8+m[b] for b in(2,3,4)]+[np.full(len(g),1024)])
    size=14+4*len(g)+8*-(-W//65536)+int(hyb.sum())
    if s['options']['hybrid_8x64']['bytes']!=size: bad+=1
    nt+=1
    if not test: continue
    a['n']+=W; a['aim']+=int(np.where(rg<16,768,1024).sum())+4*len(g); a['hyb']+=size
    # warianty dla karty: 8 B opisu, wyjatki jako bajty wyrownane do 4 B / 128 B
    for al,name in((4,'gpu4'),(128,'gpu128')): a[name]+=int(np.minimum.reduce([k+k*b//8+(m[b]+al-1)//al*al for b in(3,4)]+[np.full(len(g),1024)]).sum())+8*len(g)
    lit=m[3]>=0
    for cn,cb in(('16x1B',16),('16x2B',32)):
        for al in(4,16):
            ex=704+np.where(m[3]>0,cb+m[3],0); ex=(ex+al-1)//al*al; a[f'c{cn}_al{al}']+=int(np.minimum(ex,1024).sum())+8*len(g)
    a['bez34']+=int(np.where(rg<8,704,np.where(rg<16,768,1024)).sum())+4*len(g)
    q=groups(e,8,8).max(1)-groups(e,8,8).min(1); a['male8x8']+=int(np.where(q<8,88,np.where(q<16,96,128)).sum())+2*len(q)
    a['He']+=W*H(np.bincount(e.ravel(),minlength=256)); a['Hm']+=W*H(np.bincount((w&127).ravel(),minlength=128)); a['Hs']+=W*H(np.bincount((w>>15).ravel(),minlength=2))
    a['wyj3']+=int(m[3].sum()); a['kafle']+=len(g)
print('probek',nt,'niezgodny rozmiar hybrydy',bad)
for key,M in P['models'].items():
    T=collections.defaultdict(float); N=0
    for r,i in M['roles'].items():
        if not i['tiled'] or i['kind']=='table': continue
        a=acc[key,r]; N+=i['weights']
        for f in('aim','hyb','gpu4','gpu128','bez34','male8x8','c16x1B_al4','c16x1B_al16','c16x2B_al16'): T[f]+=i['weights']*8*a[f]/a['n']
        for f in('He','Hm','Hs'): T[f]+=i['weights']*a[f]/a['n']
        T['wyj3']+=i['weights']*a['wyj3']/a['kafle']
    print(key,{f:round(v/N,3) for f,v in T.items()},'entropia razem',round((T['He']+T['Hm']+T['Hs'])/N,3))
v=json.loads((D/'../dev6.56/verified.json').read_bytes()); G=2**30
for k in v: print(k,'tekst hybryda GiB',round(v[k]['estimated_text_bytes']/G,3))
print('czas',round(time.time()-t0))
