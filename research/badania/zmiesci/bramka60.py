import json,numpy as np
from pathlib import Path
D=Path('E:/AIM/results/dev6.59'); jobs=json.loads((D/'gpu-plan.json').read_bytes())['jobs']
W=[]
for n,(i,m) in enumerate(jobs):
    r=json.loads((D/f'gpu/{i:02}-{m}.json').read_bytes())
    for q in r['records']:
        x=np.array([[next(c['event_ns'] for c in row if c['mode']==k) for k in range(5)] for row in q['rounds']])/1e6
        c=np.median(x.reshape(16,10,5),1); W.append((n,m,q['batch'],c,np.median(x,0)))
def dr(c,k): return c[:,k].max()/c[:,k].min()-1
for nm,sel in(('przed (0-22)',lambda n:n<23),('07-q35 (23)',lambda n:n==23),('po (24-35)',lambda n:n>23)):
    for B in(1,16):
        g=[w for w in W if sel(w[0]) and w[2]==B]
        print(nm,'B',B,'rozrzut cykli w procesie, max/mediana %: D',*(round(100*f([dr(w[3],0) for w in g]),1) for f in(max,np.median)),'A',*(round(100*f([dr(w[3],1) for w in g]),1) for f in(max,np.median)),'| liczba procesow D>5%',sum(dr(w[3],0)>.05 for w in g),'A>5%',sum(dr(w[3],1)>.05 for w in g),'z',len(g))
print('miedzy procesami w jednym okresie, max/min-1 median %')
for m in('q3','q35','olmo_i'):
    for B in(1,16):
        o=[]
        for sel in(lambda n:n<23,lambda n:n>23):
            v=np.array([w[4] for w in W if w[1]==m and w[2]==B and sel(w[0])]); o.append(np.round(100*(v.max(0)/v.min(0)-1),1)[:4])
        print(m,B,'D,A,I,N przed',o[0],'po',o[1])
for w in W:
    if w[0] in(23,24,26,30) : print(w[0],w[1],'B',w[2],'D po cyklach',np.round(w[3][:,0],2),'A',np.round(w[3][:,1],2))
print('--- znacznik A przy B=1: poziomy i odrzucenia')
for m in('q3','q35','olmo_i'):
    g=[w for w in W if w[1]==m and w[2]==1]; a=np.array([w[4][1] for w in g if w[0]<23]); b=np.array([w[4][1] for w in g if w[0]>23]); t=(a.min()*b.max())**.5
    bad=[(w[0],int((w[3][:,1]>t).sum())) for w in g]; print(m,'przed',a.min().round(3),a.max().round(3),'po',b.min().round(3),b.max().round(3),'prog',round(t,3),'cykle po zlej stronie przed',sum(16-k for n,k in bad if n<23),'po',sum(k for n,k in bad if n>=23))
print('rozrzut A >10%: B1',[(w[0],round(100*dr(w[3],1))) for w in W if w[2]==1 and dr(w[3],1)>.1],'B16',[(w[0],round(100*dr(w[3],1))) for w in W if w[2]==16 and dr(w[3],1)>.1])
