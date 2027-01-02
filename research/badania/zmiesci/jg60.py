import json,numpy as np,collections
from pathlib import Path
D=Path('E:/AIM/results/dev6.60'); th={'q3':.385,'q35':.380,'olmo_i':.657}
ord_=[r[::-1] and r for r in []]
gm=lambda v: float(np.exp(np.mean(v)))
wins=collections.Counter(); left=right=0; ncyc=0; n=0; states=collections.Counter()
def load(f):
    r=json.loads(f.read_bytes()); o={}
    for q in r['records']:
        cyc=[]
        for c in q['cycles']:
            t=np.array([[next(e['event_ns'] for e in row if e['mode']==k) for k in range(5)] for row in c['rounds']])/1e6
            cyc.append((c['left']['event_ns']/1e6,c['right']['event_ns']/1e6,t))
        o[q['batch'],q['pad']]=cyc
    return r,o
for L in 'JG':
  for m in th:
    P=[load(D/f'gpu/{i:02}-{L}-{m}.json') for i in range(12)]
    for key in sorted(P[0][1]):
        rat=[];st=collections.defaultdict(list)
        for r,o in P:
            lg=np.log(np.concatenate([c[2] for c in o[key]])); s=lambda a,b:(lg[:,b]-lg[:,a]).mean()
            v=(s(2,1),s(2,3),s(4,1),s(1,0)); rat.append(v); wins[L,key[0],'>A']+=v[0]>0; wins[L,key[0],'>I']+=v[1]>0; n+=1
            for a,b,t in o[key]:
                ncyc+=1; left+=a>th[m]; right+=b>th[m]
                k='szybki' if a<=th[m] and b<=th[m] else 'wolny' if a>th[m] and b>th[m] else 'przejscie'; states[k]+=1
                l=np.log(t); st[k].append(((l[:,1]-l[:,2]).mean(),(l[:,3]-l[:,2]).mean(),(l[:,0]-l[:,1]).mean()))
        rat=np.array(rat); h=2.200985*rat.std(0,ddof=1)/12**.5; e=np.exp(rat.mean(0))
        med=np.median(np.concatenate([c[2] for _,o in P for c in o[key]]),0)
        print(f"{L} {m:6} B{key[0]:<2}+{key[1]:<2} ms D,A,{L},I {np.round(med[:4],3)} | {L}/A {e[0]:.3f} [{np.exp(rat.mean(0)-h)[0]:.3f},{np.exp(rat.mean(0)+h)[0]:.3f}] {L}/I {e[1]:.3f} A2/A {e[2]:.3f} A/D {e[3]:.3f} | cykle", {k:(len(v),[round(gm([x[j] for x in v]),3) for j in range(3)]) for k,v in st.items()})
print('zwyciestwa procesow',dict(wins),'z',n,'znaczniki ponad progiem lewy/prawy',left,right,'z',ncyc,dict(states))
for L in 'JG':
    r,o=load(D/f'pilot/00-{L}-down.json')
    for key,c in sorted(o.items()):
        l=np.log(np.concatenate([x[2] for x in c])); t=np.exp(l); print('down',L,key,'ms',np.round(np.median(t,0),3),f'{L}/A',round(gm(l[:,1]-l[:,2]),3),'wygrane rundy',int((l[:,2]<l[:,1]).sum()),'z',len(l),'A/D',round(gm(l[:,0]-l[:,1]),3))
