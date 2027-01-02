import json,re,collections,numpy as np
from pathlib import Path
D=Path('E:/AIM/results/dev6.59'); A='DAIN2'
for m in('q3','q35','olmo_i'):
    R=[json.loads((D/f'gpu/{i:02}-{m}.json').read_bytes()) for i in range(12)]; pk=R[0]['packets']
    for bi,B in enumerate((1,16)):
        T=[]
        for r in R:
            rec=next(q for q in r['records'] if q['batch']==B)
            x=np.array([[next(q['event_ns'] for q in row if q['mode']==k) for k in range(5)] for row in rec['rounds']],float); T.append(x)
        T=np.array(T); lg=np.log(T)
        f=lambda a,b:(lg[:,:,b]-lg[:,:,a]).mean(1)      # szybkosc a wzgledem b, na proces
        def ci(v,t=2.200985): s=v.std(ddof=1)/12**.5; return [round(float(np.exp(v.mean()+k*t*s)),3) for k in(0,-1,1)]
        med=np.median(T,(0,1)); print(m,'B',B,T.shape,'mediana ms',dict(zip(A,np.round(med/1e6,3))),'GB/s',dict(zip(A,[round(p/t,1) for p,t in zip(pk,med)])))
        print('   I/A',ci(f(2,1)),'N/A',ci(f(3,1)),'I/N',ci(f(2,3)),'A/D',ci(f(1,0)),'A2/A',ci(f(4,1)),'SD(A2/A)',round(float(f(4,1).std(ddof=1)),4),'SD(I/A)',round(float(f(2,1).std(ddof=1)),3),'| I/A z median procesow',np.round(np.median(T[:,:,1],1)/np.median(T[:,:,2],1),2))
        if B==1: print('   mediana A w procesach ms',np.round(np.median(T[:,:,1],1)/1e6,2),'10% A',round(np.quantile(T[:,:,1],.1)/1e6,3),'90%',round(np.quantile(T[:,:,1],.9)/1e6,3))
t=(D/'ir/resident59.ll').read_text(errors='replace'); fn=re.split(r'\n(?=define )',t)[1:]
for x in fn:
    n=re.search(r'@("?[^"(]+)',x)[1]; g=len(re.findall(r'= load i32, ptr addrspace\(1\)|= load i32, ptr addrspace\(4\)',x)); fl=len(re.findall(r'= load float',x))
    if g>3: print(n[-95:],'odczyty i32',g,'float',fl,'skoki',x.count('br i1'),'fma',len(re.findall(r'call .*fma',x)))
