import sys,math,random,copy,collections,itertools
sys.path.insert(0,'E:/AIM/work/dev6/aim-work-25.0-dev6.57')
from tools.qwen4 import sycl_protocol57 as P
from tests.test_sycl_protocol57 import fixture,set_decode,arguments
def ev(plan,pin,rows):
    try:
        r=P.evaluate(plan,rows,expected_sha256=pin); return r
    except ValueError as e: return 'ValueError: '+str(e)
def d(r): return r if isinstance(r,str) else (r['decision'],r['hot_windows'][:1],r['shifted_controls'],r['noisy_controls'])
# schedule
bad=0; adj=collections.Counter(); mx=collections.Counter()
for s in range(300):
    j=P._schedule(s); cell=collections.Counter()
    prev=collections.Counter()
    for b in range(12):
        t=j[3*b:3*b+3]; cell[(tuple(x['arm'] for x in t),tuple(t[0]['lengths']))]+=1
    if len(cell)!=12: bad+=1
    seq=[x['arm'] for x in j]
    c=collections.Counter(zip(seq,seq[1:]))
    afterC=(c['C','A'],c['C','A2']); mx[abs(afterC[0]-afterC[1])]+=1; adj['CC']+=c['C','C']>0; adj['AA']+=c['A','A']>0
print('seeds with unbalanced perm x length-order cells',bad,'| |n(A after C)-n(A2 after C)| dist',dict(mx),'seeds with C directly after C',adj['CC'],'of 300')
def dec(fn,ns=(32,200)):
    p,k,r=fixture()
    for arm in('A','A2','C'):
        for n in ns: set_decode(r,arm,n,lambda b,a=arm,n=n:fn(a,b,n))
    return p,k,r
# cpu windows
p,k,r=fixture()
for row in r:
    for c in row['cases']:
        s=c['cpu_start']; c['cpu_end']=[s[0]+1,s[1]+1,s[2]]
print('1-tick CPU windows ->',d(ev(p,k,r)))
p,k,r=fixture(); 
for row in r[18:]: row['start_ns']+=10**9*86400*3; row['end_ns']+=10**9*86400*3
print('3-day pause mid-series ->',d(ev(p,k,r)))
p,k,r=fixture()
for row in r:
    if row['arm']=='C':
        for c in row['cases']:
            for q in c['runs']: q['step_ns'][0]=500_000_000
print('C TTFT 50x slower ->',d(ev(p,k,r)))
# CPU usage high of 100% in warm-ups: not visible. gap ticks
p,k,r=fixture(); t=0
# noisy control
for amp,bias in((.15,1.0),(.25,1.08),(.4,1.12)):
    x=dec(lambda a,b,n:1_000_000 if a=='C' else 2_000_000 if a=='A' else int(2_000_000*bias*(1+amp*(1 if b%2 else -1))))
    e=ev(*x); print('noisy control amp',amp,'bias',bias,d(e),{q:round(e['by_length']['32']['comparisons']['tokens_s']['A2_vs_A'][q],3) for q in('ratio','lower95','upper95')})
# contradictory controls: A2 1.3x slower noise straddling, C between
x=dec(lambda a,b,n:{'A':1_000_000,'C':995_000 if 0 else 1_004_000,'A2':995_000}[a]); print('A 1.0, A2 .995 (stable ctl), C 1.004 ms ->',d(ev(*x)),[ (q,ev(*x)['by_length']['32']['comparisons']['tokens_s'][q]['ratio'],ev(*x)['by_length']['32']['comparisons']['tokens_s'][q]['state']) for q in('C_vs_A','C_vs_A2','A2_vs_A')])
x=dec(lambda a,b,n:{'A':1_000_000,'C':1_008_000,'A2':995_000}[a]); e=ev(*x); print('C 0.8% slower than A, 1.3% than A2 ->',d(e),[e['by_length']['32']['comparisons']['tokens_s'][q]['state'] for q in('C_vs_A','C_vs_A2','A2_vs_A')])
# exact floor float
cnt=collections.Counter()
for m in range(1,2001):
    A=99*m; C=100*m
    pr=[dict(A=(A*55)**2,A2=(A*55)**2,C=(C*55)**2)]*12
    cnt[P._effect(pr,'tokens_s','C','A')['state']]+=1
print('exact 0.99 ratio states over 2000 scales',dict(cnt))
cnt=collections.Counter()
rng=random.Random(1)
for m in range(2000):
    pr=[]
    for b in range(12):
        z=rng.randrange(10**5,10**7); pr.append(dict(A=(99*z)**2,A2=1,C=(100*z)**2))
    cnt[P._effect(pr,'tokens_s','C','A')['state']]+=1
print('exact .99, varied scale per block',dict(cnt))
# operating characteristics (direct on _summarize)
def sim(true,sd,shared,N=1500,ctl=1.0,seed=5):
    rng=random.Random(seed); o=collections.Counter()
    for _ in range(N):
        bl=[]
        for b in range(12):
            B={}
            for a in('A','A2','C'):
                B[a]={}
                for n in(32,200):
                    base=1e8*(true and 1)
                    f=math.exp(rng.gauss(0,sd))*(1/true if a=='C' else 1/ctl if a=='A2' else 1)
                    v=int(base*f); B[a][n]=dict(tokens_s=v*v,ttft_ns=v*v,elapsed_ns=v*v)
            bl.append(B)
        o[P._summarize(bl,[])['decision']]+=1
    return {q:round(c/N,3) for q,c in o.items()}
for true in(1.0,.99,.98):
    for sd in(.005,.01,.02,.03): print('true',true,'per-process sd',sd,sim(true,sd,0,N=600))
print('P(series lost) if a window is hot w.p. .01/.02/.05:',[round(1-(1-q)**72,2) for q in(.01,.02,.05)])
# misc mutations expected to be rejected
def rej(name,f):
    p,k,r=fixture(); f(p,r); print(name,'->',d(ev(p,k,r)))
rej('swap rows of two blocks',lambda p,r:r.__setitem__(slice(0,6),r[3:6]+r[0:3]))
rej('peak at limit',lambda p,r:[x.update(peak_bytes=700<<20) for x in r if x['arm']=='C'])
rej('one warmup token flipped',lambda p,r:r[0]['cases'][0]['runs'][0]['tokens'].__setitem__(3,99))
rej('cpu counter reset',lambda p,r:r[5]['cases'][0].update(cpu_start=[0,0,0]))
rej('float step',lambda p,r:r[5]['cases'][0]['runs'][3]['step_ns'].__setitem__(3,1e6))
rej('provider swapped',lambda p,r:r[0].update(provider='SYCL' if r[0]['arm']!='C' else 'DmlExecutionProvider'))
rej('cases None',lambda p,r:r[0].update(cases=[None,None]))
rej('row list',lambda p,r:r.__setitem__(0,[]))
rej('C peak 1 byte, A peak 50 GiB',lambda p,r:[x.update(peak_bytes=1 if x['arm']=='C' else 50<<30) for x in r])
# token ids / identical refs
a=arguments(); 
for q in a['references'].values(): q['tokens']=[2**60]*56; q['logits_sha256']=['0'*64]*56
try: P.make_plan(**a); print('references with 2^60 token ids and 56 identical all-zero logits digests: accepted')
except ValueError as e: print(e)
