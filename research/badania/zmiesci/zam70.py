# Sztuczne przypadki dla wyboru glowicy i par 2+6 w Dev6.70. Bez karty.
import sys; sys.path.insert(0,'.')
from tools.qwen4 import sycl_head70 as h, sycl_pairs70 as q
from copy import deepcopy
def dane(d,a,b,s=900000,zima=0,polowa=0):
    w=1+3; ends=[10**10*(i+1)+1 for i in range(3)]; st=1; ends=[1+9*10**9,1+18*10**9,1+26*10**9]
    runs=[]; t=1
    for c in range(1+3+200):
        for m in h._ORDERS[c%2]:
            x={'dense':d,'69':s,'a':a,'b':b}[m]
            if c<4: x+=zima
            elif c<104 and m!='dense': x+=polowa
            runs.append([m,t,t+x,'a'*64]); t+=x+5
    r=h.plan(); return dict(schema=h._SCHEMA,plan=r,plan_sha256=h.protocol.plan_digest(r),dll_sha256='d'*64,device=h.eng.DEVICE,warmup=dict(start_ns=1,ends_ns=ends,elapsed_ns=26*10**9,previous_ns=18*10**9),runs=runs)
def w(n,x):
    try: z=h.evaluate(x); print(n,'->',z['decision'],z['selected'],z['delta_ns'],z.get('median_ns'))
    except ValueError as e: print(n,'-> STOP',e)
w('a rowno na progu',dane(500000,650000,700000)); w('a 1 ns za progiem',dane(500000,650001,700000)); w('b szybszy',dane(500000,480000,470000)); w('remis',dane(500000,480000,480000)); w('wolna rozgrzewka bez wplywu',dane(500000,600000,620000,zima=10**7))
x=dane(500000,600000,620000); x['runs'][900][3]='b'*64; w('inne bity w jednym',x)
x=dane(500000,600000,620000); x['runs'].pop(); w('brak jednego',x)
x=dane(500000,600000,620000); x['warmup']['ends_ns'].pop(); w('krotsza rozgrzewka',x)
