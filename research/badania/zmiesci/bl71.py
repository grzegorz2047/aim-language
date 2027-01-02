import sys,copy,json
sys.path.insert(0,'E:/AIM/results/dev6.71'); sys.argv=['x']
import trial71 as t
base=dict(t.get(t.root/'dev6.70/audit/row-00.json'),dll=t.dllpin)
def proba(n,f):
    try: f(); print('PRZESZLO',n)
    except Exception as e: print('odmowa  ',n,'|',type(e).__name__,str(e)[:60])
proba('audyt poprawny',lambda: t.check7(base))
def z(n,g):
    r=copy.deepcopy(base); g(r); proba('audyt: '+n,lambda: t.check7(r))
z('inna DLL',lambda r:r.update(dll='0'*64)); z('mniej kolumn',lambda r:r.update(columns=49151)); z('mniej krokow',lambda r:r.update(steps=5938))
z('zly dowod kolumn',lambda r:r['column_proofs'].__setitem__(5,r['column_proofs'][6])); z('108 przypadkow',lambda r:r['cases'].pop())
for k in ('tokens','logits','kv','full_prefill_sha256'): z('zmienione '+k,lambda r,k=k:r['cases'][7].__setitem__(k,r['cases'][8][k]))
for k in ('checks','memory'):
    b=dict(t.get(t.old/(k+'-result.json')),dll_sha256=t.dllpin); proba(k+' poprawny',lambda: t.cli_check(k,b))
    for n,u in (('niezweryfikowana',dict(build_verified=False)),('status',dict(build_status='unverified-build')),('ONNX',dict(provider='DirectML')),('stara DLL',dict(dll_sha256=t.r.file_sha(t.DLL['B']))),('kroki',dict(steps=55)),('oryginal',dict(verified_against_original=not b['verified_against_original']))):
        proba(k+': '+n,lambda: t.cli_check(k,dict(b,**u)))
    c=copy.deepcopy(b); c['completions'][1]['prompt_ids'][0]+=1; proba(k+': odpowiedz',lambda: t.cli_check(k,c))
import time
for n,u in (('termin 1000 s',time.time()+1000),('termin miniony',time.time()-5)): proba('okno '+n,lambda: t.closed_run('0'*64,u))
print('onnxruntime zaladowany','onnxruntime' in sys.modules)
