import sys,random
sys.path.insert(0,'.')
from copy import deepcopy
from tests.test_sycl_series62 import worker,series
from tests.test_sycl_protocol57 import arguments
a=dict(arguments(),onnx_sha256=series.ready.sycl_prepare.MODEL,sycl_sha256=series.ready.sycl_build.VERIFIED_DLL,device=series.ready.sycl_engine.DEVICE)
plan=series.make_plan(**a); pin=series.p.plan_digest(plan)
def run(hotset,limit=99):
    s=series.Series(plan,pin); n=0
    while True:
        try: j=s.next_job()
        except ValueError as e: return s,str(e)
        s.append(worker(plan,pin,j,hot=200 if j['phase']=='series' and j['attempt'] in hotset and j['arm']=='A' else None))
s,e=run(set(range(1,8))); print('7 odrzuconych na poczatku: proby',s.report()['attempts'],'wazne',s.report()['accepted'],s.report()['decision'],'procesow',len(s.rows))
s,e=run(set()); rows=s.rows
def bad(name,f,i=8):
    r=deepcopy(rows); f(r[i])
    try: series.evaluate(plan,r,expected_sha256=pin); print('PRZYJETE',name)
    except ValueError as x: print('odrzucone',name,'-',x)
bad('zly token',lambda r:r['cases'][0]['runs'][3]['tokens'].__setitem__(5,(r['cases'][0]['runs'][3]['tokens'][5]+1)%99))
bad('zly logit w rozgrzewce',lambda r:r['cases'][1]['runs'][0]['logits_sha256'].__setitem__(0,'0'*64))
bad('uspienie',lambda r:r.__setitem__('no_standby',False)); bad('bateria',lambda r:r.__setitem__('ac',False)); bad('kod wyjscia',lambda r:r.__setitem__('exit_code',1))
bad('zla kolejnosc dlugosci',lambda r:r['cases'].reverse()); bad('stary skrot planu',lambda r:r.__setitem__('plan_sha256','0'*64)); bad('zegar okna',lambda r:r['clocks'][0].__setitem__('end_ns',r['clocks'][0]['end_ns']+10**7))
bad('pusty dopisek',lambda r:r.__setitem__('uwaga',1))
# szum licznikow CPU: ile ms przesuniecia konczy serie
for ms in(10,20,30,31,32,40):
    r=deepcopy(rows); c=r[8]['cases'][1]; d=ms*10000*plan['logical_cpus']; c['cpu_end'][0]+=d; c['cpu_end'][1]+=d
    for q in r[9:]:
        for k in q['cases']:
            for z in('cpu_start','cpu_end'): k[z][0]+=d; k[z][1]+=d
    try: series.evaluate(plan,r,expected_sha256=pin); print(ms,'ms ok')
    except ValueError as x: print(ms,'ms konczy serie:',x)
big=(10**400+7); print('dzielenie wielkich liczb calkowitych:',big/(3*10**399))
