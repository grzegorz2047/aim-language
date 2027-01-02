import sys,hashlib,ctypes as c,time; sys.path.insert(0,'.')
from pathlib import Path
from ctypes import wintypes as w
from tools.qwen4 import sycl_prepare as s
M=Path('E:/AIM/models/HuggingFaceTB/SmolLM2-135M-Instruct'); m=next(iter(M.glob('*/onnx/model.onnx'))); t=next((x for x in (m.parent.parent/'tokenizer.json',m.parent/'tokenizer.json') if x.exists()),Path('E:/AIM/results/sycl-opt-in/wagi próbne/tokenizer.json'))
o=Path(sys.argv[1])/'wagi'; a=time.time(); s.prepare(m,t,o); b=time.time()
class C(c.Structure): _fields_=[('n',w.DWORD),('f',w.DWORD),('peak',c.c_size_t),('x',c.c_size_t*7)]
k=c.WinDLL('kernel32'); k.GetCurrentProcess.restype=w.HANDLE; k.K32GetProcessMemoryInfo.argtypes=[w.HANDLE,c.c_void_p,w.DWORD]; r=C(); r.n=c.sizeof(r); k.K32GetProcessMemoryInfo(k.GetCurrentProcess(),c.byref(r),r.n)
print('prepare s',round(b-a,1),'szczyt MiB',round(r.peak/2**20),'manifest',hashlib.sha256((o/'manifest.json').read_bytes()).hexdigest()[:8]); 
R=Path('E:/AIM/results')
for f in ('extra.bin','tiles.aiproj','tokenizer.json'): print(f,(o/f).read_bytes()==(R/'dev6.69/weights'/f).read_bytes())
for n,d in (('stary pakiet 1',R/'sycl-opt-in/wagi próbne'),('pakiet badawczy 6.69',R/'dev6.69/weights')):
    try: s.validate(d); print('ZLE przyjety',n)
    except ValueError as e: print(n,'->',e)
from tools.qwen4 import sycl_build as q
import os
sdk=Path(os.environ['LOCALAPPDATA'])/'AIM/llvm-v7.2.1/bin'
for n,d in (('stara DLL',R/'sycl-opt-in-rev2/wynik próbny/smol.dll'),('DLL 6.69',R/'dev6.69/build/smol.dll'),('DLL 6.70',R/'dev6.70/build/smol.dll'),('DLL 6.71',R/'dev6.71/build/smol.dll')):
    for u in (False,True):
        try: print(n,'unverified' if u else 'zwykle','->',q.validate(d,sdk,unverified=u))
        except Exception as e: print(n,'unverified' if u else 'zwykle','-> odmowa:',type(e).__name__,str(e)[:150])
