# Uruchamia debugger w tym procesie i pilnuje limitow z PLAN-SMOLLM2.md. Przekroczenie = Ctrl+C debuggera (zapis czesciowy).
import sys,time,threading,_thread,ctypes,runpy,json
from ctypes import wintypes as w
dbg,deadline,log=sys.argv[1],float(sys.argv[2]),sys.argv[3]; args=sys.argv[4:]
sys.path.insert(0,'E:/AIM/work/dev6/tokenizers314')
import urllib.request
def zakaz(*a,**k): raise RuntimeError('pobieranie zabronione')
urllib.request.urlopen=zakaz
class P(ctypes.Structure): _fields_=[('cb',w.DWORD),('f',w.DWORD)]+[(n,ctypes.c_size_t) for n in ('peak_ws','ws','a','b','c','d','pf','peak_pf','priv')]
k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=w.HANDLE; k.K32GetProcessMemoryInfo.argtypes=[w.HANDLE,ctypes.c_void_p,w.DWORD]
def mem():
    p=P(); p.cb=ctypes.sizeof(p); k.K32GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(p),p.cb); return max(p.ws,p.priv),max(p.peak_ws,p.peak_pf)
t0=time.time(); why=[]
def pilnuj():
    while True:
        m=mem()[0]
        if m>2_000_000_000: why.append('pamiec')
        if time.time()>deadline: why.append('czas')
        if why: _thread.interrupt_main(); return
        time.sleep(.5)
threading.Thread(target=pilnuj,daemon=True).start()
code=None; err=None
sys.argv=[dbg,*args]
try: runpy.run_path(dbg+'/__main__.py',run_name='__main__')
except SystemExit as e: code=e.code
except BaseException as e: err=repr(e); raise
finally: json.dump(dict(args=args,sekundy=round(time.time()-t0,1),szczyt_bajtow=mem()[1],przerwane=why,kod=code,blad=err),open(log,'w'),indent=1)
