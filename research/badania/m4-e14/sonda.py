"""Sonda środowiska: wymagania E4 funkcjami zamrożonego memory_e4.py. Bez wag, tekstów i wyników modelu."""
import json,os,subprocess,sys
sys.path.insert(0,os.getcwd())
import memory_e4 as e
if sys.argv[1:]==["dziecko"]:
    import numpy,weights,decoder
    s=e._final_memory()
    print(json.dumps(dict(s,thp=e._thp(),cpu=len(os.sched_getaffinity(0)),zadania=len(os.listdir("/proc/self/task")))))
else:
    assert sys.version_info>=(3,11)
    import numpy,torch,tokenizers,safetensors
    c=min(os.sched_getaffinity(0)); os.sched_setaffinity(0,{c})
    assert e._thp(disable=True)==1
    env={**os.environ,**{k:"1" for k in e.THREAD_ENV},"OMP_DYNAMIC":"FALSE","MKL_DYNAMIC":"FALSE"}
    r=subprocess.run([sys.executable,"-I","-B",os.path.abspath(__file__),"dziecko"],env=env,capture_output=True,text=True)
    assert r.returncode==0,r.stderr[-400:]
    d=json.loads(r.stdout)
    ok=d["thp"]==d["cpu"]==d["threads"]==d["zadania"]==1 and d["VmSwap_KiB"]==d["AnonHugePages_KiB"]==0 and d["VmHWM_KiB"]>0
    mem={x.split(":")[0]:int(x.split()[1])//1024 for x in open("/proc/meminfo") if x.startswith(("MemAvailable","SwapTotal"))}
    print(json.dumps(dict(ok=ok,pomiar=d,mem_MiB=mem))); sys.exit(0 if ok else 1)
