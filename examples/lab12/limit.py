"""Duet. Najdłuższy czas wybranego zadania przy zachowaniu terminu."""
import argparse
from contextlib import contextmanager
import ctypes
import json
from math import gcd
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

if __name__=="__main__":
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnxruntime as rt
from aim_lang.frames.program import metadata,ort_session
from aim_lang.planning.planner import encode_jobs,parse_plan
from aim_lang.planning.graph import run_plan,OPTIMAL,INFEASIBLE
from aim_lang.core.contracts import load_tensors

HERE=Path(__file__).resolve().parent
PLAN=HERE.parent/"planning"
FLAGS=["-std=c17","-O3","-march=native","-Wall","-Wextra","-fPIC","-shared"]
C_METHODS=("search","direct","reduced")


def record(jobs,slot,deadline):
    if (type(slot) is not int or not 0<=slot<len(jobs) or
        type(deadline) is not int or deadline<1):
        raise ValueError("Wybierz zadanie i dodatni limit czasu.")
    return encode_jobs(jobs,deadline)+bytes([slot])


def cases(kind,count,seed):
    rng=random.Random(seed)
    rows=[]
    for i in range(count):
        n=(5+i%8) if kind=="home" else 24
        if kind=="home":
            jobs=[rng.randrange(1,13)*5 for _ in range(n)]
        elif kind=="random":
            jobs=[rng.randrange(1,256) for _ in range(n)]
        else:
            jobs=[rng.randrange(1,17)*15 for _ in range(n)]
        slot=rng.randrange(n)
        total=sum(jobs)-jobs[slot]
        deadline=max(1,(total+1)//2+rng.randint(1,65))
        rows.append(record(jobs,slot,deadline))
    return rows


def oracle(row):
    """Reference using arbitrary-length Python integers and complement symmetry."""
    n,slot=row[0],row[27]
    d=int.from_bytes(row[25:27],"little")
    choices=1
    total=0
    for j,value in enumerate(row[1:1+n]):
        if j!=slot:
            total+=value
            choices|=choices<<value
    for duration in range(min(255,d),0,-1):
        # The worker taking the selected task can carry at most d-duration others.
        left=max(0,total-d)
        if left<=d-duration and (choices>>left)&((1<<(d-duration-left+1))-1):
            return duration
    return 0


def solve(row,invoke,tight=True,common=True):
    """Only asks a plan graph whether each proposed duration is feasible."""
    jobs=np.frombuffer(row,dtype=np.uint8,count=27).copy()
    slot=1+row[27]
    deadline=int(jobs[25])+256*int(jobs[26])
    calls=0
    def feasible(value):
        nonlocal calls
        calls+=1
        jobs[slot]=value
        output,path,status=invoke(jobs)
        if status or output[0] not in (OPTIMAL,INFEASIBLE):
            raise ValueError("Planista nie potwierdził wyniku.")
        return output[0]==OPTIMAL
    low,high=0,min(255,deadline)
    if tight:
        total=int(jobs[1:25].sum())-int(jobs[slot])
        unit=gcd(*(int(jobs[i]) for i in range(1,1+int(jobs[0])) if i!=slot)) if common else 1
        high=min(high,max(1,2*deadline-total-deadline%(unit or 1)))
        if feasible(high):
            return high,calls
        high-=1
    while low<high:
        mid=(low+high+1)//2
        if feasible(mid):
            low=mid
        else:
            high=mid-1
    return low,calls


def measure(fn):
    start=perf_counter_ns()
    result=fn()
    return result,round((perf_counter_ns()-start)/1000,3)


@contextmanager
def native():
    with tempfile.TemporaryDirectory(prefix="aim-duet-") as work:
        file=Path(work)/("limit.dll" if os.name=="nt" else "limit.so")
        _,build=measure(lambda:subprocess.run(["gcc",*FLAGS,str(HERE/"limit.c"),"-o",str(file)],
                                                check=True,timeout=60))
        lib,load=measure(lambda:ctypes.CDLL(str(file)))
        try:
            def bound(name,rows):
                if name not in C_METHODS or not rows or any(type(r) is not bytes or len(r)!=28 for r in rows):
                    raise ValueError("Wymagane rekordy po 28 bajtów.")
                fn=getattr(lib,name)
                fn.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.c_void_p]
                fn.restype=None
                data=b"".join(rows)
                out=ctypes.create_string_buffer(len(rows))
                def run():
                    fn(data,len(rows),out)
                    return out.raw
                return run
            yield bound,dict(compile_us=build,load_us=load,bytes=file.stat().st_size)
        finally:
            if os.name=="nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def report(rounds=11,count=48):
    model=parse_plan((PLAN/"shop.aim").read_text("utf8"),PLAN)
    (safe,graph),build=measure(model.compile)
    stored=(PLAN/"shop.safetensors").read_bytes()
    original,current=load_tensors(stored),load_tensors(safe)
    if (graph!=(PLAN/"shop.onnx").read_bytes() or
        metadata(stored,".safetensors")!=metadata(safe,".safetensors") or
        original.keys()!=current.keys() or any(
        current[k].dtype!=v.dtype or not np.array_equal(v,current[k]) for k,v in original.items())):
        raise ValueError("Modele różnią się od odtworzonego shop.aim.")
    session,load=measure(lambda:ort_session(graph))
    tensors,safeload=measure(lambda:load_tensors(safe))
    def onnx(row):
        return session.run(None,{"input":row})
    def weights(row):
        return run_plan(tensors,row)
    data=dict(environment=dict(cpu=platform.processor(),platform=platform.platform(),
             python=platform.python_version(),numpy=np.__version__,ort=rt.__version__,
             gcc=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
             flags=FLAGS,threads=1),prepare=dict(aim_compile_us=build,onnx_load_us=load,
             safe_load_us=safeload),rounds=rounds,warmup=2,records=count,groups=[])
    with native() as (bind,fees):
        data["prepare"]["native"]=fees
        for group,kind in enumerate(("home","random","multiples")):
            seed=1201+group
            rows=cases(kind,count,seed)
            expected=bytes(map(oracle,rows))
            methods={name:bind(name,rows) for name in C_METHODS}
            calls={}
            for name,invoke,tight,common in (("onnx",onnx,False,False),("onnx_bound",onnx,True,False),
                                             ("onnx_gcd",onnx,True,True),("safe_gcd",weights,True,True)):
                def run(fn=invoke,t=tight,g=common):
                    return bytes(solve(row,fn,t,g)[0] for row in rows)
                methods[name]=run
                calls[name]=[solve(row,invoke,tight,common)[1] for row in rows]
            order=list(methods)
            rng=random.Random(seed+100)
            orders=[]
            timings={name:[] for name in methods}
            for r in range(-2,rounds):
                rng.shuffle(order)
                if r>=0: orders.append(order.copy())
                for name in order:
                    value,us=measure(methods[name])
                    if value!=expected: raise ValueError(f"Niezgodny wynik {kind} {name}.")
                    if r>=0: timings[name].append(us)
            stats={k:dict(median_us=median(v),p95_us=sorted(v)[(95*len(v)-1)//100])
                   for k,v in timings.items()}
            data["groups"].append(dict(name=kind,seed=seed,records=[list(row) for row in rows],
              expected=list(expected),calls=calls,order=orders,samples_us=timings,stats=stats))
            print(kind, {k:v["median_us"] for k,v in stats.items()},
                  "calls", {k:sum(v) for k,v in calls.items()},flush=True)
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o",type=Path,required=True,help="nowa nazwa JSON")
    output=parser.parse_args().o
    if output.exists():
        parser.error("Wybierz nową nazwę pliku.")
    measurements=report()
    with output.open("x",encoding="utf8") as file:
        json.dump(measurements,file,separators=(",",":"))
        file.write("\n")
