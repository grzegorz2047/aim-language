"""Jednowątkowa próba modeli i wejście JSON → dokument SVG."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

if __name__=="__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key]="1"
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnxruntime as rt
from aim_lang.records.source import compile_record
from examples.lab10 import lower
from examples.lab10.native import Native, FLAGS, timed
from examples.lab10.train import train
from examples.lab10.strokes import HERE, NAMES, F, UNKNOWN, examples
from examples.lab10.rysik import Engine, buffers, process


SERIES = (("standard",1701), ("hard",1702), ("noise",1703))
BATCHES = ((1,51), (16,19), (128,5), (1024,2), (4096,1))
HAND = ("direct","sparse","tiled","compact","compact8","single","wide")
GENERATED = ("lowered","lowered2","lowered4")


def oracle(x,params):
    """Wynik wprost z macierzy przez dokładną arytmetykę całkowitą."""
    w,b = params
    logits = x.astype(np.int32) @ w.T.astype(np.int32) + b
    code = (logits.argmax(axis=1)//16).astype(np.uint8)
    return code[:,None],np.ones(len(x),np.int64),np.zeros(len(x),np.int64)


def quality(expected,actual):
    matrix=np.zeros((13,13),np.int64)
    np.add.at(matrix,(expected,actual),1)
    return dict(correct=int(np.trace(matrix)), total=len(expected), confusion=matrix.tolist(),
                false_rejections=int(matrix[:UNKNOWN,UNKNOWN].sum()),
                false_acceptances=int(matrix[UNKNOWN,:UNKNOWN].sum()),
                wrong_shape=int(matrix[:UNKNOWN,:UNKNOWN].sum()-np.trace(matrix[:UNKNOWN,:UNKNOWN])))


def ort_bind(session,batch,output):
    io=session.io_binding()
    io.bind_cpu_input("input",batch)
    for name,value in zip(("output","length","status"),output):
        io.bind_output(name,"cpu",0,value.dtype,value.shape,value.ctypes.data)
    def execute():
        session.run_with_iobinding(io)
        return output
    return execute


def methods(batch, output, engines, native):
    table={}
    for name,engine in engines.items():
        if name in native.methods:
            table[name]=native.bind(name,batch,output)
        elif name=="safetensors":
            table[name]=lambda e=engine:e.execute(batch)
        else:
            session=engine.program if name=="integer" else engine.program.session
            table[name]=ort_bind(session,batch,output)
    return table


def validate(actual,expected):
    for a,b in zip(actual,expected,strict=True):
        if a.dtype!=b.dtype or a.shape!=b.shape or not np.array_equal(a,b):
            raise ValueError(f"Niezgodne wyniki typu {a.dtype}.")


def report(samples,order,calls):
    stats={}
    for name,values in samples.items():
        stats[name]=dict(median_us=median(values),p95_us=sorted(values)[(95*len(values)-1)//100])
    if set(GENERATED)<=set(stats):
        winner=min((k for k in HAND if k in stats),key=lambda n:stats[n]["median_us"])
        for name in GENERATED:
            times=samples[name]
            stats[name]["faster_than_"+winner]=sum(v<b for v,b in zip(times,samples[winner]))
    return dict(calls=calls,stats=stats,samples_us=samples,order=order)


def compare(x,expected,engines,native,n,calls,rounds,seed):
    rng=random.Random(seed+n)
    output=buffers(n)
    samples={name:[] for name in engines}
    order=[]
    names=list(engines)
    for r in range(rounds+3):
        start=rng.randint(0,len(x)-n)
        batch=x[start:start+n]
        test=methods(batch,output,engines,native)
        ref=tuple(a[start:start+n] for a in expected)
        rng.shuffle(names)
        if r>=3:
            order.append(names.copy())
        for name in names:
            fn=test[name]
            for a in output:
                a.fill(219)
            t=perf_counter_ns()
            for _ in range(calls if r>=3 else 1):
                result=fn()
            elapsed=perf_counter_ns()-t
            validate(result,ref)
            if r>=3:
                samples[name].append(round(elapsed/(calls*1000),4))
    return report(samples,order,calls)


def document(engines,rounds):
    rng=random.Random(107)
    names=list(engines)
    times={name:[] for name in engines}
    order=[]
    expected=(HERE/"rysunek.svg").read_bytes()
    with TemporaryDirectory(prefix="aim-rysik-page-") as directory:
        path=Path(directory)/"out.svg"
        for r in range(rounds+3):
            rng.shuffle(names)
            if r>=3:
                order.append(names.copy())
            for name in names:
                start=perf_counter_ns()
                process(HERE/"szkic.json",engines[name],path)
                duration=perf_counter_ns()-start
                if path.read_bytes()!=expected:
                    raise ValueError("Różne dokumenty SVG.")
                path.unlink()
                if r>=3:
                    times[name].append(round(duration/1000,3))
    return dict(sha256=hashlib.sha256(expected).hexdigest(), **report(times,order,1))


def benchmark(rounds=21,extra=True):
    env=dict(os=platform.platform(),cpu=os.environ.get("PROCESSOR_IDENTIFIER",platform.processor()),
             python=platform.python_version(), numpy=np.__version__,ort=rt.__version__, threads=1,
             gcc=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
             flags=FLAGS, rounds=rounds, samples_per_class=320, names=NAMES)
    fees={}
    weights,fees["fit_us"]=timed(train)
    source=(HERE/"rysik.aim").read_text("utf8")
    (safe,onnx),fees["compile_aim_us"]=timed(lambda:compile_record(source,HERE))
    integer,fees["specialize_integer_us"]=timed(lower.integer)
    for name,raw in zip(("centers.safetensors","rysik.safetensors","rysik.onnx","integer.onnx"),
                        (weights,safe,onnx,integer)):
        if (HERE/name).read_bytes()!=raw:
            raise ValueError("Odbudowano inny plik "+name)
    engines={}
    for name in ("onnx","safetensors","integer"):
        engines[name],fees[name+"_load_us"]=timed(lambda:Engine(name))
    params=lower.parameters()
    w=params[0]
    env["active_8x4"]=int(w.reshape(26,8,64,4).any(axis=(1,3)).sum())
    env["active_16x4"]=int(w.reshape(13,16,64,4).any(axis=(1,3)).sum())
    results=[]
    if extra:
        env["extra_reference_flags"]=["-DAIM_SINGLE"]
    with Native(extra) as native:
        env["isa"]=native.modules[0].isa
        fees["libraries"]=[m.cost for m in native.modules]
        engines.update({name:Engine(name,native=native) for name in native.methods})
        for kind,seed in SERIES:
            if kind=="noise":
                x=np.random.default_rng(seed).integers(0,256,(4160,F),dtype=np.uint8)
                labels=None
            else:
                x,labels=examples(seed,320,hard=kind=="hard")
            ref=oracle(x,params)
            for engine in engines.values():
                validate(engine.execute(x),ref)
            trial=dict(kind=kind,seed=seed,records=len(x),digest=hashlib.sha256(x.tobytes()).hexdigest(),
                       batches={})
            if labels is not None:
                trial["quality"]=quality(labels,ref[0][:,0])
            for n,calls in BATCHES:
                data=compare(x,ref,engines,native,n,calls,rounds,seed)
                trial["batches"][str(n)]=data
                print(kind,n," ".join(k+"="+str(round(v["median_us"],2))
                                     for k,v in data["stats"].items()),flush=True)
            results.append(trial)
        page=document(engines,rounds)
    print("JSON->SVG",page["stats"],flush=True)
    return dict(environment=env,preparation=fees,series=results,document=page)


def pin_thread(cpu):
    """Kontrolna próba na jednym logicznym CPU wątku głównego do wyjścia procesu."""
    if not 0 <= cpu < min(64,os.cpu_count() or 1):
        raise ValueError("Niepoprawny numer procesora logicznego.")
    if sys.platform=="win32":
        import ctypes
        win=ctypes.WinDLL("kernel32",use_last_error=True)
        win.GetCurrentThread.restype=ctypes.c_void_p
        set_mask=win.SetThreadAffinityMask
        set_mask.argtypes=ctypes.c_void_p,ctypes.c_size_t
        set_mask.restype=ctypes.c_size_t
        if not set_mask(win.GetCurrentThread(),1<<cpu):
            raise ctypes.WinError(ctypes.get_last_error())
    elif hasattr(os,"sched_setaffinity"):
        os.sched_setaffinity(0,{cpu})
    else:
        raise ValueError("Ten system nie obsługuje opcji --cpu.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cpu",type=int,help="przypnij wątek tej próby do numeru CPU (od 0)")
    cli.add_argument("--initial",action="store_true",help="odtwórz pierwsze próby z pięcioma metodami C")
    cli.add_argument("-o",type=Path,required=True,help="nowy plik JSON")
    args=cli.parse_args()
    if args.o.exists():
        cli.error("Wybierz nowy plik JSON.")
    if args.cpu is not None:
        pin_thread(args.cpu)
    result=benchmark(extra=not args.initial)
    result["environment"]["logical_cpu"]=args.cpu
    with args.o.open("x",encoding="utf-8") as file:
        json.dump(result,file,ensure_ascii=False,separators=(",",":"))
        file.write("\n")
