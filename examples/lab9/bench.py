"""Porównanie jednowątkowe. Dane to techniczny sygnał testowy, bez głosu."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import onnxruntime

if __package__:
    from .native import Native, FLAGS
    from .pauza import Engine, Options, analyze, demo, export
else:
    from native import Native, FLAGS
    from pauza import Engine, Options, analyze, demo, export


def records(n, seed):
    rng = np.random.default_rng(seed)
    x = np.empty((n, 5), "<u2")
    x[:, 0] = rng.integers(10, 4500, n)
    x[:, 1] = rng.integers(900, 2001, n)
    x[:, 2] = rng.integers(1, 900, n)
    x[:, 3] = rng.choice([8000, 11025, 44100, 48000, 65535], n)
    x[:, 4] = rng.choice([1, 1, 1, 2, 4], n) + rng.choice([256, 1792], n)
    x[0] = (1200, 900, 501, 44100, 1793)
    return x.view(np.uint8)


def compare(funcs, rounds, repetitions, seed, check, reference=None):
    rng = random.Random(seed)
    timings = {name: [] for name in funcs}
    order = list(funcs)
    # First call and warm-ups are excluded. Compare every last result outside the timed span.
    if reference is None:
        reference = funcs["c"]()
    for f in funcs.values():
        for _ in range(2):
            check(reference, f())
    orders = []
    for _ in range(rounds):
        rng.shuffle(order)
        orders.append(order.copy())
        for name in order:
            f = funcs[name]
            start = perf_counter_ns()
            for _ in range(repetitions):
                result = f()
            duration = perf_counter_ns() - start
            timings[name].append(round(duration / (1000*repetitions), 3))
            check(reference, result)
    stats = {}
    for key, times in timings.items():
        stats[key] = dict(median_us=median(times), p95_us=sorted(times)[(95*len(times)-1)//100],
                          faster_than_c=sum(a<b for a,b in zip(times,timings["c"])))
    return dict(order=orders, calls=repetitions, samples_us=timings, stats=stats)


def micro_check(expected, actual):
    for x, y in zip(expected, actual, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y):
            raise ValueError("Różne wyniki decyzji.")


def file_check(expected, actual):
    if expected[0] != actual[0] or expected[1] != actual[1]:
        raise ValueError("Różne plany lub pliki WAV.")


def benchmark(rounds=15):
    seed = 911
    opts = Options(1000, 501, -48, "all")
    meta = dict(platform=platform.platform(), cpu=os.environ.get("PROCESSOR_IDENTIFIER",
                platform.processor()), python=platform.python_version(), numpy=np.__version__,
                ort=onnxruntime.__version__, flags=FLAGS, threads=1,
                gcc=subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
                options=asdict(opts), seed=seed, rounds=rounds)
    series = []
    with Native() as c, TemporaryDirectory(prefix="aim-lab9-wav-") as tmp:
        meta.update(avx2=c.avx2, gcc_us=c.compile_us, native_load_us=c.load_us)
        start = perf_counter_ns()
        aim = Engine()
        meta["onnx_load_us"] = (perf_counter_ns()-start)/1000
        start = perf_counter_ns()
        safe = Engine(".safetensors")
        meta["safe_load_us"] = (perf_counter_ns()-start)/1000
        hybrid = Engine()
        hybrid.runs = c.runs
        engines = {"c": c, "onnx": aim, "safe": safe}
        for iteration in range(2):
            local_seed = seed+iteration
            samples = {}
            for n, calls in ((1, 40), (64, 24), (4096, 3), (65536, 1)):
                x = records(n, local_seed)
                samples[str(n)] = compare(
                    {k: (lambda engine=v: engine.evaluate(x)) for k, v in engines.items()},
                    rounds, calls, local_seed+n, micro_check)
            raw = demo(30, 48000, 2, local_seed)
            source = Path(tmp)/"source.wav"
            source.write_bytes(raw)
            output = Path(tmp)/"result.wav"
            # Check byte equality after each timed export, then remove only that temporary copy.
            def file(engine):
                result = analyze(source, opts, engine)
                export(source, output, result)
                return result, output

            def check(reference, result):
                plan, path = result
                try:
                    file_check(reference, (plan, path.read_bytes()))
                finally:
                    path.unlink()

            # Detach the reference WAV before the first measured file.
            reference_plan, path = file(c)
            reference = (reference_plan, path.read_bytes())
            path.unlink()
            all_engines = dict(engines, hybrid=hybrid)
            jobs = {k: (lambda engine=v: file(engine)) for k, v in all_engines.items()}
            jobs_result = compare(jobs, rounds, 1, local_seed, check, reference)
            series.append(dict(seed=local_seed, batches=samples, wav=jobs_result,
                               input_bytes=len(raw), output_bytes=len(reference[1]),
                               cuts=len(reference_plan.cuts),
                               output_sha256=hashlib.sha256(reference[1]).hexdigest()))
    return dict(environment=meta, series=series)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("-o", type=Path, help="nowy plik JSON")
    args = cli.parse_args()
    data = benchmark()
    value = json.dumps(data, ensure_ascii=False, indent=2)
    if args.o:
        with args.o.open("x", encoding="utf-8") as f:
            f.write(value+"\n")
        print(data["environment"])
        for series in data["series"]:
            for key, item in series["batches"].items():
                print(key, item["stats"])
            print("wav", series["cuts"], series["wav"]["stats"])
    else:
        print(value)
