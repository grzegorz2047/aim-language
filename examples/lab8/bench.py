"""Porównanie tych samych etykiet par na jednym wątku CPU."""
import argparse
import json
import os
from pathlib import Path
import platform
import random
from statistics import median, quantiles
import subprocess
import sys
import tempfile
from time import perf_counter_ns

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnxruntime as ort

from examples.lab8.art import write_demo
from examples.lab8.dublety import HERE, Engine, descriptors, pack, scan
from examples.lab8.integer import integer_graph
from examples.lab8.native import FLAGS, Native
from examples.lab8.train import scenes
from aim_lang.frames.program import ort_session


SEED = 8807
WARM = 3
OUTPUT = ("output", "length", "status")


def timed(function, *args):
    start = perf_counter_ns()
    result = function(*args)
    return result, round((perf_counter_ns()-start)/1000, 3)


def stats(times):
    q1, _, q3 = quantiles(times, n=4, method="inclusive")
    return dict(median_us=median(times), q1_us=round(q1, 3), q3_us=round(q3, 3), rounds_us=times)


def oracle(data, params):
    w, b, v, c = params
    hidden = np.maximum(0, data.astype(np.int64) @ w.T+b)
    y = (hidden @ v.T+c).argmax(axis=1).astype(np.uint8)
    peak = data.max(axis=1)
    y[peak == 0] = 2
    y[peak > 63] = 255
    return y


def outputs(n):
    return np.empty((n, 1), np.uint8), np.empty(n, np.int64), np.empty(n, np.int64)


def bind(session, data, result):
    io = session.io_binding()
    io.bind_cpu_input("input", data)
    for name, array in zip(OUTPUT, result, strict=True):
        io.bind_output(name, "cpu", 0, array.dtype.type, array.shape, array.ctypes.data)
    return lambda: session.run_with_iobinding(io)


def album():
    rng = np.random.default_rng(SEED)
    a = scenes(rng, 128)
    b = np.clip(a.astype(np.int16)+rng.integers(-20,21,(len(a),1,1,1))+
                rng.integers(-3,4,a.shape), 0,255).astype(np.uint8)
    return descriptors(np.concatenate((a, b, a)))


def jobs(count, seed):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, 128, count, dtype=np.uint32)
    offset = rng.integers(1, 128, count, dtype=np.uint32)
    j = (i+offset)%128
    # Przesunięcie w obrębie 16 pozycji zmienia rodzaj także dla partii B=1.
    k = (np.arange(count)+seed) % 16
    j[k == 0] = i[k == 0]+256
    j[(k >= 1) & (k <= 3)] = i[(k >= 1) & (k <= 3)]+128
    pairs = np.column_stack((i,j)).astype(np.uint32)
    rng.shuffle(pairs)
    return pairs


def pair_and_score(extract, classify):
    def run():
        extract()
        classify()
    return run


def study(native, model, optimized, params, count, repeats):
    rng = random.Random(SEED+count)
    photos = album()
    rows = np.empty((count,128), np.uint8)
    materialized = np.empty_like(rows)
    pairs = np.empty((count,2), np.uint32)
    result = outputs(count)
    pairs[:] = jobs(count, SEED)
    records, start = {}, {}
    for key, session in (("aim", model), ("integer", optimized)):
        records[key], start[key] = timed(bind, session, rows, result)
    for method in ("classic", "optimized"):
        records[method], start[method] = timed(native.bind, method, rows, result)

    native_pack = native.lib.pack
    args = (photos.ctypes.data, pairs.ctypes.data, count, materialized.ctypes.data)
    extract = lambda: native_pack(*args)
    entire = {}
    for key, session in (("pack_aim", model), ("pack_integer", optimized)):
        score, start[key] = timed(bind, session, materialized, result)
        entire[key] = pair_and_score(extract, score)
    score, start["pack_c"] = timed(native.bind, "optimized", materialized, result)
    entire["pack_c"] = pair_and_score(extract, score)
    entire["fused_c"], start["fused_c"] = timed(native.bind, "fused", photos, result, pairs)
    methods = {**records, **entire}
    order = list(methods)
    times = {key: [] for key in methods}
    grades = np.zeros(3, np.int64)
    for repeat in range(repeats+WARM):
        pairs[:] = jobs(count, SEED+repeat)
        rows[:] = pack(photos, pairs)
        gold = oracle(rows, params)
        if repeat >= WARM:
            grades += np.bincount(gold, minlength=3)
        rng.shuffle(order)
        for key in order:
            for output in result:
                output.fill(127)
            if key in entire:
                materialized.fill(254)
            _, us = timed(methods[key])
            if (not np.array_equal(result[0][:, 0], gold) or np.any(result[1] != 1)
                    or np.any(result[2] != 0)):
                raise ValueError(f"Niezgodność wyniku {key}, partia {count}, runda {repeat}.")
            if key.startswith("pack_") and not np.array_equal(rows, materialized):
                raise ValueError("Niezgodność kodowania zdjęć w C.")
            if repeat >= WARM:
                times[key].append(us)
    return dict(count=count, rounds=repeats, checked_per_method=count*repeats,
                grades=grades.tolist(), bind_us=start,
                records={k: stats(times[k]) for k in records}, pairs={k: stats(times[k]) for k in entire})


def application(native, repeats=9):
    """Pełna ścieżka ze wczytaniem PNG. Bez okna i zapisu raportu na dysku."""
    with tempfile.TemporaryDirectory(prefix="aim-dublety-demo-") as temp:
        dest = Path(temp)/"samples"
        write_demo(dest)
        engine_native = Engine(packer=native.pack)
        engine_numpy = Engine()
        reference = scan(engine_numpy, dest).report()
        measures = {"numpy_aim": [], "c_aim": []}
        rng = random.Random(SEED)
        methods = [("numpy_aim", engine_numpy), ("c_aim", engine_native)]
        for trial in range(1+repeats):
            rng.shuffle(methods)
            for key, engine in methods:
                report, us = timed(lambda: scan(engine, dest).report())
                if report != reference:
                    raise ValueError("Różne raporty dla tych samych zdjęć.")
                if trial:
                    measures[key].append(us)
    return dict(files=reference["photos"], pairs=reference["pairs"], hits=reference["detected"],
                methods={key: stats(v) for key,v in measures.items()})


def run(short=False):
    begin = perf_counter_ns()
    raw = (HERE / "weights.safetensors").read_bytes()
    weight_load = (perf_counter_ns()-begin)/1000
    data = (HERE / "pairs.onnx").read_bytes()
    model, load_model = timed(ort_session, data)
    candidate, create = timed(integer_graph, raw)
    optimized, load_opt = timed(ort_session, candidate)
    with Native() as native:
        params, prep = timed(native.prepare, raw)
        setup = dict(c_compile_us=native.compile_us, c_load_us=native.load_us,
                     read_weights_us=weight_load, c_prepare_us=prep, c_network_bytes=native.network.nbytes,
                     aim_load_us=load_model, aim_bytes=len(data), integer_export_us=create,
                     integer_load_us=load_opt, integer_bytes=len(candidate))
        samples = []
        tests = [(128,3)] if short else [(1,257),(128,41),(2048,25),(4096,25),(16384,17)]
        for n, rounds in tests:
            sample = study(native, model, optimized, params, n, rounds)
            samples.append(sample)
            print(f"B={n}", {k: v["median_us"] for k, v in
                            {**sample["records"], **sample["pairs"]}.items()}, flush=True)
        end_to_end = None
        if not short:
            try:
                end_to_end = application(native)
            except ValueError as error:
                if "Pillow" not in str(error) and "czytelnych zdjęć" not in str(error):
                    raise
                end_to_end = {"skipped": str(error)}
    return dict(os=platform.platform(), cpu=platform.processor(), compiler=subprocess.check_output(
        ["gcc","--version"], text=True).splitlines()[0], gcc_flags=FLAGS, cpu_kernel=native.implementation,
        python=platform.python_version(), numpy=np.__version__, onnxruntime=ort.__version__,
        threads=1, seed=SEED, warmup=WARM, setup=setup, samples=samples, application=end_to_end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Nowy plik wynikowy .json")
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".json" or args.out.exists():
        parser.error("Wybierz nowy plik .json.")
    report = run(args.short)
    with args.out.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
