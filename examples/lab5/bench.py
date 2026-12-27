"""Pracownia mozaiki. Porównanie całych map kolorów na jednym wątku CPU."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
from time import perf_counter_ns

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import onnxruntime as ort

if __package__:
    from .art import toucan
    from .mosaic import HERE, RGB, records, resize
    from .specialize import compact
else:
    from art import toucan
    from mosaic import HERE, RGB, records, resize
    from specialize import compact


FLAGS = ["-std=c17", "-O3", "-march=native", "-Wall", "-Wextra", "-shared", "-fPIC"]
SIDE = 316
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])


def oracle(rows):
    x, y = rows[:, 3:5].T
    shift = (2*BAYER[y % 4, x % 4] - 15) * rows[:, 5]
    delta = rows[:, None, :3].astype(np.int32) + shift[:, None, None] - RGB
    cost = np.sum(delta**2 * [3, 6, 2], axis=2)
    cost[rows[:, 6:] == 0] = 1_000_000
    return cost.argmin(axis=1).astype(np.uint8)


def timed(fn, *args):
    start = perf_counter_ns()
    result = fn(*args)
    return result, (perf_counter_ns()-start)/1000


def compile_c(dest):
    path = (dest / ("paint.dll" if os.name == "nt" else "paint.so")).resolve()
    subprocess.run(["gcc", *FLAGS, str(HERE / "reference.c"), "-o", str(path)], check=True)
    lib = ct.CDLL(str(path))
    for name in ("direct", "channels", "lookup", "prepare", "precompute"):
        fn = getattr(lib, name)
        fn.restype = None
        if name in ("prepare", "precompute"):
            fn.argtypes = [ct.c_void_p] * (3 if name == "prepare" else 2)
        else:
            fn.argtypes = [ct.c_void_p]*4 + [ct.c_size_t, ct.c_void_p]
    return lib


def tables(lib, mask):
    table = np.empty((3, SIDE, 24), dtype=np.uint32)
    lib.prepare(table.ctypes.data, RGB.ctypes.data, mask.ctypes.data)
    return table


def cache(lib, table):
    full = np.empty((SIDE, SIDE, SIDE), np.uint8)
    lib.precompute(full.ctypes.data, table.ctypes.data)
    return full


def bound(raw, data, result):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    runtime = ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])
    io = runtime.io_binding()
    io.bind_cpu_input("input", data)
    for name, array in result.items():
        io.bind_output(name, "cpu", 0, array.dtype.type, array.shape, array.ctypes.data)
    return lambda: runtime.run_with_iobinding(io)


def native(fn, data, result, parameter):
    args = (data.ctypes.data, *(v.ctypes.data for v in result.values()), len(data), parameter.ctypes.data)
    return lambda: fn(*args)


def images(photo, edge, mask, rng):
    demo = resize(photo, edge)
    h, w, _ = demo.shape
    y, x = np.indices((h, w))
    gradient = np.stack([255*x//w, 255*y//h, 255*(x+y)//(w+h)], axis=2)
    datasets = []
    for level in range(3):
        for rgb in (demo, gradient, rng.integers(0, 256, (h, w, 3)),
                    np.clip(demo+rng.integers(-15, 16, (h, w, 3)), 0, 255)):
            rows = records(rgb.astype(np.uint8), level, mask)
            datasets.append((rows, oracle(rows)))
    return h, w, datasets


def study(raw, photo, edge, mask, rounds, lib, table, full):
    h, w, jobs = images(photo, edge, mask, np.random.default_rng(42))
    data = np.empty_like(jobs[0][0])
    result = dict(output=np.empty((h*w, 1), np.uint8),
                  length=np.empty(h*w, np.int64), status=np.empty(h*w, np.int64))
    simplified, export = timed(compact, h, w, mask)
    methods, stats = {}, {}
    for key, fn, parameter in [
        ("aim", bound, raw), ("compact", bound, simplified), ("direct", lib.direct, RGB),
        ("channels", lib.channels, table), ("lookup", lib.lookup, full)
    ]:
        if fn is bound:
            run, bind = timed(bound, parameter, data, result)
        else:
            run, bind = timed(native, fn, data, result, parameter)
        methods[key] = run
        stats[key] = dict(bind_us=bind, rounds_us=[])
    order = list(methods)
    rng = random.Random(42)
    for step in range(rounds+1):
        times = {key: [] for key in methods}
        rng.shuffle(jobs)
        for rows, expected in jobs:
            data[:] = rows
            rng.shuffle(order)
            for key in order:
                for output in result.values():
                    output.fill(255)
                _, us = timed(methods[key])
                if (not np.array_equal(result["output"][:, 0], expected)
                        or np.any(result["status"]) or np.any(result["length"] != 1)):
                    raise ValueError(f"Niezgodny obraz, status lub długość w {key}.")
                times[key].append(us)
        if step:
            for key, values in times.items():
                stats[key]["rounds_us"].append(round(sum(values)/len(values), 4))
    for timing in stats.values():
        timing["median_us"] = median(timing["rounds_us"])
    print(f"{w}×{h}, paleta {sum(map(int,mask))}",
          {k: round(t["median_us"], 2) for k, t in stats.items()}, flush=True)
    return dict(width=w, height=h, export_compact_us=export,
                checked_cells_per_method=h*w*len(jobs)*rounds, methods=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=HERE / "mosaic.onnx")
    parser.add_argument("--output", type=Path, default=Path("dist/lab5-bench"))
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--short", action="store_true", help="Tylko 24 × 18 i pełna paleta")
    args = parser.parse_args()
    if args.rounds < 3 or args.output.exists():
        parser.error("Wybierz nowy katalog i przynajmniej trzy rundy.")
    raw = args.model.read_bytes()
    args.output.mkdir(parents=True)
    lib, compile_us = timed(compile_c, args.output)
    results = []
    photo = toucan()
    for every in ((1,) if args.short else (1, 3)):
        mask = (np.arange(24) % every == 0).astype(np.uint8)
        table, prep_us = timed(tables, lib, mask)
        full, cache_us = timed(cache, lib, table)
        trials = [study(raw, photo, edge, mask, args.rounds, lib, table, full)
                  for edge in ((24,) if args.short else (24, 56, 160))]
        results.append(dict(palette=np.flatnonzero(mask).tolist(), channel_setup_us=prep_us,
                            lut_setup_us=cache_us, channels_bytes=table.nbytes, lut_bytes=full.nbytes,
                            trials=trials))
        del full
    report = dict(gcc=subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
                  flags=FLAGS, cpu=platform.processor(), os=platform.platform(), threads=1,
                  python=platform.python_version(), numpy=np.__version__, ort=ort.__version__,
                  model=args.model.name, compile_load_us=compile_us, rounds=args.rounds, results=results)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
