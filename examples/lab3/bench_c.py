"""Porównaj ster i klasyfikator cyfr z kodem C kompilowanym lokalnie."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
import onnxruntime as ort

from examples.lab2.bench import session, timed
from examples.lab3 import build, shoal
from examples.roadmap.specialize import specialize, bound_runner


HERE = shoal.HERE
FLAGS = ["-std=c17", "-O3", "-march=native", "-ffast-math", "-Wall", "-Wextra",
         "-fPIC", "-shared"]


def compile_c(dest):
    library = (dest / ("native.dll" if os.name == "nt" else "native.so")).resolve()
    subprocess.run(["gcc", *FLAGS, str(HERE / "native.c"), "-o", str(library)], check=True)
    return ct.CDLL(str(library))


def openblas():
    """Opcjonalny ABI OpenBLAS ILP64 z pakietu NumPy na Windows lub Linuksie."""
    folder = Path(np.__file__).resolve().parent.parent / "numpy.libs"
    for path in folder.glob("*openblas*"):
        if path.suffix not in (".dll", ".so") and ".so." not in path.name:
            continue
        try:
            return ct.CDLL(str(path)).scipy_cblas_sgemm64_
        except (AttributeError, OSError):
            continue
    return None


def load_digits():
    path = HERE.parent / "lab2" / "fields.batch4.onnx"
    model = onnx.load_model_from_string(path.read_bytes())
    arrays = {a.name: onnx.numpy_helper.to_array(a) for a in model.graph.initializer}
    layers = [(arrays[f"layers.{i}.weight"], arrays[f"layers.{i}.bias"]) for i in range(6)]
    for (w, bias), rows, cols in zip(layers, [128]*5+[10], [64]+[128]*5):
        if w.shape != (rows, cols) or bias.shape != (rows,) or w.dtype != np.float32:
            raise ValueError("Oczekiwano klasyfikatora Lab 02 o wymiarach 64 → 5×128 → 10.")
    return layers


def pack(layers):
    blocks = []
    for weight, bias in layers:
        matrix = np.vstack((bias, weight.T))
        if len(bias) == 10:
            matrix = np.pad(matrix, ((0, 0), (0, 6)))
        blocks.append(matrix.ravel())
    return np.concatenate(blocks)


def native(lib, name, n, layers=None, gemm=None):
    fn = getattr(lib, name)
    width = 8 if name == "steer" else 64
    types = [ct.c_char_p, ct.c_void_p, ct.c_int]
    out = ct.create_string_buffer(n)
    args = [out, n]
    if layers is not None:
        params = pack(layers)
        args.append(params.ctypes.data_as(ct.c_void_p))
        types.append(ct.c_void_p)
    if name == "blas64":
        work = np.empty((2, n, 128), np.float32)
        args.extend([gemm, work.ctypes.data_as(ct.c_void_p)])
        types.extend([ct.c_void_p, ct.c_void_p])
    fn.argtypes = types
    fn.restype = None

    def execute(data):
        if not isinstance(data, bytes) or len(data) != width*n:
            raise ValueError("Niewłaściwa liczba bajtów dla jądra C.")
        fn(data, *args)
        return out.raw

    return execute


def steering_runner(raw, n):
    runtime = session(raw)
    frames = len(runtime.get_inputs()[0].shape) == 2
    x, y = np.empty(n*8, np.uint8), np.empty(n, np.uint8)
    io = runtime.io_binding()
    io.bind_cpu_input("input", x.reshape(n, 8) if frames else x)
    io.bind_output("output", "cpu", 0, np.uint8, (n, 1) if frames else (n,), y.ctypes.data)
    if frames:
        sizes, statuses = np.empty(n, np.int64), np.empty(n, np.int64)
        io.bind_output("length", "cpu", 0, np.int64, (n,), sizes.ctypes.data)
        io.bind_output("status", "cpu", 0, np.int64, (n,), statuses.ctypes.data)

    def run(data):
        if len(data) != x.size:
            raise ValueError("Niewłaściwy rozmiar danych steru.")
        x[:] = np.frombuffer(data, np.uint8)
        runtime.run_with_iobinding(io)
        if frames and (np.any(statuses) or np.any(sizes != 1)):
            raise ValueError("Błąd steru w ramce.")
        return y.tobytes()

    return run


def study(jobs, factories, reference, rounds):
    methods, stats = {}, {}
    for name, (fn, *args) in factories.items():
        methods[name], setup = timed(fn, *args)
        result = b"".join(methods[name](job) for job in jobs)
        if result != reference:
            raise ValueError(f"{name} zwraca inny ciąg znaków.")
        stats[name] = dict(prepare_us=setup, rounds_us=[])

    def sweep(run):
        for job in jobs:
            run(job)

    order = list(methods)
    rng = random.Random(42)
    for _ in range(rounds):
        rng.shuffle(order)
        for key in order:
            _, elapsed = timed(sweep, methods[key])
            stats[key]["rounds_us"].append(round(elapsed / len(jobs), 4))
    for item in stats.values():
        item["median_us"] = median(item["rounds_us"])
    fastest = min((k for k in stats if k != "onnx"), key=lambda k: stats[k]["median_us"])
    c, aim = stats[fastest], stats["onnx"]
    return dict(calls=len(jobs), methods=stats, best_c=fastest,
                ratio=c["median_us"] / aim["median_us"],
                wins=sum(a < b for a, b in zip(aim["rounds_us"], c["rounds_us"])))


def steering(lib, rounds, legacy=False):
    if legacy:
        raw, export = timed(build.specialize, HERE)
    else:
        raw = (HERE / "shoal.frame.onnx").read_bytes()
        export = None
    choose = shoal.controller(HERE / "shoal.frame.onnx")
    sim = shoal.Lagoon(choose)
    jobs, expected = [], []
    while not sim.finished:
        sim.pointer[:] = shoal.GOALS[sim.done]
        rows = sim.sensors()
        jobs.append(rows.tobytes())
        expected.append((choose(rows) + 48).tobytes())
        sim.advance()
    n = shoal.SCHOOL
    factories = {"onnx": (steering_runner, raw, n), "steer": (native, lib, "steer", n)}
    row = study(jobs, factories, b"".join(expected), rounds)
    return dict(problem="shoal" if legacy else "frames", batch=n, export_us=export, goals=sim.done, **row)


def digits(lib, gemm, dataset, rounds):
    data = np.loadtxt(dataset / "test.csv", delimiter=",", skiprows=1, dtype=int)
    if (data.shape != (1797, 65) or np.any(data < 0) or np.any(data[:, :-1] > 16)
            or np.any(data[:, -1] > 9)):
        raise ValueError("Użyj test.csv z przykładu UCI.")
    x = data[:, :-1].astype(np.uint8)
    layers = load_digits()
    values = x.astype(np.float64)
    for weight, bias in layers[:-1]:
        values = np.maximum(0, values @ weight.T + bias)
    weight, bias = layers[-1]
    expected = (values @ weight.T + bias).argmax(axis=1)
    correct = int((expected == data[:, -1]).sum())
    for n in (1, 4, 12, 24, 64, 96, 192, 768):
        raw, export = timed(specialize, layers, n)
        ids = np.arange(len(x) + (-len(x) % n)) % len(x)
        jobs = [job.tobytes() for job in x[ids].reshape(-1, n, 64)]
        reference = (expected[ids] + 48).astype(np.uint8).tobytes()
        factories = {"onnx": (bound_runner, raw, n), "direct": (native, lib, "direct", n, layers)}
        for size in (4, 6):
            name = f"avx{size}"
            if n >= size and hasattr(lib, name):
                factories[name] = (native, lib, name, n, layers)
        if gemm is not None:
            factories["blas64"] = (native, lib, "blas64", n, layers, gemm)
        row = study(jobs, factories, reference, rounds)
        yield dict(problem="digits", batch=n, export_us=export, correct=correct, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Opcjonalny katalog UCI z test.csv")
    parser.add_argument("--output", type=Path, default=Path("dist/lab3"))
    parser.add_argument("--legacy", action="store_true", help="Pomiar adaptera dla AIM 3.0")
    parser.add_argument("--rounds", type=int, default=11)
    args = parser.parse_args()
    if args.rounds < 3 or args.output.exists():
        parser.error("Wybierz nowy katalog i przynajmniej trzy rundy.")
    args.output.mkdir(parents=True)
    lib, compile_us = timed(compile_c, args.output)
    gemm = openblas() if args.dataset else None
    results = [steering(lib, args.rounds, args.legacy)]
    if args.dataset:
        results.extend(digits(lib, gemm, args.dataset, args.rounds))
    for row in results:
        stats = row["methods"]
        print(row["problem"], row["batch"],
              {key: round(t["median_us"], 2) for key, t in stats.items()},
              f"C / ONNX {row['ratio']:.2f}×, wygrane ONNX {row['wins']}/{args.rounds}")
    gcc = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    report = dict(gcc=gcc, flags=FLAGS, cpu=platform.processor(), os=platform.platform(),
                  python=platform.python_version(), numpy=np.__version__, onnx=onnx.__version__,
                  ort=ort.__version__, blas=blas.get("name"), blas_version=blas.get("version"),
                  threads=1, compile_load_us=compile_us, rounds=args.rounds, results=results)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
