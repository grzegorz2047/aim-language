"""Ogonek. Porównanie ONNX i specjalizowanego C dla tych samych rekordów."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load

from examples.lab7 import ogonek
from aim_lang.frames.program import FrameProgram, ort_session


FLAGS = ["-std=c17", "-O3", "-march=native", "-Wall", "-Wextra", "-shared", "-fPIC"]
NATIVE = {243: ("dense", "sparse", "pairs"), 9: ("compact", "compact_pairs")}
TRIALS = {1: 257, 128: 65, 2048: 25, 8192: 21}
SEED = 707
WARM = 5


def weights(raw):
    """Zakresy wystarczające do dokładnych sum także dla skrajnych parametrów."""
    tensors = load(raw)
    if set(tensors) - {'layers.0.weight','layers.0.bias','layers.1.weight','layers.1.bias','aim.contract'}:
        raise ValueError('Nadmiarowe warstwy.')
    result = []
    for key, shape, bound in [
        ("0.weight", (64, 243), 127), ("0.bias", (64,), 127),
        ("1.weight", (3, 64), 127), ("1.bias", (3,), 8192),
    ]:
        x = tensors.get("layers." + key)
        if (x is None or x.dtype != np.float32 or x.shape != shape
                or not np.all(np.abs(x) <= bound) or not np.all(x == np.rint(x))):
            raise ValueError(f"Niedozwolony tensor {key}.")
        result.append(np.ascontiguousarray(x, dtype=np.int16))
    return tuple(result)


def validate(rows):
    if (not isinstance(rows, np.ndarray) or rows.dtype != np.uint8 or rows.ndim != 2 or
            not rows.flags.c_contiguous or rows.shape[1] not in NATIVE):
        raise ValueError("Oczekiwano ciągłego bufora uint8[B,243] lub uint8[B,9].")
    if rows.shape[1] == 9:
        if np.any(rows > 26):
            raise ValueError("Symbol spoza zakresu 0…26.")
    elif np.any(rows.reshape(-1, 9, 27).sum(axis=2) != 1):
        raise ValueError("Każda grupa musi zawierać dokładnie jedną jedynkę.")


def encode_indices(data):
    validate(data)
    if data.shape[1] != 243:
        raise ValueError("Oczekiwano 243 bajtów.")
    return data.reshape(-1, 9, 27).argmax(axis=2).astype(np.uint8)


def oracle(rows, layers):
    """Niezależna gęsta sieć int64. Bez transpozycji wbudowanych przesunięć i tablic par."""
    w, b, v, d = (item.astype(np.int64) for item in layers)
    hidden = np.maximum(0, rows.astype(np.int64) @ w.T + b)
    return (hidden @ v.T + d).argmax(axis=1).astype(np.uint8)


def timed(fn, *args):
    start = perf_counter_ns()
    result = fn(*args)
    return result, perf_counter_ns()-start


def compile_c(dest, portable=False):
    path = (dest / (("generic" if portable else "native") +
                    (".dll" if os.name == "nt" else ".so"))).resolve()
    flags = [*FLAGS, "-DPORTABLE"] if portable else FLAGS
    subprocess.run(["gcc", *flags, str(HERE / "reference.c"), "-o", str(path)], check=True)
    return path


def address(array):
    return array.ctypes.data_as(ct.c_void_p)


class Native:
    """Tablice i biblioteka pozostają żywe przez cały pomiar."""
    def __init__(self, path, layers):
        for x, shape, limit in zip(layers, ((64,243), (64,), (3,64), (3,)),
                                   (127, 127, 127, 8192), strict=True):
            if (x.dtype != np.int16 or not x.flags.c_contiguous or x.shape != shape
                    or x.max() > limit or x.min() < -limit):
                raise ValueError("Niepoprawne wagi C.")
        self.lib, self.load_ns = timed(ct.CDLL, str(path))
        p, z = ct.c_void_p, ct.c_size_t
        self.lib.implementation.restype = ct.c_char_p
        self.implementation = self.lib.implementation().decode("ascii")
        self.lib.net_bytes.restype = self.lib.pair_bytes.restype = z
        self.net = np.empty(self.lib.net_bytes(), np.uint8)
        self.table = np.empty(self.lib.pair_bytes(), np.uint8)
        self.lib.prepare.argtypes = [p]*5
        self.lib.make_pairs.argtypes = [p]*2
        self.lib.prepare.restype = self.lib.make_pairs.restype = None
        _, self.prepare_ns = timed(self.lib.prepare, address(self.net), *map(address, layers))
        _, self.pairs_ns = timed(self.lib.make_pairs, address(self.table), address(self.net))
        signature = [p]*4 + [z, p, p]
        for name in NATIVE[243] + NATIVE[9]:
            fn = getattr(self.lib, name)
            fn.argtypes = signature
            fn.restype = None
        self.lib.sequence.argtypes = [p, *signature, z, z]
        self.lib.sequence.restype = None

    def bind(self, method, data, result, batches=1):
        # Bufory są własnością sterownika. Po związaniu zapisujemy wyłącznie
        # wycinki wcześniej sprawdzonego zbioru wejściowego.
        validate(data)
        if method not in NATIVE[data.shape[1]] or batches < 1 or len(data) % batches:
            raise ValueError("Zły format dla metody C lub podział na partie.")
        for item, (shape, dtype) in zip(result, layouts(len(data)), strict=True):
            if (item.shape != shape or item.dtype != dtype or not item.flags.c_contiguous
                    or not item.flags.writeable):
                raise ValueError("Niepoprawny bufor wyjściowy.")
        fn = getattr(self.lib, method)
        args = (address(data), *map(address, result), len(data)//batches,
                address(self.net), address(self.table))
        if batches == 1:
            return lambda: fn(*args)
        return lambda: self.lib.sequence(fn, *args, data.shape[1], batches)


def layouts(n):
    return [((n, 1), np.uint8), ((n,), np.int64), ((n,), np.int64)]


def outputs(n):
    return tuple(np.empty(shape, dtype) for shape, dtype in layouts(n))


def bind_session(session, data, result):
    io = session.io_binding()
    io.bind_cpu_input("input", data)
    for name, array in zip(("output", "length", "status"), result, strict=True):
        io.bind_output(name, "cpu", 0, array.dtype.type, array.shape, array.ctypes.data)
    return lambda: session.run_with_iobinding(io)


def check(name, result, expected):
    y, length, status = result
    bad = (y[:, 0] != expected) | (length != 1) | (status != 0)
    if bad.any():
        i = int(bad.argmax())
        raise ValueError(f"{name}, rekord {i}. Wynik {y[i,0]}, {length[i]}, {status[i]}, "
                         f"oczekiwano {expected[i]}, 1, 0.")


def sample(rows, count, rng):
    # Ciągłe wycinki rzeczywistych danych. Gdy B jest większe od korpusu,
    # po ostatnim rekordzie wracamy do pierwszego.
    return (rng.integers(len(rows)) + np.arange(count)) % len(rows)


def summary(ns):
    return {"median_us": median(ns)/1000, "p95_us": sorted(ns)[ceil(.95*len(ns))-1]/1000,
            "times_ns": ns}


def compare(rows, expected, size, trials, sessions, native):
    rng = np.random.default_rng(SEED + size)
    order = Random(SEED + size)
    data = rows[:1].repeat(size, axis=0)
    result = outputs(size)
    methods, setup = {}, {}
    for key, session in sessions.items():
        methods[key], setup[key] = timed(bind_session, session, data, result)
    for method in NATIVE[data.shape[1]]:
        methods[method], setup[method] = timed(native.bind, method, data, result)

    names = list(methods)
    samples = {key: [] for key in methods}
    for i in range(-WARM, trials):
        indices = sample(rows, size, rng)
        data[:] = rows[indices]
        target = expected[indices]
        order.shuffle(names)
        for key in names:
            for buf in result:
                buf.fill(255)
            _, ns = timed(methods[key])
            check(key, result, target)
            if i >= 0:
                samples[key].append(ns)
    best = min(NATIVE[data.shape[1]], key=lambda k: median(samples[k]))
    graph = min(sessions, key=lambda k: median(samples[k]))
    return dict(batch=size, trials=trials, bind_ns=setup,
                methods={k: summary(v) for k, v in samples.items()},
                best_native=best, best_graph=graph,
                graph_faster=sum(a < c for a, c in zip(samples[graph], samples[best], strict=True)),
                graph_over_c=median(samples[graph])/median(samples[best]))


def native_series(rows, expected, native):
    """8192 różne pozycje strumienia na powtórzenie. Pojedyncza granica Python/C."""
    rng = np.random.default_rng(SEED)
    values = {}
    for batch in (1, 128):
        indices = sample(rows, 8192, rng)
        data = np.ascontiguousarray(rows[indices])
        target = expected[indices]
        result = outputs(len(data))
        timings = {}
        for method in NATIVE[rows.shape[1]]:
            run = native.bind(method, data, result, len(data)//batch)
            elapsed = []
            for _ in range(10):
                for buf in result:
                    buf.fill(255)
                _, ns = timed(run)
                check(method, result, target)
                elapsed.append(ns)
            timings[method] = {"median_ns_per_call": median(elapsed[1:]) / (len(data)//batch),
                               "series_ns": elapsed[1:]}
        values[str(batch)] = timings
    return values


def integer_graph(layers):
    """Próba dla 243 bajtów. W1 jest już całkowite. Bez dopasowania skali na danych."""
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper

    w, b, v, d = layers
    arrays = {"first": w.T.astype(np.int8), "b": b.astype(np.float32),
              "second": v.T.astype(np.float32), "d": d.astype(np.float32),
              "one": np.array([1], np.int64), "zero": np.array([0], np.int64)}
    node = h.make_node
    graph = h.make_graph([
        node("MatMulInteger", ["input", "first"], ["product"]),
        node("Cast", ["product"], ["f"], to=T.FLOAT),
        node("Add", ["f", "b"], ["x"]),
        node("Relu", ["x"], ["hidden"]),
        node("Gemm", ["hidden", "second", "d"], ["scores"]),
        node("ArgMax", ["scores"], ["class"], axis=1, keepdims=1, select_last_index=0),
        node("Cast", ["class"], ["output"], to=T.UINT8),
        node("Shape", ["input"], ["batch"], start=0, end=1),
        node("Expand", ["one", "batch"], ["length"]),
        node("Expand", ["zero", "batch"], ["status"]),
    ], "lab7-integer", [h.make_tensor_value_info("input", T.UINT8, ["B", 243])],
        [h.make_tensor_value_info("output", T.UINT8, ["B", 1]),
         h.make_tensor_value_info("length", T.INT64, ["B"]),
         h.make_tensor_value_info("status", T.INT64, ["B"])],
        [numpy_helper.from_array(array, key) for key, array in arrays.items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def datasets():
    text = ogonek.plain((HERE / "audit.txt").read_text("utf-8"))
    real = ogonek.records(text)
    direct, _ = ogonek.encode_indices(text)
    if not len(real) or not np.array_equal(direct, encode_indices(real)):
        raise ValueError("Niezgodność wejść od edytora.")
    random = np.random.default_rng(SEED)
    symbols = random.integers(0, 27, (10000, 9), dtype=np.uint8)
    symbols[:, 4] = random.choice([ogonek.INDEX[ch] for ch in ogonek.CANDIDATES], len(symbols))
    return {"audit": real, "random": np.eye(27, dtype=np.uint8)[symbols].reshape(-1, 243)}


def peak_bytes():
    """Szczyt procesu łącznie z bibliotekami i wszystkimi porównywanymi sesjami."""
    if os.name == "nt":
        from ctypes import wintypes as w

        class Counters(ct.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), ("peak", ct.c_size_t),
                        ("other", ct.c_size_t * 7)]

        values = Counters()
        values.cb = ct.sizeof(values)
        ct.windll.kernel32.GetCurrentProcess.restype = w.HANDLE
        handle = ct.windll.kernel32.GetCurrentProcess()
        if ct.windll.psapi.GetProcessMemoryInfo(w.HANDLE(handle), ct.byref(values), values.cb):
            return int(values.peak)
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def study(dest):
    from examples.lab7.compact import compact

    binary, compile_ns = timed(compile_c, dest)
    raw = (HERE / "weights.safetensors").read_bytes()
    layers, weights_ns = timed(weights, raw)
    native = Native(binary, layers)
    safe, safe_ns = timed(FrameProgram.open, HERE / "marks.safetensors")
    integer, integer_build = timed(integer_graph, layers)
    paired, paired_build = timed(lambda: compact(raw, paired=True))
    graphs = {"marks": (HERE / "marks.onnx").read_bytes(), "integer": integer,
              "indexed": (HERE / "compact.onnx").read_bytes(), "indexed_pairs": paired}
    sessions, init = {}, {}
    for key, graph in graphs.items():
        session, load_ns = timed(ort_session, graph)
        sessions.setdefault(session.get_inputs()[0].shape[1], {})[key] = session
        init[key] = dict(load_ns=load_ns, bytes=len(graph), sha256=sha256(graph).hexdigest())
    results, native_loops = {}, {}
    for name, rows in datasets().items():
        compact_rows = encode_indices(rows)
        expected = oracle(rows, layers)
        # Każdy rekord również poza losowaniem prób czasowych.
        check("SafeTensors", safe.run(rows), expected)
        report = dict(rows=len(rows), unique=len(np.unique(compact_rows, axis=0)),
                      input_sha256=sha256(rows).hexdigest(), output_sha256=sha256(expected).hexdigest())
        for data in (rows, compact_rows):
            width = data.shape[1]
            for key, session in sessions[width].items():
                check(key, session.run(["output", "length", "status"], {"input": data}), expected)
            buffers = outputs(len(data))
            for method in NATIVE[width]:
                native.bind(method, data, buffers)()
                check(method, buffers, expected)
            trials = report[str(width)] = []
            for size, count in TRIALS.items():
                timing = compare(data, expected, size, count, sessions[width], native)
                trials.append(timing)
                print(name, width, size, "µs",
                      {k: round(v["median_us"], 3) for k, v in timing["methods"].items()}, flush=True)
            if name == "random":
                native_loops[str(width)] = native_series(data, expected, native)
        results[name] = report
    return dict(seed=SEED, warmup=WARM, threads=1,
                cpu=platform.processor(), os=platform.platform(),
                python=platform.python_version(), numpy=np.__version__, onnxruntime=ort.__version__,
                gcc=subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
                flags=FLAGS, implementation=native.implementation, compile_ns=compile_ns,
                binary_bytes=binary.stat().st_size, load_c_ns=native.load_ns, weights_ns=weights_ns,
                transform_ns=native.prepare_ns, net_bytes=native.net.nbytes,
                pair_table_ns=native.pairs_ns, pair_table_bytes=native.table.nbytes,
                safe_load_ns=safe_ns, integer_build_ns=integer_build, paired_build_ns=paired_build,
                process_peak_bytes=peak_bytes(), graphs=init, results=results, native_series=native_loops,
                weights_sha256=sha256(raw).hexdigest(),
                c_sha256=sha256((HERE/"reference.c").read_text("utf-8").encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist/lab7/native"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Podaj nowy katalog docelowy.")
    args.output.mkdir(parents=True)
    data = study(args.output)
    (args.output/"results.json").write_text(json.dumps(data, indent=2) + "\n", "utf-8", newline="\n")


if __name__ == "__main__":
    main()
