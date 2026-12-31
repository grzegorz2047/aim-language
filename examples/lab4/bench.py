"""Jednowątkowy pomiar pełnego rastra „Północ” w AIM i zoptymalizowanym C."""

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

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnxruntime as ort

from aim_lang.frames.program import FrameProgram, ort_session


HERE = Path(__file__).resolve().parent
FLAGS = ["-std=c17", "-O3", "-march=native", "-Wall", "-Wextra", "-fPIC", "-shared"]
WIDTH, HEIGHT = 192, 108
PIXELS = WIDTH * HEIGHT
SEED = 41
ORDER = 404


def timed(call, *args):
    start = perf_counter_ns()
    result = call(*args)
    return result, perf_counter_ns() - start


def compile_c(dest):
    library = (dest / ("reference.dll" if os.name == "nt" else "reference.so")).resolve()
    subprocess.run(["gcc", *FLAGS, str(HERE / "reference.c"), "-o", str(library)], check=True)
    return library


class Buffers:
    """Wspólne ciągłe bufory, z których korzystają bez kopii oba silniki."""

    def __init__(self, n):
        self.rows = np.zeros((n, 4), np.uint8)
        indices = np.arange(n) % PIXELS
        self.rows[:, 0] = indices % WIDTH
        self.rows[:, 1] = indices // WIDTH
        self.output = np.empty((n, 2), np.uint8)
        self.length = np.empty(n, np.int64)
        self.status = np.empty(n, np.int64)

    def prepare(self, phase, seed):
        self.rows[:, 2] = phase
        self.rows[:, 3] = seed

    def clear(self):
        self.output.fill(0)
        self.length.fill(-1)
        self.status.fill(-1)

    def validate(self, expected=None):
        if np.any(self.status) or np.any(self.length != 2):
            raise ValueError("Oczekiwano długości 2 i statusu 0 każdego piksela.")
        if (self.output.min() < 48 or self.output.max() > 57
                or np.any(self.output[:, 0] == 48)):
            raise ValueError("Oczekiwano dwóch cyfr ASCII z zakresu 10…99.")
        if expected is not None and not np.array_equal(self.output, expected):
            k = int(np.flatnonzero(np.any(self.output != expected, axis=1))[0])
            raise ValueError(f"Wiersz {self.rows[k].tolist()} daje {bytes(self.output[k])!r}, "
                             f"oczekiwano {bytes(expected[k])!r}.")


def bind_onnx(program, buffers, parts):
    """Przypisz każdy poziomy pas do właściwego fragmentu wynikowego rastra."""
    n = len(buffers.rows)
    if (program.width, program.spec["output"]) != (4, 2) or n % parts or n // parts > program.limit:
        raise ValueError("Niewłaściwy model lub rozmiar partii dla Północy.")
    bindings = []
    for i in range(0, n, n // parts):
        section = slice(i, i + n // parts)
        io = program.session.io_binding()
        io.bind_cpu_input("input", buffers.rows[section])
        for key in ("output", "length", "status"):
            view = getattr(buffers, key)[section]
            io.bind_output(key, "cpu", 0, view.dtype.type, view.shape, view.ctypes.data)
        bindings.append(io)

    def run():
        for io in bindings:
            program.session.run_with_iobinding(io)

    return run


def bind_c(lib, name, buffers):
    entry = getattr(lib, name)
    arrays = (buffers.rows, buffers.output, buffers.length, buffers.status)
    entry.argtypes = [ct.c_void_p] * 4 + [ct.c_size_t]
    entry.restype = None
    args = [v.ctypes.data_as(ct.c_void_p) for v in arrays] + [len(buffers.rows)]
    return lambda: entry(*args)


def summarize(times):
    ordered = sorted(times)
    p95 = ordered[ceil(0.95 * len(times)) - 1]
    return {"median_us": median(times) / 1000, "p95_us": p95 / 1000,
            "within_30fps": sum(30 * t <= 1_000_000_000 for t in times),
            "samples": len(times)}


def sequence(lib, name, arrays, expected, repeats):
    """Jedna pętla wewnątrz C nad różnymi fazami. Sprawdź każdy obraz po pomiarze."""
    n = len(expected)
    output = np.empty_like(expected)
    run = getattr(lib, name + "_sequence")
    arrays = (arrays[0], output, *arrays[1:])
    run.argtypes = [ct.c_void_p] * len(arrays) + [ct.c_size_t]
    run.restype = None
    args = [v.ctypes.data_as(ct.c_void_p) for v in arrays] + [n]
    elapsed = []
    for _ in range(repeats + 1):
        output.fill(0)
        _, ns = timed(run, *args)
        if not np.array_equal(output, expected):
            raise ValueError(f"{name}: różnica w pętli C.")
        elapsed.append(ns / n / 1000)
    return {"rounds_us_per_frame": elapsed[1:], "median_us_per_frame": median(elapsed[1:])}


def one_pixel(program, lib):
    b = Buffers(1)
    b.prepare(0, SEED)
    methods = {"onnx": bind_onnx(program, b, 1), "direct": bind_c(lib, "direct", b)}
    result = {}
    for key, run in methods.items():
        for _ in range(10):
            run()
        b.validate()
        result[key] = summarize([timed(run)[1] for _ in range(257)])
    return result


def bind_image(session, pair, image):
    io = session.io_binding()
    io.bind_cpu_input("input", pair)
    io.bind_output("output", "cpu", 0, np.uint8, image.shape, image.ctypes.data)
    return lambda: session.run_with_iobinding(io)


def bind_indexed(lib, name, pair, image):
    fn = getattr(lib, name)
    fn.argtypes = [ct.c_void_p, ct.c_void_p]
    fn.restype = None
    args = [v.ctypes.data_as(ct.c_void_p) for v in (pair, image)]
    return lambda: fn(*args)


def compare_indexed(lib, expected, rounds, warmup):
    raw = (HERE / "raster.onnx").read_bytes()
    session, setup = timed(ort_session, raw)
    lib.prepare_backgrounds.argtypes = []
    lib.prepare_backgrounds.restype = None
    _, prepare = timed(lib.prepare_backgrounds)
    image = np.empty((HEIGHT, WIDTH), np.uint8)
    pair = np.empty(2, np.uint8)
    run, binding = timed(bind_image, session, pair, image)
    methods = {"raster_onnx": run}
    for key in ("indexed", "layered"):
        methods[key] = bind_indexed(lib, key, pair, image)
    refs = ((expected[:, :, 0] - 48) * 10 + expected[:, :, 1] - 48).reshape(-1, HEIGHT, WIDTH)
    # Dodatkowe ziarna sprawdzają, czy model i tablice zależą od obu parametrów.
    b = Buffers(PIXELS)
    direct = bind_c(lib, "direct", b)
    for i in range(warmup):
        pair[:] = i * 83 % 256, (SEED + i * 77) % 256
        b.prepare(*pair)
        direct()
        b.validate()
        target = (b.output[:, 0] - 48) * 10 + b.output[:, 1] - 48
        for key, run in methods.items():
            image.fill(0)
            run()
            if not np.array_equal(image.ravel(), target):
                raise ValueError(f"{key}: błąd podczas rozgrzewki dla {pair.tolist()}.")

    order = list(methods)
    random = Random(ORDER)
    results = {key: [] for key in methods}
    for _ in range(rounds):
        for phase, target in enumerate(refs):
            pair[:] = phase, SEED
            random.shuffle(order)
            for key in order:
                image.fill(0)
                _, ns = timed(methods[key])
                results[key].append(ns)
                if not np.array_equal(image, target):
                    raise ValueError(f"{key}: inny obraz dla fazy {phase}.")
    stats = {k: {**summarize(v), "times_ns": v} for k, v in results.items()}
    native = min(("indexed", "layered"), key=lambda k: stats[k]["median_us"])
    pairs = np.empty((len(refs), 2), np.uint8)
    pairs[:, 0] = np.arange(len(refs))
    pairs[:, 1] = SEED
    sequence_times = {}
    for key in ("indexed", "layered"):
        sequence_times[key] = sequence(lib, key, (pairs,), refs, rounds)
    return {"measurements": stats, "best_c": native, "native_loops": sequence_times,
            "aim_wins": sum(a < c for a, c in zip(results["raster_onnx"], results[native])),
            "c_over_aim": median(results[native]) / median(results["raster_onnx"]),
            "onnx_session_us": setup / 1000, "onnx_bind_us": binding / 1000,
            "background_bytes": PIXELS * 256, "background_setup_us": prepare / 1000,
            "onnx_sha256": sha256(raw).hexdigest(), "indices_sha256": sha256(refs).hexdigest()}


def compare(program, lib, frames, rounds, warmup):
    b = Buffers(PIXELS)
    methods = {}
    setup = {}
    for parts in (1, 4, 12):
        if PIXELS // parts <= program.limit:
            name = f"onnx_{parts}"
            methods[name], ns = timed(bind_onnx, program, b, parts)
            setup[name] = ns / 1000
    for name in ("direct", "raster"):
        methods[name], ns = timed(bind_c, lib, name, b)
        setup[name] = ns / 1000
    for i in range(warmup):
        b.prepare(i * 83 % 256, (SEED + i) % 256)
        reference = None
        for key, run in methods.items():
            b.clear()
            run()
            b.validate(reference)
            if reference is None:
                reference = b.output.copy()

    expected = np.empty((frames, PIXELS, 2), np.uint8)
    for phase in range(frames):
        b.prepare(phase, SEED)
        b.clear()
        methods["direct"]()
        b.validate()
        expected[phase] = b.output

    order = list(methods)
    random = Random(ORDER)
    results = {key: [] for key in methods}
    for _ in range(rounds):
        for phase in range(frames):
            b.prepare(phase, SEED)
            random.shuffle(order)
            for key in order:
                b.clear()
                _, ns = timed(methods[key])
                results[key].append(ns)
                try:
                    b.validate(expected[phase])
                except ValueError as exc:
                    raise ValueError(f"{key}: {exc}") from exc

    stats = {key: {**summarize(times), "bind_us": setup[key], "times_ns": times}
             for key, times in results.items()}
    onnx = min((k for k in stats if k.startswith("onnx")), key=lambda k: stats[k]["median_us"])
    native = min(("direct", "raster"), key=lambda k: stats[k]["median_us"])
    batch = np.broadcast_to(b.rows, (frames, PIXELS, 4)).copy()
    batch[:, :, 2] = np.arange(frames)[:, None]
    batch[:, :, 3] = SEED
    arrays = (batch, b.length, b.status)
    sequences = {k: sequence(lib, k, arrays, expected, rounds) for k in ("direct", "raster")}
    return {"measurements": stats, "best_onnx": onnx, "best_c": native,
            "aim_wins": sum(a < c for a, c in zip(results[onnx], results[native])),
            "c_over_aim": median(results[native]) / median(results[onnx]),
            "one_pixel": one_pixel(program, lib), "native_loops": sequences,
            "ascii_sha256": sha256(expected).hexdigest(),
            "full_image": compare_indexed(lib, expected, rounds, warmup),
            "pixels_checked_per_method": PIXELS * frames * rounds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist/lab4-bench"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--frames", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=12)
    args = parser.parse_args()
    if (args.output.exists() or not 1 <= args.frames <= 256
            or args.rounds < 1 or args.warmup < 1):
        parser.error("Podaj nowy katalog, 1…256 klatek i dodatnie liczby rund oraz rozgrzewek.")
    args.output.mkdir(parents=True)
    library, compile_ns = timed(compile_c, args.output)
    lib, load_ns = timed(ct.CDLL, str(library))
    program, onnx_ns = timed(FrameProgram.open, HERE / "north.onnx")
    result = compare(program, lib, args.frames, args.rounds, args.warmup)
    gcc = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    report = dict(gcc=gcc, flags=FLAGS, cpu=platform.processor(), os=platform.platform(),
                  python=platform.python_version(), numpy=np.__version__, ort=ort.__version__,
                  threads=1, seed=SEED, order_seed=ORDER, width=WIDTH, height=HEIGHT,
                  frames=args.frames, rounds=args.rounds, warmup=args.warmup,
                  compile_us=compile_ns / 1000, load_c_us=load_ns / 1000, load_onnx_us=onnx_ns / 1000,
                  onnx_sha256=program.digest, c_sha256=sha256((HERE / "reference.c").read_text("utf-8").encode("utf-8")).hexdigest(),
                  **result)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for key, row in {**result["measurements"], **result["full_image"]["measurements"]}.items():
        print(key, f"p50 {row['median_us']:.2f} µs, p95 {row['p95_us']:.2f} µs,",
              f"30 kl./s {row['within_30fps']}/{row['samples']}")


if __name__ == "__main__":
    main()
