"""Porównaj decyzje dla wszystkich par wejścia i mierz pojedyncze plany."""
import argparse
import json
from pathlib import Path
import platform
import random
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aim_lang.core.compiler import compile_source
from examples.lab import planner as p
from aim_lang.core.sparse import output_pair
from aim_lang.core.streaming import Stream


def timed(fn):
    start = perf_counter_ns()
    result = fn()
    return result, round((perf_counter_ns() - start) / 1e6, 4)


def sample(fn, pairs, expected):
    for frame in pairs[:8]:
        fn(frame)
    times = []
    for frame, want in zip(pairs, expected, strict=True):
        t = perf_counter_ns()
        actual = fn(frame)
        times.append(perf_counter_ns() - t)
        if actual != want:
            raise ValueError(f"Niezgodny plan dla {list(frame)}. Wynik {actual!r}, oczekiwano {want!r}.")
    median, p95 = np.percentile(times, [50, 95]) / 1000
    return {"median_us": round(float(median), 3), "p95_us": round(float(p95), 3)}


def compile_pair(root, limits):
    code = (p.HERE / "press.aim").read_text("utf-8")
    (root / "capacity.safetensors").write_bytes(p.encode(limits))
    weights = compile_source(code, base_dir=root, optimize=True, layout="sparse")
    blobs = output_pair(weights, "sparse", stream=True)
    for ext, raw in zip(("safetensors", "onnx"), blobs, strict=True):
        (root / ("press." + ext)).write_bytes(raw)
    return {ext: len(raw) for ext, raw in zip(("safetensors", "onnx"), blobs, strict=True)}


def line(n):
    return bytes([48+n, 10])


def sweep(stream, exact):
    # Granice nieparzystych porcji przecinają ramki dwubajtowe.
    data = b"".join(bytes((q, risk)) for risk in range(p.RISKS) for q in range(256))
    outputs = [stream.feed(data[start:start+251]) for start in range(0, len(data), 251)]
    actual = b"".join(outputs) + stream.feed(final=True)
    expected = b"".join(line(exact(q, risk)) if q else b"-\n"
                        for risk in range(p.RISKS) for q in range(256))
    if actual != expected:
        raise ValueError("Rozbieżność z dokładnym planowaniem przy pełnym przeglądzie.")
    stream.reset()
    return len(data) // 2


def measure(count, check_all):
    if not 1 <= count <= p.MAX_JOBS * p.RISKS:
        raise ValueError("Liczba zapytań musi należeć do zakresu 1…4080.")
    table, tails_ms = timed(p.tails)
    limits, limits_ms = timed(lambda: p.frontiers(table))
    distributions, cache_ms = timed(lambda: [p.active_slots(r) for r in range(p.RISKS)])
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        sizes, build_ms = timed(lambda: compile_pair(root, limits))
        graph, load_ms = timed(lambda: Stream.open(root / "press.onnx"))
        safe, safe_load_ms = timed(lambda: Stream.open(root / "press.safetensors"))
    # Ani pliki źródłowe ani gotowe wagi nie będą odczytywane przy kolejnych zapytaniach.
    def exact(q, risk):
        return p.solve_with_dist(q, distributions[risk], table)

    rng = random.Random(42)
    pairs = [bytes([v % 255 + 1, v // 255]) for v in rng.sample(range(255*p.RISKS), count)]
    expected = [line(exact(*frame)) for frame in pairs]
    checked = {}
    if check_all:
        for name, stream in (("onnx", graph), ("safetensors", safe)):
            checked[name] = sweep(stream, exact)
    return {
        "python": platform.python_version(), "numpy": np.__version__, "onnxruntime": ort.__version__,
        "platform": platform.platform(), "cpu": platform.processor(), "threads_ort": 1,
        "requests": count, "sample_seed": 42, "warmup": min(count, 8),
        "checked_each": checked, "bytes": sizes,
        "prepare_ms": {"binomial": tails_ms, "distributions": cache_ms, "limits": limits_ms,
                       "compile_pair": build_ms, "load_onnx": load_ms, "load_safetensors": safe_load_ms},
        "query": {
            "python_recompute": sample(lambda f: line(p.solve(*f, table)), pairs, expected),
            "python_cached_dist": sample(lambda f: line(exact(*f)), pairs, expected),
            "python_limits": sample(lambda f: line(p.lookup(limits, *f)), pairs, expected),
            "aim_onnx": sample(graph.feed, pairs, expected),
            "aim_safetensors": sample(safe.feed, pairs, expected),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--quick", action="store_true", help="Pomiń tylko przegląd całej domeny")
    args = parser.parse_args()
    try:
        print(json.dumps(measure(args.count, not args.quick), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"bench: {error}\n")
