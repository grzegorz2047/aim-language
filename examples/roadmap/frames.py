"""Ręczny eksperyment dla pełnych par bajtów. Nie jest częścią kompilatora AIM."""
import argparse
import json
from pathlib import Path
import platform
import random
from struct import iter_unpack
import sys
from time import perf_counter_ns

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx.helper import make_graph, make_model, make_node as op, make_opsetid, make_tensor_value_info as port
from onnx.numpy_helper import from_array
import onnxruntime as ort
from safetensors.numpy import load

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.lab import planner
from aim_lang.core.streaming import Stream


FULL = planner.HERE / "press.opt.stream.onnx"
SEED = 42
WARMUP = 20


def graph_bytes():
    """Ten konkretny graf odtwarza reguły press.aim na pełnych niezależnych parach."""
    layers = load((planner.HERE / "capacity.safetensors").read_bytes())
    tensors = {k: v for k, v in layers.items() if k.startswith("layers.")}
    tensors.update(shape=[-1, 2], flat=[-1], ascii=48, c0=[0], c1=[1], zero=np.float32(0),
                   maximum=np.float32(15), dash=45, question=63, lf=10)
    nodes = [
        op("Reshape", ["input", "shape"], ["frames"]),
        op("Cast", ["frames"], ["x"], to=T.FLOAT),
        op("Gemm", ["x", "layers.0.weight", "layers.0.bias"], ["a"], transB=1),
        op("Relu", ["a"], ["b"]),
        op("Gemm", ["b", "layers.1.weight", "layers.1.bias"], ["scores"], transB=1),
        op("ArgMax", ["scores"], ["id"], axis=1, keepdims=1),
        op("Add", ["id", "ascii"], ["codes"]),
        op("Gather", ["x", "c0"], ["jobs"], axis=1),
        op("Gather", ["x", "c1"], ["risk"], axis=1),
        op("Greater", ["risk", "maximum"], ["invalid"]),
        op("Equal", ["jobs", "zero"], ["empty"]),
        op("Where", ["empty", "dash", "codes"], ["maybe"]),
        op("Where", ["invalid", "question", "maybe"], ["encoded"]),
        op("Shape", ["encoded"], ["dims"]),
        op("Expand", ["lf", "dims"], ["sep"]),
        op("Concat", ["encoded", "sep"], ["lines"], axis=1),
        op("Reshape", ["lines", "flat"], ["packed"]),
        op("Cast", ["packed"], ["output"], to=T.UINT8),
    ]
    graph = make_graph(nodes, "Press pairs", [port("input", T.UINT8, ["N"])],
                       [port("output", T.UINT8, ["N"])],
                       initializer=[from_array(np.asarray(v), k) for k, v in tensors.items()])
    model = make_model(graph, opset_imports=[make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def open_graph(raw):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])


def check_pairs(data):
    if not isinstance(data, bytes) or len(data) % 2:
        raise ValueError("Oczekiwano pełnych par bajtów (liczba zleceń, ryzyko).")


def predict(session, data):
    check_pairs(data)
    if not data:
        return b""
    return session.run(["output"], {"input": np.frombuffer(data, np.uint8)})[0].tobytes()


def exact_reference():
    """Policz domenę bez wag sieci i bez korzystania z gotowych progów."""
    tails = planner.tails()
    answers = bytearray()
    for risk in range(256):
        if risk >= planner.RISKS:
            answers.extend(b"?\n" * 256)
            continue
        dist = planner.active_slots(risk)
        answers.extend(b"-\n")
        for jobs in range(1, 256):
            answers.extend((48 + planner.solve_with_dist(jobs, dist, tails), 10))
    return bytes(answers)


def make_table():
    """Wyznacz progi raz, aby przygotowanie tabeli nie wymagało 4080 pełnych obliczeń."""
    thresholds = planner.frontiers(planner.tails())
    table = bytearray(b"?\n" * 65536)
    for risk in range(planner.RISKS):
        begin = 512 * risk
        table[begin] = ord("-")
        for jobs in range(1, 256):
            table[begin + 2 * jobs] = 48 + planner.lookup(thresholds, jobs, risk)
    return bytes(table)


def lookup_bytes(table, data):
    check_pairs(data)
    if len(data) == 2:
        pos = 2 * (data[0] + 256 * data[1])
        return table[pos:pos+2]
    return b"".join(table[2*i:2*i+2] for i, in iter_unpack("<H", data))


def lookup_numpy(view, data):
    check_pairs(data)
    return view[np.frombuffer(data, dtype="<u2")].tobytes()


def elapsed(fn):
    start = perf_counter_ns()
    result = fn()
    return result, round((perf_counter_ns() - start) / 1e6, 3)


def sample(fn, batches, expected):
    durations = []
    for i, (data, answer) in enumerate(zip(batches, expected, strict=True)):
        start = perf_counter_ns()
        actual = fn(data)
        dt = perf_counter_ns() - start
        if actual != answer:
            raise ValueError(f"Niezgodny wynik dla partii {i}.")
        if i >= WARMUP:
            durations.append(dt)
    median, p95 = np.percentile(durations, [50, 95]) / 1000
    return {"p50_us": round(float(median), 4), "p95_us": round(float(p95), 4),
            "p50_us_per_pair": round(float(median) * 2 / len(batches[0]), 6)}


def measure(repeats):
    if not 1 <= repeats <= 512:
        raise ValueError("Liczba powtórzeń musi należeć do zakresu 1…512.")
    raw, build_ms = elapsed(graph_bytes)
    session, load_ms = elapsed(lambda: open_graph(raw))
    full, full_ms = elapsed(lambda: Stream.open(FULL))
    table, table_ms = elapsed(make_table)
    reference, reference_ms = elapsed(exact_reference)
    view = np.frombuffer(table, np.uint8).reshape(65536, 2)
    methods = {
        "prototype_onnx": lambda data: predict(session, data),
        "python_table": lambda data: lookup_bytes(table, data),
        "numpy_table": lambda data: lookup_numpy(view, data),
    }
    # Indeks j + 256*r czytamy z pary bajtów w porządku little-endian.
    domain = np.arange(65536, dtype="<u2").tobytes()
    for name, fn in methods.items():
        if fn(domain) != reference:
            raise ValueError(f"{name} zwraca błędny wynik dla pełnej domeny.")
    probe = bytes([0, 0, 0, 16, 1, 255, 255, 15, 96, 7, 97, 7, 100, 5, 100, 0])
    if full.feed(probe, final=True) != predict(session, probe):
        raise ValueError("Wynik różny od AIM 3.0.")
    full.reset()

    rng = random.Random(SEED)
    timings = {}
    for count in (1, 32, 1024):
        batches = [bytes(b for _ in range(count) for b in (rng.randint(1, 255), rng.randint(0, 15)))
                   for _ in range(WARMUP + repeats)]
        expected = [lookup_bytes(reference, data) for data in batches]
        variants = dict(methods)
        if count == 1:
            variants["aim3_onnx_stream"] = full.feed
        timings[count] = {name: sample(fn, batches, expected) for name, fn in variants.items()}
    return {
        "python": platform.python_version(), "numpy": np.__version__, "onnxruntime": ort.__version__,
        "host": platform.platform(), "cpu": platform.processor(), "ort_threads": 1,
        "seed": SEED, "warmup": WARMUP, "repeats": repeats, "verified_pairs": 65536,
        "aim3_probe_pairs": len(probe) // 2, "aim3_timed_pairs": repeats,
        "bytes": {"prototype": len(raw), "aim3": FULL.stat().st_size, "table": len(table)},
        "setup_ms": {"prototype_build": build_ms, "prototype_open": load_ms,
                     "aim3_open": full_ms, "table": table_ms, "reference": reference_ms},
        "timings_by_batch": timings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=130,
                        help="Liczba mierzonych partii po rozgrzewce (1…512).")
    args = parser.parse_args()
    try:
        print(json.dumps(measure(args.repeats), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"frames: {error}\n")
