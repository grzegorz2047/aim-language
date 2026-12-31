"""Eksperymentalna specjalizacja jednego rodzaju pętli AIM do stałej liczby pełnych pól."""

import argparse
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter_ns

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
import onnxruntime as ort

from aim_lang.core.compiler import Program, compile_program
from examples.lab2 import bench
from aim_lang.core.models import export_classifier
from aim_lang.core.training import load_datasets


# Ścisły wzorzec tokenów z parsera AIM. Nie wolno pominąć dodatkowej reguły.
FRAME = """let pixels : [ u8 ; 64 ] = [ 0 ; 64 ]
let i : u7 = 0
for b in input {
    pixels [ i ] = b
    i = wrap ( i + 1 )
    if i == 64 { print digit ( pixels ) i = 0 }
}
if i != 0 { print "!" }""".split()


def prepare(source, directory):
    program = Program(source, directory)
    if (program.functions or program.groups or program.policies
            or [t for t, _ in program.script] != FRAME or set(program.sizes) != {"digit"}
            or program.sizes["digit"][0] != 64 or program.sizes["digit"][-1] > 10):
        raise ValueError("Poza zakresem eksperymentu. Wymagana pętla z fields.aim i 2…10 klas.")
    compile_program(program, layout="sparse")
    return program.models["digit"]


def specialize(layers, n):
    """Generuj uint8[64*n] → uint8[n] z przekształceniem wejścia i wydrukiem cyfr."""
    if type(n) is not int or not 1 <= n <= 1024:
        raise ValueError("Podaj liczbę pełnych pól od 1 do 1024.")
    if layers[0][0].shape[1] != 64 or not 2 <= len(layers[-1][1]) <= 10:
        raise ValueError("Oczekiwano 64 cech i od 2 do 10 klas.")
    classifier = onnx.load_model_from_string(export_classifier(layers)[1])
    nodes = [
        h.make_node("Reshape", ["bytes", "shape"], ["rows"]),
        h.make_node("Cast", ["rows"], ["input"], to=T.FLOAT),
        *classifier.graph.node,
        h.make_node("ArgMax", ["output"], ["ids"], axis=1, keepdims=0),
        h.make_node("Add", ["ids", "zero_ascii"], ["codes"]),
        h.make_node("Cast", ["codes"], ["digits"], to=T.UINT8),
    ]
    graph = h.make_graph(nodes, "AIM Lab fixed fields",
                         [h.make_tensor_value_info("bytes", T.UINT8, [64*n])],
                         [h.make_tensor_value_info("digits", T.UINT8, [n])],
                         initializer=[*classifier.graph.initializer,
                                      h.make_tensor("shape", T.INT64, [2], [n, 64]),
                                      h.make_tensor("zero_ascii", T.INT64, [], [48])])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def bound_runner(raw, n):
    runtime = bench.session(raw)
    x = np.empty(64*n, np.uint8)
    y = np.empty(n, np.uint8)
    io = runtime.io_binding()
    io.bind_cpu_input("bytes", x)
    io.bind_output("digits", "cpu", 0, np.uint8, y.shape, y.ctypes.data)

    def run(data):
        if len(data) != x.size:
            raise ValueError("Niepełna lub za duża partia.")
        x[:] = np.frombuffer(data, np.uint8)
        runtime.run_with_iobinding(io)
        return y.tobytes()

    return run


def numpy_runner(layers, n, columns, folded):
    fn = (bench.folded if folded else bench.separate)(layers, n, columns)
    ascii_codes = np.frombuffer(b"0123456789", np.uint8)

    def run(data):
        rows = np.frombuffer(data, np.uint8).reshape(n, 64)
        # Złożony bias ma własny bufor wejścia float32. Kopia konwertuje typ.
        logits = fn(rows if folded else rows.astype(np.float32))
        return ascii_codes[logits.argmax(axis=1)].tobytes()

    return run


def study(layers, test, n, rounds=9, labels=None):
    if (test.dtype != np.uint8 or test.ndim != 2 or test.shape[1] != 64
            or not len(test) or rounds < 1):
        raise ValueError("Oczekiwano niepustej macierzy uint8[N,64] i dodatniej liczby rund.")
    raw, export_us = bench.timed(specialize, layers, n)
    methods = {}
    stats = {}
    for name, factory, args in [
        ("specialized", bound_runner, (raw, n)),
        ("bias_rows", numpy_runner, (layers, n, False, False)),
        ("bias_cols", numpy_runner, (layers, n, True, False)),
        ("fold_rows", numpy_runner, (layers, n, False, True)),
        ("fold_cols", numpy_runner, (layers, n, True, True)),
    ]:
        methods[name], setup = bench.timed(factory, *args)
        stats[name] = {"setup_us": setup, "median_us": [], "p95_us": []}
    # Powtórzenie kilku pierwszych pól domyka ostatnią partię. Żadne pole nie wypada.
    count = len(test)
    padded = test[np.arange(count + (-count % n)) % count]
    data = [block.tobytes() for block in padded.reshape(-1, n, 64)]
    values = padded.astype(np.float64)
    for w, b in layers[:-1]:
        values = np.maximum(0, values @ w.T + b)
    w, b = layers[-1]
    prediction = (values @ w.T + b).argmax(axis=1)
    correct = int((prediction[:count] == labels).sum()) if labels is not None else None
    expected = (prediction + 48).astype(np.uint8).tobytes()
    for name, run in methods.items():
        if b"".join(run(chunk) for chunk in data) != expected:
            raise ValueError(f"Niezgodne decyzje dla {name}.")

    rng = random.Random(765)
    order = list(methods)
    for _ in range(rounds):
        rng.shuffle(order)
        rng.shuffle(data)
        for name in order:
            run = methods[name]
            for chunk in data[:16]:
                run(chunk)
            times = []
            for chunk in data:
                start = perf_counter_ns()
                run(chunk)
                times.append(perf_counter_ns() - start)
            for key, value in zip(("median_us", "p95_us"), np.percentile(times, [50, 95])):
                stats[name][key].append(round(float(value) / 1000, 4))
    for row in stats.values():
        row["p50"] = statistics.median(row["median_us"])
        row["p95"] = statistics.median(row["p95_us"])
    fastest = min((k for k in stats if k != "specialized"), key=lambda k: stats[k]["p50"])
    ratio = stats[fastest]["p50"] / stats["specialized"]["p50"]
    wins = sum(m < min(row["median_us"][i] for name, row in stats.items() if name != "specialized")
               for i, m in enumerate(stats["specialized"]["median_us"]))
    return raw, dict(n=n, calls_per_round=len(data), export_us=export_us, size=len(raw),
                     correct=correct, wins=wins, rounds=rounds,
                     verified=count, fastest_numpy=fastest, ratio=ratio, stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dist/digits"))
    parser.add_argument("--output", type=Path, default=Path("dist/fixed-fields"))
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    if args.rounds < 3:
        parser.error("Wymagane co najmniej trzy rundy.")
    if args.output.exists():
        parser.error("Podaj nowy katalog docelowy.")
    source = bench.SOURCE.read_text("utf-8")
    layers, compile_us = bench.timed(prepare, source, args.dataset)
    shape = (64, *(len(b) for _, b in layers))
    _, (test, labels), contract = load_datasets(
        args.dataset / "train.csv", shape, args.dataset / "test.csv",
        classes=tuple(map(str, range(10))))
    if (test.shape != (1797, 64) or test.max() > 16 or contract is None
            or contract.features != tuple(f"r{i//8}c{i%8}" for i in range(64))):
        parser.error("Wymagany test UCI z 1797 polami.")
    report = dict(compile_us=compile_us, host=platform.platform(), cpu=platform.processor(),
                  python=platform.python_version(), numpy=np.__version__, ort=ort.__version__,
                  threads=1, shape=shape, batches=[])
    args.output.mkdir(parents=True)
    for n in (1, 4, 16, 64):
        raw, row = study(layers, test.astype(np.uint8), n, args.rounds, labels)
        (args.output/f"fields-{n}.onnx").write_bytes(raw)
        report["batches"].append(row)
        name = row["fastest_numpy"]
        print(n, "p50 [us]", "ONNX", row["stats"]["specialized"]["p50"],
              name, row["stats"][name]["p50"], flush=True)
    (args.output/"report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
