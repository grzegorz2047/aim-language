"""Porównaj całe programy AIM, łącznie z opakowaniem partii i wynikiem bajtowym."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
import onnxruntime as ort

from aim_lang.core.compiler import compile_source
from examples.lab2.bench import folded
from aim_lang.frames.program import FrameProgram, ort_session
from aim_lang.core.models import export_classifier
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.profiling import peak_bytes
from aim_lang.core.runtime import read_layers

EX = ROOT / "examples"
WIDTH = {"press": 2, "signal": 1, "digits": 64}


def inputs(case, size, seed):
    if case not in WIDTH or not 1 <= size <= 1024:
        raise ValueError("Wybierz znane zadanie i 1…1024 rekordów.")
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 17 if case == "digits" else 256,
                     size=(size, WIDTH[case]), dtype=np.uint8)
    if case == "press":
        x[:, 1] %= 16
    return x.tobytes()


def layers_of(tensors):
    prefix = "model.0."
    return read_layers({k[len(prefix):]: v for k, v in tensors.items()
                        if k.startswith(prefix + "layers.")})


def sequential(case):
    if case == "press":
        path = EX / "lab/press.aim"
        code, directory = path.read_text("utf8"), path.parent
    elif case == "signal":
        directory = EX / "adaptive"
        code = (directory / "calibrate.aim").read_text("utf8").split("let value")[0]
        code = code.replace("adaptive model", "model") + 'for b in input { print sensor(b) print "\\n" }'
    else:
        # Ten sam wyeksportowany klasyfikator, także bez kopii danych treningowych.
        model = onnx.load(EX / "lab2/fields.batch4.onnx")
        layers = read_layers({v.name: onnx.numpy_helper.to_array(v)
                              for v in model.graph.initializer})
        body = (EX / "lab2/fields.aim").read_text("utf8").split("let pixels:", 1)[1]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "digit.safetensors").write_bytes(export_classifier(layers)[0])
            return compile_source('model digit from "digit.safetensors"\nlet pixels:' + body,
                                  base_dir=tmp, layout="sparse", optimize=True)
    return compile_source(code, base_dir=directory, layout="sparse", optimize=True)


def python_runner(case, layers, size):
    if case == "digits":
        run = folded(layers, size, True)
        ascii_digits = np.frombuffer(b"0123456789", np.uint8)

        def predict(data):
            x = np.frombuffer(data, np.uint8).reshape(size, 64)
            return ascii_digits[run(x).argmax(axis=1)].tobytes()
        return predict
    if case == "press":
        from examples.roadmap.frames import make_table
        table = np.frombuffer(make_table(), np.uint8).reshape(65536, 2)
        dtype = "<u2"
    else:
        features = np.arange(256, dtype=np.float32)[:, None]
        w, bias = layers[0]
        table = np.full((256, 2), 10, np.uint8)
        table[:, 0] = 48 + (features @ w.T + bias).argmax(axis=1)
        dtype = np.uint8
    if size == 1:
        lookup = tuple(row.tobytes() for row in table)
        if case == "press":
            return lambda data: lookup[data[0] + 256*data[1]]
        return lambda data: lookup[data[0]]
    return lambda data: table[np.frombuffer(data, dtype)].tobytes()


def old_runner(raw):
    session = ort_session(raw)

    def run(data):
        result, *status = session.run(None, {"input": np.frombuffer(data, np.uint8)})
        if status and status[0].item():
            raise ValueError(f"Błąd ścieżki sekwencyjnej {status[0].item()}.")
        return result.tobytes()
    return run


def rows_runner(program):
    def run(data):
        x = np.frombuffer(data, np.uint8).reshape(-1, program.width)
        output, length, status = program.run(x)
        if np.any(status):
            raise ValueError("Błąd w partii.")
        if np.all(length == output.shape[1]):
            return output.tobytes()
        return output[np.arange(output.shape[1]) < length[:, None]].tobytes()
    return run


def timed(fn, *args):
    start = perf_counter_ns()
    result = fn(*args)
    return result, (perf_counter_ns() - start) / 1000


def measure(fn, samples, expected):
    times = []
    for data, truth in zip(samples, expected, strict=True):
        result, us = timed(fn, data)
        if result != truth:
            raise ValueError("Różne bajty wyniku, przerwano pomiar.")
        times.append(us)
    return {"p50_us": float(np.median(times)), "p95_us": float(np.percentile(times, 95)),
            "times_us": times}


def compare(case, sizes, repeats, target, series=1):
    if not 1 <= repeats <= 1000 or not 1 <= series <= 100:
        raise ValueError("Dozwolone 1…1000 powtórzeń i 1…100 serii.")
    baseline, compile_us = timed(sequential, case)
    layers = layers_of(baseline)
    old, export_us = timed(export_onnx, baseline)
    old_run, load_us = timed(old_runner, old)
    methods = {}
    report = dict(case=case, series=series, repeats=repeats, setup={
        "sequential": dict(compile_us=compile_us, export_us=export_us,
                           load_us=load_us, size=len(old))}, rows=[])
    if target in ("sequential", "both"):
        methods["sequential"] = old_run
    if target in ("frames", "both"):
        from aim_lang.frames.compiler import compile_frames
        src = EX / "frames" / (case + ".aim")
        (safe, graph), build_us = timed(compile_frames, src.read_text("utf8"), src.parent)
        report["setup"]["frames_compile_us"] = build_us
        for key, raw, ext in (("onnx", graph, ".onnx"), ("numpy", safe, ".safetensors")):
            program, load = timed(FrameProgram, raw, ext)
            methods[key] = rows_runner(program)
            report["setup"][key] = dict(load_us=load, size=len(raw))
    for size in sizes:
        if not 1 <= size <= 1024:
            raise ValueError("Rozmiar partii poza 1…1024.")
        fast, elapsed = timed(python_runner, case, layers, size)
        methods["python"] = fast
        # Ten sam krótki prefiks rozgrzewa sesje niezależnie od wielkości partii.
        for key, run in methods.items():
            run(inputs(case, size if key == "python" else 1, 0))
        for index in range(series):
            samples = [inputs(case, size, 42+i+index*repeats) for i in range(repeats)]
            expected = [fast(data) for data in samples]
            item = dict(batch=size, series=index, python_setup_us=elapsed,
                        inputs=hashlib.sha256(b"".join(samples)).hexdigest(),
                        outputs=hashlib.sha256(b"".join(expected)).hexdigest(), results={})
            for name in sorted(methods, reverse=bool(index % 2)):
                stat = measure(methods[name], samples, expected)
                stat["rows_per_second"] = round(size * 1e6 / stat["p50_us"], 1)
                item["results"][name] = stat
            report["rows"].append(item)
            print(case, size, index, {k: round(v["p50_us"], 2) for k, v in item["results"].items()},
                  file=sys.stderr, flush=True)
    report["process_peak_bytes"] = peak_bytes()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("sequential", "frames", "both"), default="both")
    parser.add_argument("--case", choices=tuple(WIDTH), nargs="+", default=list(WIDTH))
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--series", type=int, default=1)
    args = parser.parse_args()
    result = {"python": platform.python_version(), "numpy": np.__version__, "ort": ort.__version__,
              "cpu": platform.processor(), "system": platform.platform(), "threads": 1,
              "tasks": [compare(case, args.sizes, args.repeat, args.target, args.series)
                        for case in args.case]}
    print(json.dumps(result, indent=2))
