"""Jednowątkowy pomiar czytnika pól. Uruchom jako osobny proces."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter_ns

if __name__ == "__main__":
    # Ustaw przed załadowaniem NumPy i ONNX Runtime. Nie zmieniaj procesu testów.
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
import onnxruntime as ort

from aim_lang.core.compiler import Program, compile_program
from aim_lang.core.models import export_classifier
from aim_lang.core.optimizer import optimize
from aim_lang.core.sparse import output_pair
from aim_lang.core.training import load_datasets


SOURCE = Path(__file__).with_name("fields.aim")
BATCHES = (1, 2, 4, 16, 64, 1797)


def adapt(raw, n):
    """Prototyp dla własnego eksportu Gemm/Relu. W AIM 3.0 N jest równe 1."""
    if n == 1:
        return raw
    model = onnx.load_model_from_string(raw)
    for port in (model.graph.input[0], model.graph.output[0]):
        port.type.tensor_type.shape.dim[0].dim_value = n
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def session(raw):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])


def engine(raw, n):
    """Związane bufory pozostają żywe. Mierzona jest również kopia do wejścia."""
    runtime = session(adapt(raw, n))
    x = np.empty((n, 64), np.float32)
    y = np.empty((n, 10), np.float32)
    binding = runtime.io_binding()
    binding.bind_cpu_input("input", x)
    binding.bind_output("output", "cpu", 0, np.float32, y.shape, y.ctypes.data)

    def evaluate(fields):
        x[:] = fields
        runtime.run_with_iobinding(binding)
        return y

    return evaluate


def separate(layers, n, columns):
    """Osobny bias, prealokacja oraz przylegające macierze w obu układach."""
    ops = []
    for weight, bias in layers:
        y = np.empty((len(bias), n) if columns else (n, len(bias)), np.float32)
        w = weight if columns else np.ascontiguousarray(weight.T)
        ops.append((w, bias[:, None] if columns else bias, y))
    zero = np.float32(0)
    last = len(ops) - 1
    result = y.T if columns else y

    def evaluate(fields, dot=np.dot, relu=np.maximum):
        x = fields.T if columns else fields
        for i, (w, bias, out) in enumerate(ops):
            if columns:
                dot(w, x, out=out)
            else:
                dot(x, w, out=out)
            out += bias
            if i != last:
                relu(out, zero, out=out)
            x = out
        return result

    return evaluate


def folded(layers, n, columns):
    """Dodatkowa współrzędna równa 1 włącza bias do pojedynczego np.dot."""
    x = np.ones((65, n) if columns else (n, 65), np.float32)
    target = x[:-1] if columns else x[:, :-1]
    ops = []
    for weight, bias in layers:
        w = np.column_stack((weight, bias))
        if columns:
            y = np.ones((len(bias) + 1, n), np.float32)
            # Ostatnia jedynka jest poza zapisywanym obszarem, także w wektorze.
            if n == 1:
                ops.append((w, x[:, 0], y[:-1, 0]))
            else:
                ops.append((w, x, y[:-1]))
        else:
            y = np.empty((n, len(bias) + 1), np.float32)
            # Zachowaj C-contiguous dla out=, wyliczając też stałą współrzędną.
            matrix = np.zeros((w.shape[1], w.shape[0] + 1), np.float32)
            matrix[:, :-1] = w.T
            matrix[-1, -1] = 1
            ops.append((x, matrix, y))
        x = y
    result = y[:-1].T if columns else y[:, :-1]
    body, last = ops[:-1], ops[-1]
    zero = np.float32(0)

    def evaluate(fields, dot=np.dot, relu=np.maximum):
        target[:] = fields.T if columns else fields
        for a, b, out in body:
            dot(a, b, out=out)
            relu(out, zero, out=out)
        a, b, out = last
        dot(a, b, out=out)
        return result

    return evaluate


def timed(fn, *args, **kwargs):
    start = perf_counter_ns()
    result = fn(*args, **kwargs)
    return result, (perf_counter_ns() - start) / 1000


def score(fn, jobs, labels, reference):
    # Bufory są współdzielone między wywołaniami, stąd kopiowanie w teście.
    values = np.concatenate([fn(job).copy() for job in jobs])[:len(labels)]
    if not np.isfinite(values).all():
        raise ValueError("Wynik nieliczbowy lub nieskończony.")
    ids = values.argmax(axis=1)
    return dict(correct=int((ids == labels).sum()),
                disagreements=int((ids != reference.argmax(axis=1)).sum()),
                max_abs=float(np.abs(values - reference).max()))


ASCII = np.frombuffer(b"0123456789", np.uint8)


def read_bytes(run, fields):
    """Pełna porcja 64-bajtowych pól, po jednej cyfrze ASCII na pole."""
    x = np.frombuffer(fields, np.uint8).reshape(-1, 64).astype(np.float32)
    return ASCII[run(x).argmax(axis=1)].tobytes()


def measure(layers, raw, x, labels, reference, n, repeats, byte_mode=False):
    factories = {
        "onnx": (engine, raw, n),
        "bias_rows": (separate, layers, n, False),
        "bias_cols": (separate, layers, n, True),
        "fold_rows": (folded, layers, n, False),
        "fold_cols": (folded, layers, n, True),
    }
    methods, report = {}, {}
    batches = list(np.pad(x, ((0, -len(x) % n), (0, 0))).reshape(-1, n, 64))
    for name, (fn, *args) in factories.items():
        methods[name], setup = timed(fn, *args)
        report[name] = dict(prepare_us=setup, rounds_us=[],
                            **score(methods[name], batches, labels, reference))
    # Pomiar obejmuje tylko pełne partie. Weryfikacja obejmuje też końcówkę.
    jobs = batches[:len(x) // n]

    if byte_mode:
        jobs = [job.astype(np.uint8).tobytes() for job in jobs]
        expected = ASCII[reference.argmax(axis=1)[:len(jobs) * n]].tobytes()
        for name, run in methods.items():
            output = b"".join(read_bytes(run, job) for job in jobs)
            if output != expected:
                raise RuntimeError(f"Błędne odwzorowanie ASCII lub różne decyzje dla {name}.")

        def sweep(run):
            for batch in jobs:
                read_bytes(run, batch)
    else:
        def sweep(run):
            for batch in jobs:
                run(batch).argmax(axis=1)

    order = list(methods)
    rng = random.Random(42)
    for _ in range(repeats):
        rng.shuffle(order)
        for name in order:
            _, elapsed = timed(sweep, methods[name])
            report[name]["rounds_us"].append(round(elapsed / len(jobs), 4))
    for stats in report.values():
        stats["median_us"] = statistics.median(stats["rounds_us"])
    best = min(list(factories)[1:], key=lambda k: report[k]["median_us"])
    baseline, candidate = report[best], report["onnx"]
    return dict(batch=n, calls=len(jobs), methods=report, best_numpy=best,
                ratio=baseline["median_us"] / candidate["median_us"],
                wins=sum(a < b for a, b in zip(candidate["rounds_us"], baseline["rounds_us"])))


def full_program(raw, x, labels, expected):
    runtime, setup = timed(session, raw)
    observed = []

    def read(data):
        output, status = runtime.run(["output", "status"], {"input": data})
        if status.item() != 0:
            raise RuntimeError(f"Błąd AIM {status.item()}")
        return output.tobytes().decode("ascii")

    read(x[:4].flatten())
    for i in range(0, 12, 4):
        values = x[i:i+4].flatten()
        digits, elapsed = timed(read, values)
        if digits != "".join(map(str, expected[i:i+4])):
            raise RuntimeError("Pełny program AIM nie zgadza się z klasyfikatorem.")
        observed.append(dict(digits=digits, truth="".join(map(str, labels[i:i+4])), us=elapsed))
    return dict(size=len(raw), prepare_us=setup, rounds=observed)


def benchmark(dataset, repeats, output):
    program = Program(SOURCE.read_text("utf-8"), dataset)
    sizes = program.sizes["digit"]
    (train_x, train_y), (test, labels), contract = load_datasets(
        dataset / "train.csv", sizes, dataset / "test.csv", classes=tuple(map(str, range(10))))
    if (len(train_y), len(labels)) != (3823, 1797) or max(test.max(), train_x.max()) > 16:
        raise ValueError("Oczekiwano oryginalnego podziału danych UCI i wartości 0…16.")
    if contract.features != tuple(f"r{i//8}c{i%8}" for i in range(64)):
        raise ValueError("Nieprawidłowa kolejność kolumn.")
    weights, compile_us = timed(compile_program, program, layout="sparse")
    model = program.trained["digit"]
    (safe, raw), export_us = timed(export_classifier, model.layers, model.contract)
    (_, full), build_us = timed(lambda: output_pair(optimize(weights), "sparse"))
    (output / "fields.digit.onnx").write_bytes(raw)
    (output / "fields.digit.safetensors").write_bytes(safe)
    (output / "fields.opt.onnx").write_bytes(full)
    (output / "fields.batch4.onnx").write_bytes(adapt(raw, 4))

    x = test.astype(np.float32)
    values = x.astype(np.float64)
    for weight, bias in model.layers[:-1]:
        values = np.maximum(values @ weight.T + bias, 0)
    weight, bias = model.layers[-1]
    reference = values @ weight.T + bias
    print(f"Trening {model.correct}/{model.rows}, test {sum(reference.argmax(1) == labels)}/{len(labels)}")
    rows = []
    for n, byte_mode in [(n, False) for n in BATCHES] + [(4, True)]:
        row = measure(model.layers, raw, x, labels, reference, n, repeats, byte_mode)
        row["byte_mode"] = byte_mode
        stats, name = row["methods"], row["best_numpy"]
        delta = stats[name]["median_us"] - stats["onnx"]["median_us"]
        if delta > 0:
            cost = stats["onnx"]["prepare_us"] + export_us - stats[name]["prepare_us"]
            row["break_even_batches"] = math.ceil(max(0, cost) / delta)
        rows.append(row)
        print(f"N={n:4} {'ASCII' if byte_mode else 'cechy'} ONNX {stats['onnx']['median_us']:.2f} µs, NumPy {name} "
              f"{stats[name]['median_us']:.2f} µs, iloraz {row['ratio']:.2f}, "
              f"wygrane {row['wins']}/{repeats}, różnice decyzji "
              f"{max(s['disagreements'] for s in stats.values())}", flush=True)

    full_stats = full_program(full, test, labels, reference.argmax(1))
    print("Pełny program", full_stats)
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    host = dict(cpu=platform.processor(), os=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, onnx=onnx.__version__, ort=ort.__version__,
                blas=blas.get("name"), blas_version=blas.get("version"), threads=1)
    report = dict(host=host, sizes=sizes, train_correct=model.correct, train_count=model.rows,
                  test_count=len(labels), compile_us=compile_us, export_us=export_us,
                  full_build_us=build_us, classifier_bytes=len(raw), full=full_stats, batches=rows)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dist/digits"))
    parser.add_argument("--output", type=Path, default=Path("dist/lab2"))
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("Wykonaj co najmniej trzy rundy.")
    try:
        args.output.mkdir(parents=True)
        benchmark(args.dataset, args.repeats, args.output)
    except FileExistsError:
        parser.error("Wskaż nowy katalog --output.")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
