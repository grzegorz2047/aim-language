"""Definicje trzech przypadków bazowych AIM 3.0: drukarnia, sygnał i cyfry."""

from __future__ import annotations

from bisect import bisect_left
import csv
from dataclasses import dataclass
from pathlib import Path
import random
import shutil
from struct import iter_unpack
import tempfile
from time import perf_counter_ns
from typing import Any, Callable

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import load as load_safetensors

from aim_lang.core.compiler import Program, compile_program, compile_source
from examples.lab import planner
from aim_lang.core.models import export_classifier, load_classifier
from aim_lang.core.optimizer import optimize as optimize_weights
from aim_lang.core.profiling import describe as describe_program
from aim_lang.core.runtime import infer
from aim_lang.core.sparse import compress, output_pair, save_program
from aim_lang.core.training import load_datasets
from aim_lang.core.tuning import tune as tune_model


ROOT = Path(__file__).resolve().parents[2]
PRESS_DIR = ROOT / "examples" / "lab"
TUNING_DIR = ROOT / "examples" / "tuning"
DIGITS_DIR = ROOT / "examples" / "digits"
DEFAULT_UCI_DIR = ROOT / "dist" / "digits"

DIGIT_HEADER = tuple(f"r{r}c{c}" for r in range(8) for c in range(8)) + ("label",)
ASCII_DIGITS = np.frombuffer(b"0123456789", np.uint8)
DIGIT_LINES = tuple(f"{i}\n".encode("ascii") for i in range(10))


def timed_ms(fn: Callable[[], Any]) -> tuple[Any, float]:
    """Zmierz czas wywołania funkcji w milisekundach."""
    start = perf_counter_ns()
    result = fn()
    return result, round((perf_counter_ns() - start) / 1e6, 4)


def ort_session(raw: bytes) -> ort.InferenceSession:
    """Utwórz jednowątkową sesję ONNX Runtime na CPU."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])


def adapt_classifier_onnx(raw: bytes, batch: int) -> bytes:
    """Ustaw stały rozmiar partii w grafie klasyfikatora ONNX."""
    if batch == 1:
        return raw
    model = onnx.load_model_from_string(raw)
    for port in (model.graph.input[0], model.graph.output[0]):
        port.type.tensor_type.shape.dim[0].dim_value = batch
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def float64_logits(layers: tuple, x: np.ndarray) -> np.ndarray:
    """Niezależne odniesienie arytmetyczne sieci w precyzji float64."""
    values = np.asarray(x, dtype=np.float64)
    for weight, bias in layers[:-1]:
        values = np.maximum(
            0.0,
            values @ weight.astype(np.float64).T + bias.astype(np.float64),
        )
    weight, bias = layers[-1]
    return values @ weight.astype(np.float64).T + bias.astype(np.float64)


def float64_softmax(logits: np.ndarray) -> np.ndarray:
    """Stabilny numerycznie softmax w float64 wzdłuż ostatniej osi."""
    values = np.asarray(logits, dtype=np.float64)
    centered = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(centered)
    return exp / exp.sum(axis=-1, keepdims=True)


def min_logit_margin(logits: np.ndarray) -> float:
    """Najmniejsza różnica między dwoma największymi logitami w próbce."""
    sorted_vals = np.sort(np.asarray(logits, dtype=np.float64), axis=1)
    if sorted_vals.shape[0] == 0:
        return 0.0
    return float((sorted_vals[:, -1] - sorted_vals[:, -2]).min())


def make_classifier_onnx_engine(raw: bytes, batch: int) -> Callable[[np.ndarray], np.ndarray]:
    """Sesja ORT z powiązanymi buforami float32[batch, F] -> float32[batch, C]."""
    adapted = adapt_classifier_onnx(raw, batch)
    model = onnx.load_model_from_string(adapted)
    features = model.graph.input[0].type.tensor_type.shape.dim[1].dim_value
    classes = model.graph.output[0].type.tensor_type.shape.dim[1].dim_value
    runtime = ort_session(adapted)
    x = np.empty((batch, features), np.float32)
    y = np.empty((batch, classes), np.float32)
    binding = runtime.io_binding()
    binding.bind_cpu_input("input", x)
    binding.bind_output("output", "cpu", 0, np.float32, y.shape, y.ctypes.data)

    def evaluate(fields: np.ndarray) -> np.ndarray:
        x[:] = fields
        runtime.run_with_iobinding(binding)
        return y

    return evaluate


def make_classifier_separate(
    layers: tuple,
    batch: int,
    columns: bool,
) -> Callable[[np.ndarray], np.ndarray]:
    """NumPy z osobnym dodawaniem biasu i prealokowanymi buforami."""
    ops = []
    for weight, bias in layers:
        y = np.empty((len(bias), batch) if columns else (batch, len(bias)), np.float32)
        w = np.ascontiguousarray(weight if columns else weight.T)
        ops.append((w, bias[:, None] if columns else bias, y))
    zero = np.float32(0)
    last = len(ops) - 1
    result = y.T if columns else y

    def evaluate(fields: np.ndarray, dot=np.dot, relu=np.maximum) -> np.ndarray:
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


def make_classifier_folded(
    layers: tuple,
    batch: int,
    columns: bool,
) -> Callable[[np.ndarray], np.ndarray]:
    """NumPy z biasem włączonym do jednego mnożenia przez dodatkową jedynkę."""
    features = layers[0][0].shape[1]
    x = np.ones((features + 1, batch) if columns else (batch, features + 1), np.float32)
    target = x[:-1] if columns else x[:, :-1]
    ops = []
    for weight, bias in layers:
        w = np.column_stack((weight, bias))
        if columns:
            y = np.ones((len(bias) + 1, batch), np.float32)
            if batch == 1:
                ops.append((w, x[:, 0], y[:-1, 0]))
            else:
                ops.append((w, x, y[:-1]))
        else:
            y = np.empty((batch, len(bias) + 1), np.float32)
            matrix = np.zeros((w.shape[1], w.shape[0] + 1), np.float32)
            matrix[:, :-1] = w.T
            matrix[-1, -1] = 1.0
            ops.append((x, matrix, y))
        x = y
    result = y[:-1].T if columns else y[:, :-1]
    body, last = ops[:-1], ops[-1]
    zero = np.float32(0)

    def evaluate(fields: np.ndarray, dot=np.dot, relu=np.maximum) -> np.ndarray:
        target[:] = fields.T if columns else fields
        for a, b, out in body:
            dot(a, b, out=out)
            relu(out, zero, out=out)
        a, b, out = last
        dot(a, b, out=out)
        return result

    return evaluate


def make_classifier_methods(
    layers: tuple,
    raw_onnx: bytes,
    batch: int,
    *,
    extra_table_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    extra_table_name: str = "classifier_numpy_table",
) -> tuple[dict[str, Callable[[np.ndarray], np.ndarray]], dict[str, Callable[[np.ndarray], np.ndarray]], dict[str, float]]:
    """Zbuduj metody samego klasyfikatora dla zadanego rozmiaru partii B."""
    factories: list[tuple[str, Callable[[], Callable[[np.ndarray], np.ndarray]]]] = [
        ("classifier_onnx", lambda: make_classifier_onnx_engine(raw_onnx, batch)),
        ("classifier_numpy_bias_rows", lambda: make_classifier_separate(layers, batch, False)),
        ("classifier_numpy_bias_cols", lambda: make_classifier_separate(layers, batch, True)),
        ("classifier_numpy_fold_rows", lambda: make_classifier_folded(layers, batch, False)),
        ("classifier_numpy_fold_cols", lambda: make_classifier_folded(layers, batch, True)),
    ]
    logit_methods: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    class_methods: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    prepare_ms: dict[str, float] = {}
    for name, factory in factories:
        engine, ms = timed_ms(factory)
        logit_methods[name] = engine
        class_methods[name] = lambda arr, run=engine: run(arr).argmax(axis=1)
        prepare_ms[name] = ms
    if extra_table_fn is not None:
        class_methods[extra_table_name] = extra_table_fn
        prepare_ms[extra_table_name] = 0.0
    return logit_methods, class_methods, prepare_ms


def make_onnx_program_runner(session: ort.InferenceSession) -> Callable[[bytes], bytes]:
    """Uruchom pełny program AIM 3.0 w ONNX Runtime i zweryfikuj kod statusu."""
    def run(data: bytes) -> bytes:
        output, *status = session.run(None, {"input": np.frombuffer(data, np.uint8)})
        if status and int(status[0].item()) != 0:
            raise RuntimeError(f"Błąd wykonania AIM ONNX, status={int(status[0].item())}.")
        return output.tobytes()

    return run


@dataclass
class Aim3Bundle:
    safe_bytes: bytes
    onnx_bytes: bytes
    safe_run: Callable[[bytes], bytes]
    onnx_run: Callable[[bytes], bytes]
    program_info: dict[str, Any]
    timings_ms: dict[str, float]
    sizes_bytes: dict[str, int]


def build_aim3_bundle(weights: dict[str, np.ndarray]) -> Aim3Bundle:
    """Wyeksportuj i wczytaj oba formaty AIM 3.0, mierząc czasy przygotowania."""
    from aim_lang.core.onnx_export import export_onnx

    compressed = compress(weights)
    safe_bytes, safe_export_ms = timed_ms(lambda: save_program(compressed))
    onnx_bytes, onnx_export_ms = timed_ms(lambda: export_onnx(compressed, stream=False))
    safe_loaded, safe_load_ms = timed_ms(lambda: load_safetensors(safe_bytes))
    onnx_session, onnx_load_ms = timed_ms(lambda: ort_session(onnx_bytes))
    info = describe_program(compressed, len(safe_bytes))
    info.pop("file_bytes", None)
    return Aim3Bundle(
        safe_bytes=safe_bytes,
        onnx_bytes=onnx_bytes,
        safe_run=lambda data: infer(safe_loaded, data),
        onnx_run=make_onnx_program_runner(onnx_session),
        program_info=info,
        timings_ms={
            "export_program_safetensors": safe_export_ms,
            "export_program_onnx": onnx_export_ms,
            "load_program_safetensors": safe_load_ms,
            "load_program_onnx": onnx_load_ms,
        },
        sizes_bytes={
            "program_safetensors": len(safe_bytes),
            "program_onnx": len(onnx_bytes),
        },
    )


def make_mlp_eval_bytes(layers: tuple) -> Callable[[np.ndarray], np.ndarray]:
    """Prosta wektorowa ewaluacja MLP float32 na macierzy [N, F]."""
    pairs = [(np.ascontiguousarray(w.T, dtype=np.float32),
              np.ascontiguousarray(b, dtype=np.float32)) for w, b in layers]

    def evaluate(x: np.ndarray) -> np.ndarray:
        values = x
        for w_t, bias in pairs[:-1]:
            values = np.maximum(0.0, values @ w_t + bias)
        w_t, bias = pairs[-1]
        return values @ w_t + bias

    return evaluate


@dataclass
class PreparedCase:
    name: str
    frame_bytes: int
    description: str
    lookup_table_feasible: bool
    lookup_table_note: str
    dataset_info: dict[str, Any]
    layers: tuple
    classifier_safe_bytes: bytes
    classifier_onnx_bytes: bytes
    aim3: Aim3Bundle
    setup_ms: dict[str, float]
    sizes_bytes: dict[str, int]
    program_methods: dict[str, Callable[[bytes], bytes]]
    program_reference: Callable[[bytes], bytes]
    classifier_table_factory: Callable[[], Callable[[np.ndarray], np.ndarray]] | None
    classifier_table_name: str
    classifier_table_setup_ms: float
    correctness: dict[str, Any]
    make_program_payloads: Callable[[int, int, int], list[bytes]]
    make_classifier_payloads: Callable[[int, int, int], list[np.ndarray]]


# ---------------------------------------------------------------------------
# Przypadek 1: Drukarnia (press.aim, ramka 2 B)
# ---------------------------------------------------------------------------

def make_press_table(limits: list[list[int]]) -> bytes:
    """Tablica wszystkich 65 536 dwubajtowych odpowiedzi (indeks j + 256*r)."""
    table = bytearray(b"?\n" * 65536)
    for risk, row in enumerate(limits):
        begin = 512 * risk
        table[begin] = ord("-")
        for jobs in range(1, 256):
            table[begin + 2 * jobs] = 48 + planner.lookup([row], jobs, 0)
    return bytes(table)


def _press_lookup_python(table: bytes, data: bytes) -> bytes:
    size = len(data)
    if size == 2:
        pos = 2 * (data[0] + 256 * data[1])
        return table[pos:pos + 2]
    full_len = size - (size & 1)
    body = b"".join(table[2 * i:2 * i + 2] for i, in iter_unpack("<H", data[:full_len]))
    return body + (b"!\n" if size & 1 else b"")


def _press_lookup_numpy(view: np.ndarray, data: bytes) -> bytes:
    size = len(data)
    if size == 0:
        return b""
    full_len = size - (size & 1)
    body = view[np.frombuffer(data, dtype="<u2", count=full_len // 2)].tobytes()
    return body + (b"!\n" if size & 1 else b"")


def _press_lookup_limits(limits: list[list[int]], data: bytes) -> bytes:
    size = len(data)
    out = bytearray(size + (size & 1))
    full_len = size - (size & 1)
    for pos in range(0, full_len, 2):
        jobs = data[pos]
        risk = data[pos + 1]
        if risk > 15:
            out[pos] = 63  # '?'
        elif jobs == 0:
            out[pos] = 45  # '-'
        else:
            idx = bisect_left(limits[risk], jobs)
            out[pos] = 48 + (idx + 1 if idx < 4 else 0)
        out[pos + 1] = 10
    if size & 1:
        out[-2] = 33  # '!'
        out[-1] = 10
    return bytes(out)


def _press_numpy_mlp(mlp: Callable[[np.ndarray], np.ndarray], data: bytes) -> bytes:
    size = len(data)
    if size == 0:
        return b""
    n_full = size // 2
    out = np.empty((n_full, 2), dtype=np.uint8)
    out[:, 1] = 10
    if n_full:
        pairs = np.frombuffer(data, dtype=np.uint8, count=n_full * 2).reshape(n_full, 2)
        invalid = pairs[:, 1] > 15
        empty = (~invalid) & (pairs[:, 0] == 0)
        out[invalid, 0] = 63  # '?'
        out[empty, 0] = 45    # '-'
        active = np.flatnonzero(~(invalid | empty))
        if active.size:
            logits = mlp(pairs[active].astype(np.float32))
            out[active, 0] = logits.argmax(axis=1).astype(np.uint8) + 48
    result = out.tobytes()
    return result + (b"!\n" if size & 1 else b"")


def verify_classifier_parity(
    layers: tuple,
    raw_onnx: bytes,
    x: np.ndarray,
    *,
    labels: np.ndarray | None = None,
    confidence_threshold: int | None = None,
) -> dict[str, Any]:
    """Porównaj klasyfikator ONNX i 4 warianty NumPy z odniesieniem float64."""
    ref_logits = float64_logits(layers, x)
    ref_ids = ref_logits.argmax(axis=1)
    n = len(x)
    logit_methods, _, _ = make_classifier_methods(layers, raw_onnx, n)
    x_f32 = np.asarray(x, dtype=np.float32)
    per_method: dict[str, Any] = {}
    for name, fn in logit_methods.items():
        actual = fn(x_f32).copy()
        if not np.isfinite(actual).all():
            raise ValueError(f"Wynik nieliczbowy lub nieskończony w {name}.")
        ids = actual.argmax(axis=1)
        disagreements = int((ids != ref_ids).sum())
        max_abs = float(np.abs(actual - ref_logits).max())
        if disagreements:
            raise ValueError(f"Rozbieżność decyzji klasyfikatora w {name}: {disagreements}/{n}.")
        per_method[name] = {"disagreements": disagreements, "max_abs_logit_diff": round(max_abs, 9)}

    report: dict[str, Any] = {
        "samples": n,
        "min_logit_margin": round(min_logit_margin(ref_logits), 6),
        "methods": per_method,
    }
    if labels is not None:
        report["correct"] = int((ref_ids == labels).sum())
        report["accuracy"] = round(report["correct"] / n, 6)
    if confidence_threshold is not None:
        probs = float64_softmax(ref_logits)
        scores = np.floor(probs.max(axis=1) * 100.0 + 0.5).astype(np.int64)
        accepted = scores >= confidence_threshold
        near = (scores >= confidence_threshold - 2) & (scores <= confidence_threshold + 2)
        near_disagreements = 0
        for name, fn in logit_methods.items():
            if np.any(near):
                p_m = float64_softmax(fn(x_f32))
                s_m = np.floor(p_m.max(axis=1) * 100.0 + 0.5).astype(np.int64)
                near_disagreements += int(((s_m[near] >= confidence_threshold) != accepted[near]).sum())
        if near_disagreements:
            raise ValueError(f"Rozbieżność progu {confidence_threshold}% w pobliżu granicy: {near_disagreements}.")
        report["confidence_threshold"] = confidence_threshold
        report["accepted_count"] = int(accepted.sum())
        report["rejected_count"] = int((~accepted).sum())
        if labels is not None:
            report["accepted_correct"] = int((ref_ids[accepted] == labels[accepted]).sum())
        report["near_threshold_count"] = int(near.sum())
        report["near_threshold_disagreements"] = near_disagreements
    return report


def prepare_press(quick: bool = False) -> PreparedCase:
    """Przygotuj przypadek drukarni (press.aim) oraz pełną weryfikację poprawności."""
    del quick
    source = (PRESS_DIR / "press.aim").read_text(encoding="utf-8")
    layers, contract = load_classifier(PRESS_DIR / "capacity.safetensors")
    (clf_safe, clf_onnx), clf_export_ms = timed_ms(lambda: export_classifier(layers, contract))

    weights, compile_ms = timed_ms(
        lambda: compile_source(source, base_dir=PRESS_DIR, optimize=True, layout="sparse")
    )
    bundle = build_aim3_bundle(weights)

    tails, tails_ms = timed_ms(planner.tails)
    limits, limits_ms = timed_ms(lambda: planner.frontiers(tails))
    table_bytes, table_ms = timed_ms(lambda: make_press_table(limits))
    table_view = np.frombuffer(table_bytes, dtype=np.uint8).reshape(65536, 2)
    cls_table = np.zeros((16, 256), dtype=np.int64)
    for r, row in enumerate(limits):
        for q in range(1, 256):
            idx = bisect_left(row, q)
            cls_table[r, q] = idx + 1 if idx < 4 else 0

    # Niezależna weryfikacja 64 punktów granicznych (limit i limit+1) przez solve_with_dist.
    boundary_checked = 0
    for risk, row in enumerate(limits):
        dist = planner.active_slots(risk)
        for m, limit in enumerate(row, start=1):
            for jobs in (limit, min(255, limit + 1)):
                if jobs == 0:
                    continue
                expected_m = planner.solve_with_dist(jobs, dist, tails)
                actual_m = planner.lookup(limits, jobs, risk)
                if actual_m != expected_m:
                    raise ValueError(
                        f"Rozbieżność progów drukarni dla (q={jobs}, r={risk}): "
                        f"lookup={actual_m}, exact={expected_m}."
                    )
                boundary_checked += 1

    mlp_eval = make_mlp_eval_bytes(layers)
    ref_fn = lambda data: _press_lookup_python(table_bytes, data)
    program_methods: dict[str, Callable[[bytes], bytes]] = {
        "aim3_onnx": bundle.onnx_run,
        "aim3_safetensors": bundle.safe_run,
        "python_table": ref_fn,
        "numpy_table": lambda data: _press_lookup_numpy(table_view, data),
        "python_limits": lambda data: _press_lookup_limits(limits, data),
        "numpy_mlp_program": lambda data: _press_numpy_mlp(mlp_eval, data),
    }

    # Pełna domena 65 536 par dla metod tablicowych, limitowych i MLP.
    domain = np.arange(65536, dtype="<u2").tobytes()
    domain_expected = ref_fn(domain)
    for name in ("numpy_table", "python_limits", "numpy_mlp_program"):
        if program_methods[name](domain) != domain_expected:
            raise ValueError(f"Niezgodność pełnej domeny 65 536 par dla {name}.")

    # Sonda brzegowa (włącznie z odwróconą kolejnością, duplikatami, b"" i urwaną parą) dla AIM 3.0.
    probe = bytes([0, 0, 0, 15, 0, 16, 1, 255, 255, 15, 96, 7, 97, 7, 100, 5, 100, 0, 96, 7])
    probe_rev = b"".join(probe[i:i + 2] for i in range(len(probe) - 2, -1, -2))
    edge_inputs = (b"", probe, probe_rev, probe + b"\x2a")
    for name in ("aim3_onnx", "aim3_safetensors", "numpy_table", "python_limits", "numpy_mlp_program"):
        for sample in edge_inputs:
            want = ref_fn(sample)
            got = program_methods[name](sample)
            if got != want:
                raise ValueError(f"Niezgodność sondy brzegowej press dla {name}: {got!r} != {want!r}.")

    # Weryfikacja samego klasyfikatora na wszystkich 4080 poprawnych niepustych parach.
    pairs = np.array([(q, r) for r in range(16) for q in range(1, 256)], dtype=np.float32)
    labels = np.array([planner.lookup(limits, q, r) for r in range(16) for q in range(1, 256)], dtype=np.int64)
    clf_check = verify_classifier_parity(layers, clf_onnx, pairs, labels=labels)
    if clf_check["correct"] != 4080:
        raise ValueError(f"Klasyfikator press nie odtwarza wszystkich 4080 par: {clf_check['correct']}/4080.")

    def make_program_payloads(batch: int, count: int, seed: int) -> list[bytes]:
        rng = random.Random(seed)
        payloads = []
        for _ in range(count):
            buf = bytearray(2 * batch)
            for i in range(batch):
                draw = rng.random()
                if draw < 0.02:
                    jobs, risk = 0, rng.randint(0, 15)
                elif draw < 0.04:
                    jobs, risk = rng.randint(0, 255), rng.randint(16, 255)
                else:
                    jobs, risk = rng.randint(1, 255), rng.randint(0, 15)
                buf[2 * i] = jobs
                buf[2 * i + 1] = risk
            payloads.append(bytes(buf))
        return payloads

    def make_classifier_payloads(batch: int, count: int, seed: int) -> list[np.ndarray]:
        rng = random.Random(seed)
        payloads = []
        for _ in range(count):
            arr = np.empty((batch, 2), dtype=np.float32)
            for i in range(batch):
                arr[i, 0] = rng.randint(1, 255)
                arr[i, 1] = rng.randint(0, 15)
            payloads.append(arr)
        return payloads

    def make_clf_table_fn() -> Callable[[np.ndarray], np.ndarray]:
        def lookup(arr: np.ndarray) -> np.ndarray:
            idx = arr.astype(np.intp, copy=False)
            return cls_table[idx[:, 1], idx[:, 0]]
        return lookup

    return PreparedCase(
        name="press",
        frame_bytes=2,
        description="Drukarnia (examples/lab/press.aim): 2 B [zlecenia, ryzyko] -> decyzja + LF",
        lookup_table_feasible=True,
        lookup_table_note="Pełna domena 65 536 par mieści się w 131 072 B; dodatkowo 64 limity + bisect_left.",
        dataset_info={
            "source": "examples/lab/capacity.safetensors",
            "domain_pairs": 65536,
            "valid_nonempty_pairs": 4080,
            "layers": [2, 16, 5],
        },
        layers=layers,
        classifier_safe_bytes=clf_safe,
        classifier_onnx_bytes=clf_onnx,
        aim3=bundle,
        setup_ms={
            "compile_program": compile_ms,
            "export_classifier": clf_export_ms,
            "planner_tails": tails_ms,
            "planner_limits": limits_ms,
            "build_table_65536": table_ms,
            **bundle.timings_ms,
        },
        sizes_bytes={
            **bundle.sizes_bytes,
            "classifier_safetensors": len(clf_safe),
            "classifier_onnx": len(clf_onnx),
            "lookup_table_65536": len(table_bytes),
            "limits_64_approx_bytes": 64 * 4,
        },
        program_methods=program_methods,
        program_reference=ref_fn,
        classifier_table_factory=make_clf_table_fn,
        classifier_table_name="classifier_numpy_table",
        classifier_table_setup_ms=table_ms,
        correctness={
            "program_full_domain_pairs": 65536,
            "boundary_exact_checked": boundary_checked,
            "aim3_edge_probes": len(edge_inputs),
            "classifier": clf_check,
        },
        make_program_payloads=make_program_payloads,
        make_classifier_payloads=make_classifier_payloads,
    )


# ---------------------------------------------------------------------------
# Przypadek 2: Sygnał w trybie odczytu (tuning/signal.aim + tuning/read.aim)
# ---------------------------------------------------------------------------

def _signal_numpy_mlp(mlp: Callable[[np.ndarray], np.ndarray], data: bytes) -> bytes:
    if not data:
        return b""
    x = np.frombuffer(data, dtype=np.uint8).reshape(-1, 1).astype(np.float32)
    return (mlp(x).argmax(axis=1).astype(np.uint8) + 48).tobytes()


def prepare_signal(quick: bool = False) -> PreparedCase:
    """Przygotuj przypadek czujnika/sygnału w trybie odczytu bez modyfikacji repo."""
    del quick
    with tempfile.TemporaryDirectory(prefix="aim-bench-signal-") as tmp:
        work = Path(tmp)
        for filename in ("signal.aim", "read.aim", "train.csv", "validate.csv", "test.csv"):
            shutil.copyfile(TUNING_DIR / filename, work / filename)
        tuned, tune_ms = timed_ms(lambda: tune_model(work / "signal.aim", name="signal", hidden=[0, 4, 8]))
        layers, contract = load_classifier(work / "signal.signal.tuned.safetensors")
        (clf_safe, clf_onnx), clf_export_ms = timed_ms(lambda: export_classifier(layers, contract))
        read_source = (work / "read.aim").read_text(encoding="utf-8")
        weights, compile_ms = timed_ms(
            lambda: compile_source(read_source, base_dir=work, optimize=True, layout="sparse")
        )
        bundle = build_aim3_bundle(weights)

    # Pełna tablica 256 bajtów wyliczona z zamrożonych wag wybranego klasyfikatora.
    all_bytes_f32 = np.arange(256, dtype=np.float32).reshape(256, 1)
    def build_signal_table() -> tuple[bytes, np.ndarray]:
        ids = float64_logits(layers, all_bytes_f32).argmax(axis=1).astype(np.int64)
        table_b = bytes(48 + int(c) for c in ids)
        return table_b, ids

    (table_bytes, cls_table), table_ms = timed_ms(build_signal_table)
    table_u8 = np.frombuffer(table_bytes, dtype=np.uint8)
    mlp_eval = make_mlp_eval_bytes(layers)

    ref_fn = lambda data: data.translate(table_bytes)
    program_methods: dict[str, Callable[[bytes], bytes]] = {
        "aim3_onnx": bundle.onnx_run,
        "aim3_safetensors": bundle.safe_run,
        "python_translate_table": ref_fn,
        "numpy_table": lambda data: table_u8[np.frombuffer(data, dtype=np.uint8)].tobytes(),
        "numpy_mlp_program": lambda data: _signal_numpy_mlp(mlp_eval, data),
    }

    # Pełna weryfikacja wszystkich 256 bajtów (w tym odwrócona kolejność, duplikaty, b"").
    domain = bytes(range(256))
    edge_inputs = (b"", domain, domain[::-1], bytes([0, 88, 92, 128, 160, 168, 255, 128, 0]))
    for name, fn in program_methods.items():
        for sample in edge_inputs:
            want = ref_fn(sample)
            got = fn(sample)
            if got != want:
                raise ValueError(f"Niezgodność signal dla {name}: {got[:16]!r} != {want[:16]!r}.")

    # Weryfikacja klasyfikatora na 256 wartościach i niezależnym test.csv (8/8).
    clf_all = verify_classifier_parity(layers, clf_onnx, all_bytes_f32)
    sizes = (1, *(len(b) for _, b in layers))
    _, (test_x, test_y), _ = load_datasets(
        TUNING_DIR / "train.csv", sizes, TUNING_DIR / "test.csv",
        classes=("poza zakresem", "w zakresie"),
    )
    clf_test = verify_classifier_parity(layers, clf_onnx, test_x, labels=test_y)
    transitions = [i for i in range(1, 256) if cls_table[i] != cls_table[i - 1]]

    def make_program_payloads(batch: int, count: int, seed: int) -> list[bytes]:
        rng = random.Random(seed)
        return [bytes(rng.randint(0, 255) for _ in range(batch)) for _ in range(count)]

    def make_classifier_payloads(batch: int, count: int, seed: int) -> list[np.ndarray]:
        rng = random.Random(seed)
        return [
            np.array([[rng.randint(0, 255)] for _ in range(batch)], dtype=np.float32)
            for _ in range(count)
        ]

    def make_clf_table_fn() -> Callable[[np.ndarray], np.ndarray]:
        def lookup(arr: np.ndarray) -> np.ndarray:
            return cls_table[arr[:, 0].astype(np.intp, copy=False)]
        return lookup

    return PreparedCase(
        name="signal",
        frame_bytes=1,
        description="Sygnał w trybie odczytu (tuning/read.aim): 1 B -> '0'/'1' (bez learn)",
        lookup_table_feasible=True,
        lookup_table_note="Pełna domena 256 B mieści się w 256-bajtowej tablicy bytes.translate.",
        dataset_info={
            "source": "examples/tuning/signal.aim + read.aim",
            "domain_bytes": 256,
            "tuned_shape": tuned["best"]["shape"],
            "validation_correct": tuned["best"]["validation_correct"],
            "validation_rows": tuned["validation_rows"],
            "transitions": transitions,
        },
        layers=layers,
        classifier_safe_bytes=clf_safe,
        classifier_onnx_bytes=clf_onnx,
        aim3=bundle,
        setup_ms={
            "tune_classifier": tune_ms,
            "export_classifier": clf_export_ms,
            "compile_program": compile_ms,
            "build_table_256": table_ms,
            **bundle.timings_ms,
        },
        sizes_bytes={
            **bundle.sizes_bytes,
            "classifier_safetensors": len(clf_safe),
            "classifier_onnx": len(clf_onnx),
            "lookup_table_256": len(table_bytes),
        },
        program_methods=program_methods,
        program_reference=ref_fn,
        classifier_table_factory=make_clf_table_fn,
        classifier_table_name="classifier_numpy_table",
        classifier_table_setup_ms=table_ms,
        correctness={
            "program_full_domain_bytes": 256,
            "classifier_domain_256": clf_all,
            "classifier_test_csv": clf_test,
        },
        make_program_payloads=make_program_payloads,
        make_classifier_payloads=make_classifier_payloads,
    )


# ---------------------------------------------------------------------------
# Przypadek 3: Cyfry (digits/reader.aim, ramka 64 B)
# ---------------------------------------------------------------------------

def _synthetic_glyph_templates() -> np.ndarray:
    """Dziesięć rozróżnialnych wzorców 8x8 (wartości 0..16) dla testów offline."""
    patterns = (
        ("..####..", ".##..##.", ".##..##.", ".##..##.", ".##..##.", ".##..##.", ".##..##.", "..####.."),
        ("...##...", "..###...", "...##...", "...##...", "...##...", "...##...", "...##...", "..####.."),
        ("..####..", ".##..##.", ".....##.", "....##..", "...##...", "..##....", ".##.....", ".######."),
        ("..####..", ".##..##.", ".....##.", "..####..", ".....##.", ".....##.", ".##..##.", "..####.."),
        ("....##..", "...###..", "..#.##..", ".#..##..", ".######.", "....##..", "....##..", "....##.."),
        (".######.", ".##.....", ".##.....", ".#####..", ".....##.", ".....##.", ".##..##.", "..####.."),
        ("..####..", ".##..##.", ".##.....", ".#####..", ".##..##.", ".##..##.", ".##..##.", "..####.."),
        (".######.", ".....##.", "....##..", "...##...", "...##...", "..##....", "..##....", "..##...."),
        ("..####..", ".##..##.", ".##..##.", "..####..", ".##..##.", ".##..##.", ".##..##.", "..####.."),
        ("..####..", ".##..##.", ".##..##.", "..#####.", ".....##.", ".....##.", ".##..##.", "..####.."),
    )
    arr = np.zeros((10, 64), dtype=np.uint8)
    for digit, rows in enumerate(patterns):
        flat = [16 if ch == "#" else 0 for row in rows for ch in row]
        arr[digit] = flat
    return arr


def _write_digits_csv(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(DIGIT_HEADER)
        for row, label in zip(x, y, strict=True):
            writer.writerow([int(v) for v in row] + [int(label)])


def generate_synthetic_digits(directory: Path) -> tuple[Path, Path]:
    """Utwórz deterministyczny zbiór treningowy i testowy cyfr 8x8 bez sieci."""
    templates = _synthetic_glyph_templates()

    def build_split(per_class: int, seed: int, include_ambiguous: bool) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        rows = []
        labels = []
        for digit in range(10):
            for idx in range(per_class):
                img = templates[digit].astype(np.int16).copy()
                if include_ambiguous and idx == per_class - 1:
                    other = (digit + 5) % 10
                    img = ((img + templates[other].astype(np.int16)) // 2)
                noise = rng.integers(-2, 3, size=64, dtype=np.int16)
                img = np.clip(img + noise, 0, 16).astype(np.uint8)
                rows.append(img)
                labels.append(digit)
        return np.stack(rows), np.array(labels, dtype=np.int64)

    train_x, train_y = build_split(12, 42, include_ambiguous=False)
    test_x, test_y = build_split(10, 1337, include_ambiguous=True)
    train_csv = directory / "train.csv"
    test_csv = directory / "test.csv"
    _write_digits_csv(train_csv, train_x, train_y)
    _write_digits_csv(test_csv, test_x, test_y)
    return train_csv, test_csv


def _validate_digits_csv(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f"Brak pliku danych cyfr: {path}.")
    with path.open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src, strict=True)
        header = next(reader, None)
        if header != list(DIGIT_HEADER):
            raise ValueError(f"Nieprawidłowy nagłówek CSV w {path}; oczekiwano r0c0..r7c7,label.")
        for row_num, row in enumerate(reader, 2):
            if (len(row) != 65 or any(not v.isascii() or not v.isdecimal() for v in row)
                    or any(int(v) > 16 for v in row[:-1]) or int(row[-1]) > 9):
                raise ValueError(f"Niepoprawny wiersz {row_num} w {path} (wymagane 64 liczby 0..16 i etykieta 0..9).")


def resolve_digits_dataset(
    source_mode: str,
    digits_dir: Path | None,
    work_dir: Path,
) -> tuple[Path, Path, str]:
    """Wybierz zbiór danych cyfr (UCI, własny CSV lub syntetyczny offline)."""
    if source_mode not in ("auto", "uci", "synthetic"):
        raise ValueError("digits_source musi być jednym z: auto, uci, synthetic.")
    if digits_dir is not None:
        if source_mode == "synthetic":
            raise ValueError("Nie łącz --digits-dir z --digits-source synthetic.")
        train_csv = digits_dir / "train.csv"
        test_csv = digits_dir / "test.csv"
        _validate_digits_csv(train_csv)
        _validate_digits_csv(test_csv)
        return train_csv, test_csv, "csv"
    if source_mode == "synthetic":
        train_csv, test_csv = generate_synthetic_digits(work_dir)
        return train_csv, test_csv, "synthetic"
    uci_train = DEFAULT_UCI_DIR / "train.csv"
    uci_test = DEFAULT_UCI_DIR / "test.csv"
    if uci_train.is_file() and uci_test.is_file():
        _validate_digits_csv(uci_train)
        _validate_digits_csv(uci_test)
        return uci_train, uci_test, "uci"
    if source_mode == "uci":
        raise ValueError(
            f"Nie znaleziono danych UCI w {DEFAULT_UCI_DIR}. "
            "Przygotuj je przez: python examples/digits/prepare.py uci-digits.zip"
        )
    train_csv, test_csv = generate_synthetic_digits(work_dir)
    return train_csv, test_csv, "synthetic"


def _digits_python_loop(layers: tuple, data: bytes) -> bytes:
    """Czytelna pętla rekord po rekordzie w Pythonie z pojedynczym MLP NumPy."""
    if not data:
        return b""
    size = len(data)
    n_full = size // 64
    out = bytearray()
    hidden_w, hidden_b = layers[0]
    rest = layers[1:]
    for idx in range(n_full):
        offset = idx * 64
        frame = data[offset:offset + 64]
        if max(frame) > 16:
            out.extend(b"INVALID\n")
            continue
        if not any(frame):
            out.extend(b"BLANK\n")
            continue
        values = np.frombuffer(frame, dtype=np.uint8).astype(np.float32)
        values = np.maximum(np.float32(0), hidden_w @ values + hidden_b)
        for i, (w, b) in enumerate(rest):
            values = w @ values + b
            if i != len(rest) - 1:
                values = np.maximum(np.float32(0), values)
        probs = float64_softmax(values)
        score = int(probs.max() * 100.0 + 0.5)
        if score >= 90:
            out.extend(DIGIT_LINES[int(values.argmax())])
        else:
            out.extend(b"?\n")
    if size % 64:
        out.extend(b"INCOMPLETE\n")
    return bytes(out)


def _digits_numpy_vectorized(mlp: Callable[[np.ndarray], np.ndarray], data: bytes) -> bytes:
    """Wektorowe NumPy dla partii 64-bajtowych pól z regułami reader.aim."""
    size = len(data)
    if size == 0:
        return b""
    n_full = size // 64
    has_tail = bool(size % 64)
    if n_full == 0:
        return b"INCOMPLETE\n"
    rows = np.frombuffer(data, dtype=np.uint8, count=n_full * 64).reshape(n_full, 64)
    invalid = (rows > 16).any(axis=1)
    blank = (~invalid) & (~rows.any(axis=1))
    active = np.flatnonzero(~(invalid | blank))
    lines: list[bytes] = [b"INVALID\n" if inv else b"BLANK\n" for inv in invalid]
    if active.size:
        logits = mlp(rows[active].astype(np.float32))
        probs = float64_softmax(logits)
        scores = np.floor(probs.max(axis=1) * 100.0 + 0.5).astype(np.int64)
        classes = logits.argmax(axis=1)
        for pos, cls_id, score in zip(active.tolist(), classes.tolist(), scores.tolist()):
            lines[pos] = DIGIT_LINES[cls_id] if score >= 90 else b"?\n"
    if has_tail:
        lines.append(b"INCOMPLETE\n")
    return b"".join(lines)


def prepare_digits(
    *,
    digits_source: str = "auto",
    digits_dir: Path | None = None,
    quick: bool = False,
) -> PreparedCase:
    """Przygotuj przypadek czytnika cyfr (examples/digits/reader.aim)."""
    del quick
    with tempfile.TemporaryDirectory(prefix="aim-bench-digits-") as tmp:
        work = Path(tmp)
        train_csv, test_csv, kind = resolve_digits_dataset(digits_source, digits_dir, work)
        if train_csv.parent != work:
            shutil.copyfile(train_csv, work / "train.csv")
            shutil.copyfile(test_csv, work / "test.csv")
        source = (DIGITS_DIR / "reader.aim").read_text(encoding="utf-8")
        program = Program(source, work)
        weights, compile_ms = timed_ms(lambda: optimize_weights(compile_program(program, layout="sparse")))
        trained = program.trained["digit"]
        layers = trained.layers
        contract = trained.contract
        (clf_safe, clf_onnx), clf_export_ms = timed_ms(lambda: export_classifier(layers, contract))
        bundle = build_aim3_bundle(weights)
        sizes = (64, *(len(b) for _, b in layers))
        (_, train_y), (test_x, test_y), _ = load_datasets(
            work / "train.csv", sizes, work / "test.csv",
            classes=tuple(map(str, range(10))),
        )
        dataset_kind = "uci" if (len(train_y), len(test_y)) == (3823, 1797) else kind

    mlp_eval = make_mlp_eval_bytes(layers)
    ref_fn = lambda data: _digits_numpy_vectorized(mlp_eval, data)
    program_methods: dict[str, Callable[[bytes], bytes]] = {
        "aim3_onnx": bundle.onnx_run,
        "aim3_safetensors": bundle.safe_run,
        "python_loop_numpy": lambda data: _digits_python_loop(layers, data),
        "numpy_vectorized": ref_fn,
    }

    # Weryfikacja klasyfikatora na całym zbiorze testowym (łącznie z progiem 90%).
    clf_check = verify_classifier_parity(
        layers, clf_onnx, test_x, labels=test_y, confidence_threshold=90
    )

    # Sonda brzegowa: poprawna, (opcjonalnie słaba <90%), INVALID, BLANK, duplikat, odwrócenie, b"", INCOMPLETE.
    test_u8 = test_x.astype(np.uint8)
    probs = float64_softmax(float64_logits(layers, test_x))
    scores = np.floor(probs.max(axis=1) * 100.0 + 0.5).astype(np.int64)
    good_idx = int(np.flatnonzero(scores >= 90)[0]) if np.any(scores >= 90) else 0
    low_candidates = np.flatnonzero(scores < 90)
    second_idx = int(low_candidates[0]) if low_candidates.size else min(1, len(test_u8) - 1)
    invalid_field = bytes(63) + b"\x11"
    blank_field = bytes(64)
    probe = (
        test_u8[good_idx].tobytes()
        + invalid_field
        + blank_field
        + test_u8[second_idx].tobytes()
        + test_u8[good_idx].tobytes()
    )
    probe_rev = (
        test_u8[second_idx].tobytes()
        + test_u8[good_idx].tobytes()
    )
    probe_tail = test_u8[good_idx].tobytes() + b"\x01"
    edge_inputs = (b"", probe, probe_rev, probe_tail)
    for name, fn in program_methods.items():
        for sample in edge_inputs:
            want = ref_fn(sample)
            got = fn(sample)
            if got != want:
                raise ValueError(f"Niezgodność sondy brzegowej digits dla {name}: {got!r} != {want!r}.")

    def make_program_payloads(batch: int, count: int, seed: int) -> list[bytes]:
        rng = random.Random(seed)
        n = len(test_u8)
        payloads = []
        for _ in range(count):
            indices = [rng.randrange(n) for _ in range(batch)]
            payloads.append(test_u8[indices].tobytes())
        return payloads

    def make_classifier_payloads(batch: int, count: int, seed: int) -> list[np.ndarray]:
        rng = random.Random(seed)
        n = len(test_x)
        payloads = []
        for _ in range(count):
            indices = [rng.randrange(n) for _ in range(batch)]
            payloads.append(np.ascontiguousarray(test_x[indices], dtype=np.float32))
        return payloads

    return PreparedCase(
        name="digits",
        frame_bytes=64,
        description="Czytnik cyfr (examples/digits/reader.aim): 64 B -> cyfra/'?'/'BLANK'/'INVALID'/'INCOMPLETE'",
        lookup_table_feasible=False,
        lookup_table_note="Domena 17^64 wyklucza tablicę przeglądową.",
        dataset_info={
            "kind": dataset_kind,
            "train_rows": int(len(train_y)),
            "test_rows": int(len(test_y)),
            "layers": list(sizes),
            "train_correct": int(trained.correct),
        },
        layers=layers,
        classifier_safe_bytes=clf_safe,
        classifier_onnx_bytes=clf_onnx,
        aim3=bundle,
        setup_ms={
            "compile_and_train_program": compile_ms,
            "export_classifier": clf_export_ms,
            **bundle.timings_ms,
        },
        sizes_bytes={
            **bundle.sizes_bytes,
            "classifier_safetensors": len(clf_safe),
            "classifier_onnx": len(clf_onnx),
        },
        program_methods=program_methods,
        program_reference=ref_fn,
        classifier_table_factory=None,
        classifier_table_name="",
        classifier_table_setup_ms=0.0,
        correctness={
            "aim3_edge_probes": len(edge_inputs),
            "edge_probe_included_low_confidence": bool(low_candidates.size),
            "classifier": clf_check,
        },
        make_program_payloads=make_program_payloads,
        make_classifier_payloads=make_classifier_payloads,
    )
