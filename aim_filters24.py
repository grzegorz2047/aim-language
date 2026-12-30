"""Hipotezy o filtrach i synteza samodzielnego programu net dla jednego kanału."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

from aim_archive24 import F32_LIMIT, _check, _read, _snapshot, compress, decompress, output_file
from aim_gguf24 import read_index
from aim_rules24 import RULES, encode_f32, decode_f32


PATTERNS = {
    "impulse_3": (0, 0, 0, 1), "impulse_2": (0, 0, 1, 0),
    "impulse_1": (0, 1, 0, 0), "impulse_0": (1, 0, 0, 0),
    "delta_1": (0, 0, -1, 1), "delta_2": (0, -1, 0, 1), "delta_3": (-1, 0, 0, 1),
    "sum_2": (0, 0, 1, 1), "sum_3": (0, 1, 1, 1), "sum_4": (1, 1, 1, 1),
    "binomial": (1, 3, 3, 1), "second": (0, 1, -2, 1), "third": (-1, 3, -3, 1),
    "last_vs_previous_3": (-1, -1, -1, 3), "half_change": (-1, -1, 1, 1),
}
_BASIS = np.asarray(list(PATTERNS.values()), dtype=np.float64)


def _filters(t):
    return t.typ == 0 and len(t.shape) == 2 and t.shape[0] == 4


def _fit(x):
    gain = (x @ _BASIS.T) / np.sum(_BASIS ** 2, axis=1)
    delta = x[:, None, :] - gain[:, :, None] * _BASIS
    error = np.linalg.norm(delta, axis=2) / np.linalg.norm(x, axis=1)[:, None]
    return error, gain


def _count_filters(raw, name, first, counts, examples):
    with np.errstate(invalid="ignore"):
        x = np.frombuffer(raw, "<f4").astype(np.float64).reshape(-1, 4)
    indices = np.flatnonzero(np.isfinite(x).all(axis=1) & np.any(x != 0, axis=1))
    counts["skipped"] += len(x) - len(indices)
    if not len(indices):
        return
    error, gain = _fit(x[indices])
    best = error.min(axis=1)
    counts["tested"] += len(indices)
    counts["within_10pct"] += int((best <= .1).sum())
    counts["within_1pct"] += int((best <= .01).sum())
    counts["exact"] += int((best == 0).sum())
    for i, pattern in enumerate(PATTERNS):
        row = examples.setdefault(pattern, {"within_10pct": 0, "best": None})
        row["within_10pct"] += int((error[:, i] <= .1).sum())
        j = int(np.argmin(error[:, i]))
        if row["best"] is None or error[j, i] < row["best"]["relative_l2"]:
            row["best"] = {"tensor": name, "channel": int(first + indices[j]),
                           "relative_l2": float(error[j, i]), "gain": float(gain[j, i])}


def discover(path):
    counts = Counter()
    filters = dict(tested=0, skipped=0, within_10pct=0, within_1pct=0, exact=0)
    examples = {}
    exceptions = fp32 = tensors = 0
    with Path(path).open("rb") as f:
        snapshot = _snapshot(f)
        index = read_index(f)
        _check(index, "Model GGUF nie zawiera tensorów.")
        for t in index:
            if t.typ != 0:
                continue
            tensors += 1
            f.seek(t.offset)
            for offset in range(0, t.size, F32_LIMIT):
                raw = _read(f, min(t.size - offset, F32_LIMIT))
                blob, fit = encode_f32(raw, compress)
                _check(decode_f32(blob, len(raw), decompress) == raw, "Błąd odtworzenia wag F32.")
                fp32 += fit["values"]
                counts[fit["best_rule"]] += fit["values"]
                exceptions += fit["best_exceptions"]
                if _filters(t) and t.name.endswith("ssm_conv1d.weight"):
                    _count_filters(raw, t.name, offset // 16, filters, examples)
        _check(snapshot == _snapshot(f), "Model zmienił się podczas analizy.")
    return {"tensors": len(index), "bytes": snapshot[0], "fp32_tensors": tensors,
            "fp32_values": fp32, "tested_rules": len(RULES), "best_rule_values": dict(counts),
            "best_rule_exceptions": exceptions, "fp32_verified": bool(fp32),
            "filters": {**filters, "patterns": examples}}


def _vector(array):
    return "vector_f32(values=" + json.dumps(array.tolist(), allow_nan=False) + ")"


def _source(weights, pattern):
    """Przybliżenie nie może zmienić bitów wag. W razie potrzeby zachowaj wektor."""
    x = weights.astype(np.float64).reshape(1, 4)
    error, gain = _fit(x)
    i = int(np.argmin(error[0])) if pattern == "best" else list(PATTERNS).index(pattern)
    name = list(PATTERNS)[i]
    with np.errstate(over="ignore", invalid="ignore"):
        scale = np.asarray([gain[0, i]], dtype="<f4")
        shape = _BASIS[i].astype("<f4")
        estimate = scale * shape
        residual = weights - estimate
        exact = (estimate + residual).tobytes() == weights.tobytes()
    prefix = "opset 17 ir 8\nnet filtr(x: [f32; 1, 4]) -> [f32; 1] {\n"
    end = "    let wynik = x @ wagi\n    return wynik\n}\n"
    original = prefix + "    let wagi = " + _vector(weights) + "\n" + end
    program = original
    if exact:
        program = (prefix + f"    let {name} = {_vector(shape)}\n"
                   f"    let skala = {_vector(scale)}\n"
                   f"    let wzorzec = {name} * skala\n"
                   f"    let poprawka = {_vector(residual)}\n"
                   "    let wagi = wzorzec + poprawka\n" + end)
    return program, original, {"pattern": name, "relative_l2": float(error[0, i]),
                               "coefficients": weights.tolist(), "used_pattern": exact}


def _test_program(text, original, weights):
    from onnx import TensorProto, helper
    from aim_lang.net.syntax import parse_net
    from aim_lang.net.build import build_net
    from aim_lang.net.verify import make_session

    model = build_net(parse_net(text), {})
    baseline = make_session(build_net(parse_net(original), {}))
    compiled = make_session(model)
    model.graph.output.append(helper.make_tensor_value_info("wagi", TensorProto.FLOAT, [4]))
    exposed = make_session(model, optimize=False)
    probes = np.vstack((np.eye(4), np.ones(4), [1, -1, 1, -1])).astype(np.float32)
    for probe in probes:
        feed = {"x": probe[None, :]}
        y, recovered = exposed.run(None, feed)
        ref = baseline.run(None, feed)[0].tobytes()
        if (recovered.tobytes() != weights.tobytes() or y.tobytes() != ref
                or compiled.run(None, feed)[0].tobytes() != ref):
            return False
    return True


def extract(path, tensor, channel, pattern, output):
    _check(Path(output).suffix.lower() == ".aim", "Program wymaga rozszerzenia .aim.")
    with Path(path).open("rb") as f:
        snapshot = _snapshot(f)
        t = next((t for t in read_index(f) if t.name == tensor), None)
        _check(t is not None, "Nie znaleziono tensora o podanej nazwie.")
        _check(_filters(t), "Wymagany tensor FP32 o wymiarach GGUF [4, liczba kanałów].")
        _check(0 <= channel < t.shape[1], f"Numer kanału musi należeć do zakresu 0–{t.shape[1] - 1}.")
        f.seek(t.offset + 16 * channel)
        weights = np.frombuffer(_read(f, 16), "<f4")
        _check(snapshot == _snapshot(f), "Model zmienił się podczas odczytu.")
    _check(np.isfinite(weights).all() and np.any(weights != 0),
           "Dopasowanie wymaga skończonych wag i niezerowego filtra.")
    program, original, info = _source(weights, pattern)
    if not _test_program(program, original, weights):
        _check(program != original and _test_program(original, original, weights),
               "Nie potwierdzono poprawności współczynników lub wyników w ONNX Runtime.")
        program = original
        info["used_pattern"] = False
    with output_file(output) as out:
        out.write(program.encode("utf-8"))
    return dict(info, tensor=t.name, channel=channel, output=str(output),
                weights_identical=True, probes_passed=6)
