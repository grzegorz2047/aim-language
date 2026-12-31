"""Etap 7.6: raport kosztu modelu, dowód zakresów sum i opcjonalny graf całkowity ONNX."""

from __future__ import annotations

import ctypes as ct
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
from random import Random
from statistics import median
import sys
import tempfile
from time import perf_counter_ns
from typing import Any

import numpy as np

from aim_lang.core.contracts import KEY, load_tensors, write_onnx_contract
from aim_lang.frames.program import FrameProgram, metadata as read_metadata, ort_session
from aim_lang.frames.ir import decode_plan
from aim_lang.frames.onnx_graph import Graph as FrameGraph


INT8_MIN = -128
INT8_MAX = 127
INT32_LIMIT = 2**31 - 1
F32_EXACT_LIMIT = 2**24
F64_EXACT_LIMIT = 2**53
VALID_SEMANTICS = ("aim", "exact-int")
COST_META_KEY = "aim.cost.integer"


def _peak_process_bytes() -> int | None:
    if os.name == "nt":
        from ctypes import wintypes as w

        class Counters(ct.Structure):
            _fields_ = [
                ("cb", w.DWORD),
                ("faults", w.DWORD),
                ("peak", ct.c_size_t),
                ("other", ct.c_size_t * 7),
            ]

        values = Counters()
        values.cb = ct.sizeof(values)
        ct.windll.kernel32.GetCurrentProcess.restype = w.HANDLE
        handle = ct.windll.kernel32.GetCurrentProcess()
        if ct.windll.psapi.GetProcessMemoryInfo(w.HANDLE(handle), ct.byref(values), values.cb):
            return int(values.peak)
        return None
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage * (1 if sys.platform == "darwin" else 1024))


def _check_input_max(input_max: int) -> int:
    if type(input_max) is not int or not 0 <= input_max <= 255:
        raise ValueError("input_max musi być liczbą całkowitą z zakresu 0…255.")
    return input_max


def _check_semantics(semantics: str) -> str:
    if semantics not in VALID_SEMANTICS:
        raise ValueError("Semantyka musi mieć wartość 'aim' albo 'exact-int'.")
    return semantics


def _write_new_atomic(path: Path, blob: bytes) -> Path:
    if path.exists():
        raise ValueError(f"Plik już istnieje: {path}. Podaj nową nazwę.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".aim-cost-") as tmp:
        staged = Path(tmp) / "out"
        staged.write_bytes(blob)
        staged.replace(path)
    return path


def _check_precision(precision: str) -> str:
    if precision not in ("f32", "f64"):
        raise ValueError("Precyzja musi mieć wartość 'f32' albo 'f64'.")
    return precision


def prove_classifier(
    layers: list[tuple[np.ndarray, np.ndarray]],
    *,
    input_max: int = 255,
    semantics: str = "aim",
    precision: str = "f64",
) -> dict[str, Any]:
    """Sprawdź całkowitość wag i wyznacz ścisłe, niezależne od kolejności przedziały sum."""
    input_max = _check_input_max(input_max)
    semantics = _check_semantics(semantics)
    precision = _check_precision(precision)
    if not layers:
        return {
            "eligible": False,
            "mode": "none",
            "input_max": input_max,
            "semantics": semantics,
            "precision": precision,
            "reason": "Klasyfikator nie zawiera żadnych warstw.",
            "layers": [],
        }

    for idx, (w, b) in enumerate(layers):
        if w.ndim != 2 or b.ndim != 1 or w.shape[0] != b.shape[0]:
            raise ValueError(f"Nieprawidłowy kształt warstwy {idx}.")
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
            return {
                "eligible": False,
                "mode": "none",
                "input_max": input_max,
                "semantics": semantics,
                "precision": precision,
                "reason": f"Warstwa {idx} zawiera wartości nieskończone lub NaN.",
                "layers": [],
            }
        if not (np.all(w == np.rint(w)) and np.all(b == np.rint(b))):
            return {
                "eligible": False,
                "mode": "none",
                "input_max": input_max,
                "semantics": semantics,
                "precision": precision,
                "reason": f"Wagi lub przesunięcia w warstwie {idx} zawierają wartości ułamkowe.",
                "layers": [],
            }

    w0 = layers[0][0]
    w0_min, w0_max = int(w0.min()), int(w0.max())
    if w0_min < INT8_MIN or w0_max > INT8_MAX:
        return {
            "eligible": False,
            "mode": "none",
            "input_max": input_max,
            "semantics": semantics,
            "precision": precision,
            "reason": (
                f"Wagi pierwszej warstwy [{w0_min}, {w0_max}] wykraczają poza "
                f"zakres int8 ({INT8_MIN}…{INT8_MAX})."
            ),
            "layers": [],
        }

    prev_lo = [0] * int(w0.shape[1])
    prev_hi = [input_max] * int(w0.shape[1])
    layer_reports: list[dict[str, Any]] = []

    for idx, (w, b) in enumerate(layers):
        out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
        if in_dim != len(prev_lo):
            raise ValueError(f"Niezgodny wymiar wejścia warstwy {idx}.")
        # Czyste inty Pythona — brak ostrzeżeń i przepełnień przy dowolnie dużych float32/float64.
        w_int = [[int(v) for v in row] for row in w.tolist()]
        b_int = [int(v) for v in b.tolist()]
        w_max_abs = max((abs(wk) for row in w_int for wk in row), default=0)
        b_max_abs = max((abs(bj) for bj in b_int), default=0)

        cur_lo: list[int] = []
        cur_hi: list[int] = []
        dot_neg_bound = 0
        dot_pos_bound = 0
        for j in range(out_dim):
            bj = b_int[j]
            row = w_int[j]
            dot_lo = 0
            dot_hi = 0
            neg_sum = 0
            pos_sum = 0
            for k in range(in_dim):
                wk = row[k]
                p1 = wk * prev_lo[k]
                p2 = wk * prev_hi[k]
                lo_k = p1 if p1 < p2 else p2
                hi_k = p2 if p1 < p2 else p1
                dot_lo += lo_k
                dot_hi += hi_k
                if lo_k < 0:
                    neg_sum += lo_k
                if hi_k > 0:
                    pos_sum += hi_k
            if abs(neg_sum) > dot_neg_bound:
                dot_neg_bound = abs(neg_sum)
            if abs(pos_sum) > dot_pos_bound:
                dot_pos_bound = abs(pos_sum)
            cur_lo.append(dot_lo + bj)
            cur_hi.append(dot_hi + bj)

        min_sum = min(cur_lo)
        max_sum = max(cur_hi)
        max_abs = max(abs(min_sum), abs(max_sum))
        # Uwzględniamy operandy, sumy cząstkowe PRZED biasem (niezależnie od kolejności) i wynik z biasem.
        peak_abs = max(w_max_abs, b_max_abs, dot_neg_bound, dot_pos_bound, max_abs)
        layer_reports.append({
            "layer": idx,
            "in_features": in_dim,
            "out_features": out_dim,
            "min_sum": min_sum,
            "max_sum": max_sum,
            "max_abs": max_abs,
            "peak_abs": peak_abs,
            "w_max_abs": w_max_abs,
            "b_max_abs": b_max_abs,
            "fits_int32": peak_abs <= INT32_LIMIT,
            "fits_float32_exact": peak_abs <= F32_EXACT_LIMIT,
            "fits_float64_exact": peak_abs <= F64_EXACT_LIMIT,
        })
        if idx < len(layers) - 1:
            prev_lo = [0 if v < 0 else v for v in cur_lo]
            prev_hi = [0 if v < 0 else v for v in cur_hi]

    if not all(item["fits_int32"] for item in layer_reports):
        worst = max(layer_reports, key=lambda item: item["peak_abs"])
        return {
            "eligible": False,
            "mode": "none",
            "input_max": input_max,
            "semantics": semantics,
            "precision": precision,
            "reason": (
                f"Operand lub suma pośrednia w warstwie {worst['layer']} "
                f"(peak|s|={worst['peak_abs']}) przekracza zakres int32 (±{INT32_LIMIT})."
            ),
            "layers": layer_reports,
        }

    if all(item["fits_float32_exact"] for item in layer_reports):
        return {
            "eligible": True,
            "mode": "exact_i8_f32",
            "input_max": input_max,
            "semantics": semantics,
            "precision": precision,
            "reason": None,
            "layers": layer_reports,
        }

    if semantics == "aim" and precision == "f32":
        return {
            "eligible": False,
            "mode": "none",
            "input_max": input_max,
            "semantics": semantics,
            "precision": precision,
            "reason": (
                "Precyzja f32 może zaokrąglać sumy pośrednie powyżej 2^24; "
                "brak dowodu równoważności w arytmetyce całkowitej."
            ),
            "layers": layer_reports,
        }

    hidden_exact = all(item["fits_float32_exact"] for item in layer_reports[:-1])
    if semantics == "aim" and not hidden_exact:
        return {
            "eligible": False,
            "mode": "none",
            "input_max": input_max,
            "semantics": semantics,
            "precision": precision,
            "reason": (
                "Warstwa ukryta przekracza dokładny zakres float32 (±2^24); "
                "brak dowodu równoważności w semantyce AIM."
            ),
            "layers": layer_reports,
        }

    return {
        "eligible": True,
        "mode": "exact_i32",
        "input_max": input_max,
        "semantics": semantics,
        "precision": precision,
        "reason": None,
        "layers": layer_reports,
    }


def _extract_onnx_classifiers(model: Any, info: dict[str, Any]) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    from onnx import numpy_helper

    inits = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    models_meta = info.get("models") or {}
    found: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for name, spec in models_meta.items():
        prefix = f"model.{spec['index']}.layers."
        layers: list[tuple[np.ndarray, np.ndarray]] = []
        i = 0
        while f"{prefix}{i}.weight" in inits and f"{prefix}{i}.bias" in inits:
            layers.append((inits[f"{prefix}{i}.weight"], inits[f"{prefix}{i}.bias"]))
            i += 1
        if layers:
            found[name] = layers
    return found


def _synthetic_samples(width: int, *, input_max: int = 255, count: int = 256, seed: int = 707) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows: list[np.ndarray] = [
        np.zeros(width, dtype=np.uint8),
        np.full(width, input_max, dtype=np.uint8),
    ]
    if input_max >= 1 and width <= 256:
        for i in range(min(width, 64)):
            vec = np.zeros(width, dtype=np.uint8)
            vec[i] = input_max
            rows.append(vec)
    # Jeśli wejście wygląda na 9-pozycyjny one-hot (Ogonek 243 B), dodaj poprawne okna.
    if width == 243 and input_max <= 1:
        sym = rng.integers(0, 27, (count, 9), dtype=np.uint8)
        rows.extend(np.eye(27, dtype=np.uint8)[sym].reshape(count, 243))
    else:
        rows.extend(rng.integers(0, input_max + 1, (count, width), dtype=np.uint8))
    return np.ascontiguousarray(np.stack(rows[: max(count, len(rows))]), dtype=np.uint8)


def _measure_single(path: Path, raw: bytes, suffix: str, *, batch_sizes: tuple[int, ...], trials: int, seed: int) -> list[dict[str, Any]]:
    from aim_lang.records.extensions import Artifact

    art = Artifact(raw, suffix)
    if art.single or art.kind not in ("record", "frames"):
        return []
    width = art.width
    max_batch = art.limit
    pool = _synthetic_samples(width, input_max=255, count=max(batch_sizes), seed=seed)
    results: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for size in batch_sizes:
        if size <= 0 or size > max_batch:
            continue
        indices = rng.integers(0, len(pool), size=size)
        batch = np.ascontiguousarray(pool[indices], dtype=np.uint8)
        # Rozgrzewka.
        for _ in range(3):
            art.run(batch)
        times_ns: list[int] = []
        for _ in range(trials):
            t0 = perf_counter_ns()
            art.run(batch)
            times_ns.append(perf_counter_ns() - t0)
        times_ns.sort()
        results.append({
            "batch": size,
            "trials": trials,
            "p50_us": round(median(times_ns) / 1000.0, 3),
            "p95_us": round(times_ns[ceil(0.95 * len(times_ns)) - 1] / 1000.0, 3),
            "bytes_input": int(batch.nbytes),
        })
    return results


def analyze_model(
    path: str | Path,
    *,
    input_max: int = 255,
    semantics: str = "aim",
    batch_sizes: tuple[int, ...] = (1, 128, 2048),
    measure: bool = False,
    trials: int = 15,
    seed: int = 707,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Wyznacz raport kosztu, pamięci roboczej i dowód zakresów dla modelu AIM."""
    input_max = _check_input_max(input_max)
    semantics = _check_semantics(semantics)
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"Nie znaleziono pliku modelu: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix not in (".safetensors", ".onnx"):
        raise ValueError("Raport kosztu wymaga pliku .safetensors albo .onnx.")
    raw = file_path.read_bytes()
    digest = sha256(raw).hexdigest()
    meta = read_metadata(raw, suffix)

    display_path = file_path.resolve().as_posix()
    if base_dir is not None:
        try:
            display_path = Path(os.path.relpath(file_path.resolve(), Path(base_dir).resolve())).as_posix()
        except ValueError:
            pass

    report: dict[str, Any] = {
        "path": display_path,
        "file_bytes": len(raw),
        "sha256": digest,
        "format": suffix.lstrip("."),
        "kind": meta.get("aim.kind"),
        "format_version": meta.get("aim.format"),
        "input_max": input_max,
        "semantics": semantics,
        "classifiers": [],
        "batch_memory_estimates": [],
    }

    frames_info = json.loads(meta["aim.frames"]) if "aim.frames" in meta else None
    if isinstance(frames_info, dict):
        width = int(frames_info["width"])
        out_dim = int(frames_info["output"])
        report["input_bytes"] = width
        report["output_bytes"] = out_dim
        report["max_batch"] = int(frames_info["max_batch"])
        for size in batch_sizes:
            if size > 0:
                report["batch_memory_estimates"].append({
                    "batch": size,
                    "input_bytes": size * width,
                    "output_bytes": size * out_dim,
                    "estimated_io_bytes": size * (width + out_dim + 16),
                })

    if suffix == ".safetensors" and meta.get("aim.kind") in ("record", "frames"):
        tensors = load_tensors(raw)
        plan, networks, _ = decode_plan(tensors)
        for name, layers in networks.items():
            entry: dict[str, Any] = {
                "name": name,
                "parameters": int(sum(w.size + b.size for w, b in layers)),
                "proof": prove_classifier(
                    layers, input_max=input_max, semantics=semantics, precision=plan.precision
                ),
            }
            if input_max != 255:
                entry["proof_unconstrained_u8"] = prove_classifier(
                    layers, input_max=255, semantics=semantics, precision=plan.precision
                )
            report["classifiers"].append(entry)
    elif suffix == ".onnx":
        import onnx

        model = onnx.load_model_from_string(raw)
        op_counts: dict[str, int] = {}
        for node in model.graph.node:
            op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        report["onnx"] = {
            "nodes": len(model.graph.node),
            "initializers": len(model.graph.initializer),
            "ops": dict(sorted(op_counts.items())),
        }
        if isinstance(frames_info, dict):
            precision = frames_info.get("precision", "f64")
            extracted = _extract_onnx_classifiers(model, frames_info)
            for name, layers in extracted.items():
                entry = {
                    "name": name,
                    "parameters": int(sum(w.size + b.size for w, b in layers)),
                    "proof": prove_classifier(
                        layers, input_max=input_max, semantics=semantics, precision=precision
                    ),
                }
                if input_max != 255:
                    entry["proof_unconstrained_u8"] = prove_classifier(
                        layers, input_max=255, semantics=semantics, precision=precision
                    )
                report["classifiers"].append(entry)

    if measure:
        report["measurements"] = _measure_single(
            file_path, raw, suffix, batch_sizes=batch_sizes, trials=trials, seed=seed
        )
    return report


class _IntegerGraph(FrameGraph):
    """Podklasa frame_onnx.Graph podstawiająca udowodnione warstwy całkowite."""

    def __init__(self, plan: Any, tensors: dict[str, np.ndarray], info: dict[str, Any], proofs: dict[str, dict[str, Any]], semantics: str) -> None:
        super().__init__(plan, tensors, info)
        self.proofs = proofs
        self.semantics = semantics
        self._i32_outputs: set[str] = set()
        self._replaced_keys: set[str] = set()

    def _raw_uint8_input(self, args: tuple[int, ...]) -> str:
        if not args:
            return "input"
        if len(args) == 1 and self.plan.ops[args[0]][0] == "vector":
            lo, hi = self.plan.ops[args[0]][1], self.plan.ops[args[0]][2]
            if lo == 0 and hi == self.plan.width:
                return "input"
            return self.op("Slice", "input", self.const([lo]), self.const([hi]), self.const([1]))
        return self.cast(self.concat([self.names[k] for k in args]), 2)  # TensorProto.UINT8

    def model(self, name: str, args: tuple[int, ...]) -> str:
        from onnx import TensorProto as T

        proof = self.proofs[name]
        mode = proof["mode"]
        idx = self.info["models"][name]["index"]
        prefix = f"model.{idx}.layers."
        n_layers = len(self.plan.sizes[name]) - 1

        # Zachowaj oryginalne parametry jako źródło i oznacz do usunięcia z finalnego modelu.
        layers = [
            (self.params[f"{prefix}{i}.weight"], self.params[f"{prefix}{i}.bias"])
            for i in range(n_layers)
        ]
        for i in range(n_layers):
            self._replaced_keys.add(f"{prefix}{i}.weight")
            self._replaced_keys.add(f"{prefix}{i}.bias")

        x_u8 = self._raw_uint8_input(args)
        w0_name = f"int.{idx}.w0"
        self.params[w0_name] = np.ascontiguousarray(layers[0][0].T, dtype=np.int8)
        prod = self.op("MatMulInteger", x_u8, w0_name)

        if mode == "exact_i8_f32":
            b0_name = f"int.{idx}.b0"
            self.params[b0_name] = np.ascontiguousarray(layers[0][1], dtype=np.float32)
            x = self.op("Add", self.cast(prod, T.FLOAT), b0_name)
            for i in range(1, n_layers):
                x = self.op("Relu", x)
                wi_name = f"int.{idx}.w{i}"
                bi_name = f"int.{idx}.b{i}"
                self.params[wi_name] = np.ascontiguousarray(layers[i][0], dtype=np.float32)
                self.params[bi_name] = np.ascontiguousarray(layers[i][1], dtype=np.float32)
                x = self.op("Gemm", x, wi_name, bi_name, transB=1)
            return x

        # mode == "exact_i32"
        b0_name = f"int.{idx}.b0"
        self.params[b0_name] = np.ascontiguousarray(layers[0][1], dtype=np.int32)
        x = self.op("Add", prod, b0_name)
        for i in range(1, n_layers):
            zero_i32 = self.const(0, np.int32)
            x = self.op("Max", x, zero_i32)
            wi_name = f"int.{idx}.w{i}"
            bi_name = f"int.{idx}.b{i}"
            self.params[wi_name] = np.ascontiguousarray(layers[i][0].T, dtype=np.int32)
            self.params[bi_name] = np.ascontiguousarray(layers[i][1], dtype=np.int32)
            x = self.op("Add", self.op("MatMul", x, wi_name), bi_name)

        if self.semantics == "aim":
            return self.cast(x, T.FLOAT)
        self._i32_outputs.add(x)
        return x


def build_integer_onnx(
    safe_path: str | Path,
    *,
    input_max: int = 255,
    semantics: str = "aim",
) -> tuple[bytes, dict[str, Any]]:
    """Zbuduj dowiedzenie równoważny graf ONNX z arytmetyką całkowitą."""
    import onnx
    from onnx import TensorProto as T
    from onnx.helper import make_graph, make_model, make_opsetid, make_tensor_value_info as port
    from onnx.numpy_helper import from_array

    input_max = _check_input_max(input_max)
    semantics = _check_semantics(semantics)
    raw = Path(safe_path).read_bytes()
    meta = read_metadata(raw, ".safetensors")
    if meta.get("aim.kind") not in ("record", "frames"):
        raise ValueError("Obniżenie całkowite obsługuje programy typu record i frames.")
    tensors = load_tensors(raw)
    plan, networks, info = decode_plan(tensors)
    if not networks:
        raise ValueError("Program nie zawiera żadnych klasyfikatorów.")

    proofs: dict[str, dict[str, Any]] = {}
    for name, layers in networks.items():
        proof = prove_classifier(
            layers, input_max=input_max, semantics=semantics, precision=plan.precision
        )
        if not proof["eligible"]:
            raise ValueError(f"Klasyfikator {name}: {proof['reason']}")
        proofs[name] = proof

    for op, *args in plan.ops:
        if op == "call":
            call_args = args[1:]
            if call_args and not (len(call_args) == 1 and plan.ops[call_args[0]][0] == "vector"):
                for ref in call_args:
                    t = plan.type(ref)
                    if t.kind != "int" or not (0 <= t.low <= t.high <= input_max):
                        raise ValueError(
                            f"Argument klasyfikatora {args[0]} wykracza poza zakres 0…{input_max}; "
                            "brak dowodu bezpieczeństwa rzutowania do uint8."
                        )
        if semantics == "exact-int" and op == "score":
            target_op = plan.ops[args[0]]
            if target_op[0] == "call" and proofs[target_op[1]]["mode"] == "exact_i32":
                raise ValueError(
                    "Semantyka exact-int nie obsługuje operacji score na wyjściu int32."
                )

    graph = _IntegerGraph(plan, tensors, info, proofs, semantics)
    graph.finish()
    used_inputs = {inp for node in graph.nodes for inp in node.input}
    for key in list(graph._replaced_keys):
        if key not in used_inputs:
            graph.params.pop(key, None)

    modes = sorted({p["mode"] for p in proofs.values()})
    cost_meta = {
        "modes": modes,
        "input_max": input_max,
        "semantics": semantics,
        "source_safetensors_sha256": sha256(raw).hexdigest(),
        "proofs": proofs,
    }
    model = make_model(
        make_graph(
            graph.nodes,
            "AIM frames integer",
            [port("input", T.UINT8, ["B", plan.width])],
            [
                port("output", T.UINT8, ["B", plan.output]),
                port("length", T.INT64, ["B"]),
                port("status", T.INT64, ["B"]),
            ],
            initializer=[from_array(a, key) for key, a in graph.params.items()],
        ),
        opset_imports=[make_opsetid("", 17)],
        ir_version=8,
    )
    for k, v in meta.items():
        model.metadata_props.add(key=k, value=v)
    model.metadata_props.add(
        key=COST_META_KEY,
        value=json.dumps(cost_meta, ensure_ascii=False, separators=(",", ":")),
    )
    if KEY in tensors:
        write_onnx_contract(model, tensors[KEY])
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString(), cost_meta


def _verify_exact_oracle(plan: Any, networks: dict[str, Any], rows: np.ndarray, int_ports: tuple[np.ndarray, ...]) -> tuple[bool, str | None]:
    """Ścisła weryfikacja w int64 — wyłącznie dla bezpośredniego planu emit label(model(wiersz))."""
    unsupported = (
        False,
        "Semantyka exact-int obsługuje wyłącznie bezpośredni plan "
        "emit label(model(wiersz)) bez dodatkowych reguł i slotów.",
    )
    if len(networks) != 1 or len(plan.slots) != 1:
        return unsupported
    if plan.ops[plan.failure] != ("false",):
        return unsupported
    code_ref, flag_ref = plan.slots[0]
    if plan.ops[flag_ref] != ("true",):
        return unsupported
    code_op = plan.ops[code_ref]
    if code_op[0] != "label":
        return unsupported
    call_op = plan.ops[code_op[1]]
    if call_op[0] != "call":
        return unsupported
    name = call_op[1]
    call_args = call_op[2:]
    if call_args and not (
        len(call_args) == 1 and plan.ops[call_args[0]] == ("vector", 0, plan.width)
    ):
        return unsupported

    layers = networks[name]
    x = rows.astype(np.int64)
    for i, (w, b) in enumerate(layers):
        if i:
            x = np.maximum(0, x)
        x = x @ w.astype(np.int64).T + b.astype(np.int64)
    expected = x.argmax(axis=1).astype(np.uint8)
    out, length, status = int_ports
    if not (np.array_equal(out[:, 0], expected) and np.all(length == 1) and np.all(status == 0)):
        bad = int(np.argmax((out[:, 0] != expected) | (length != 1) | (status != 0)))
        return False, f"Niezgodność z wyrocznią int64 w wierszu {bad} (model={name})."
    return True, None


def _compare_ports(name_a: str, a: tuple[np.ndarray, ...], name_b: str, b: tuple[np.ndarray, ...]) -> str | None:
    if len(a) != len(b):
        return f"Różna liczba portów {name_a} ({len(a)}) vs {name_b} ({len(b)})."
    for i, (xa, xb) in enumerate(zip(a, b, strict=True)):
        if xa.dtype != xb.dtype or not np.array_equal(xa, xb):
            return f"Rozbieżność portu {i} między {name_a} a {name_b}."
    return None


def measure_pair(
    safe_path: str | Path,
    orig_onnx_bytes: bytes,
    int_onnx_bytes: bytes,
    rows: np.ndarray,
    *,
    batches: tuple[int, ...] = (128, 2048),
    trials: int = 21,
    warmup: int = 3,
    seed: int = 707,
    check_parity: bool = True,
) -> dict[str, Any]:
    """Zmierz parę ONNX oryginalny vs całkowity na co najmniej dwóch rozmiarach partii."""
    clean_batches = tuple(dict.fromkeys(batches))
    if len(clean_batches) < 2 or any(type(b) is not int or b <= 0 for b in clean_batches):
        raise ValueError("Podaj co najmniej dwa różne dodatnie rozmiary partii.")
    if type(trials) is not int or trials < 1:
        raise ValueError("Liczba prób (trials) musi być dodatnia.")
    if not isinstance(rows, np.ndarray) or rows.dtype != np.uint8 or rows.ndim != 2 or len(rows) == 0:
        raise ValueError("Oczekiwano niepustej tablicy wejściowej uint8[N, W].")

    t0 = perf_counter_ns()
    safe = FrameProgram.open(safe_path)
    load_safe_ms = (perf_counter_ns() - t0) / 1e6

    t0 = perf_counter_ns()
    orig_session = ort_session(orig_onnx_bytes)
    load_orig_ms = (perf_counter_ns() - t0) / 1e6

    t0 = perf_counter_ns()
    int_session = ort_session(int_onnx_bytes)
    load_int_ms = (perf_counter_ns() - t0) / 1e6

    def bind(session: Any, data: np.ndarray, out_bufs: tuple[np.ndarray, ...]):
        io = session.io_binding()
        io.bind_cpu_input("input", data)
        for port_name, arr in zip(("output", "length", "status"), out_bufs, strict=True):
            io.bind_output(port_name, "cpu", 0, arr.dtype.type, arr.shape, arr.ctypes.data)
        return lambda: session.run_with_iobinding(io)

    out_dim = int(safe.spec["output"])
    measured: list[dict[str, Any]] = []
    for size in clean_batches:
        if size > safe.limit:
            raise ValueError(f"Rozmiar partii {size} przekracza limit modelu {safe.limit}.")
        rng = np.random.default_rng(seed + size)
        order = Random(seed + size)
        buf = np.empty((size, rows.shape[1]), dtype=np.uint8)
        out_orig = (
            np.empty((size, out_dim), dtype=np.uint8),
            np.empty((size,), dtype=np.int64),
            np.empty((size,), dtype=np.int64),
        )
        out_int = (
            np.empty((size, out_dim), dtype=np.uint8),
            np.empty((size,), dtype=np.int64),
            np.empty((size,), dtype=np.int64),
        )
        fn_orig = bind(orig_session, buf, out_orig)
        fn_int = bind(int_session, buf, out_int)
        timings: dict[str, list[int]] = {"orig": [], "int": []}
        names = ["orig", "int"]

        for step in range(-warmup, trials):
            start = int(rng.integers(0, len(rows)))
            idx = (start + np.arange(size)) % len(rows)
            buf[:] = rows[idx]
            order.shuffle(names)
            for key in names:
                if key == "orig":
                    for b_arr in out_orig:
                        b_arr.fill(255)
                    ts = perf_counter_ns()
                    fn_orig()
                    elapsed = perf_counter_ns() - ts
                else:
                    for b_arr in out_int:
                        b_arr.fill(255)
                    ts = perf_counter_ns()
                    fn_int()
                    elapsed = perf_counter_ns() - ts
                if step >= 0:
                    timings[key].append(elapsed)
            if check_parity:
                diff = _compare_ports("orig", out_orig, "int", out_int)
                if diff is not None:
                    raise ValueError(diff)

        orig_sorted = sorted(timings["orig"])
        int_sorted = sorted(timings["int"])
        p95_idx = ceil(0.95 * trials) - 1
        orig_p50 = median(orig_sorted) / 1000.0
        int_p50 = median(int_sorted) / 1000.0
        orig_p95 = orig_sorted[p95_idx] / 1000.0
        int_p95 = int_sorted[p95_idx] / 1000.0
        raw_sp50 = orig_p50 / int_p50 if int_p50 > 0 else float("inf")
        raw_sp95 = orig_p95 / int_p95 if int_p95 > 0 else float("inf")
        measured.append({
            "batch": size,
            "trials": trials,
            "orig_p50_us": round(orig_p50, 3),
            "orig_p95_us": round(orig_p95, 3),
            "int_p50_us": round(int_p50, 3),
            "int_p95_us": round(int_p95, 3),
            "speedup_p50": round(raw_sp50, 3),
            "speedup_p95": round(raw_sp95, 3),
            "_raw_speedup_p50": raw_sp50,
            "_raw_speedup_p95": raw_sp95,
        })

    return {
        "orig_bytes": len(orig_onnx_bytes),
        "int_bytes": len(int_onnx_bytes),
        "load_safetensors_ms": round(load_safe_ms, 3),
        "load_orig_onnx_ms": round(load_orig_ms, 3),
        "load_int_onnx_ms": round(load_int_ms, 3),
        "peak_process_bytes": _peak_process_bytes(),
        "batches": measured,
    }


def optimize_integer(
    safe_path: str | Path,
    orig_onnx_path: str | Path,
    *,
    batches: tuple[int, ...] = (128, 2048),
    trials: int = 21,
    warmup: int = 3,
    seed: int = 707,
    input_max: int = 255,
    semantics: str = "aim",
    min_speedup: float = 1.05,
    output: str | Path | None = None,
    rows: np.ndarray | None = None,
) -> dict[str, Any]:
    """Udowodnij zakresy, zweryfikuj zgodność, zmierz zysk i zdecyduj o wyborze ścieżki."""
    input_max = _check_input_max(input_max)
    semantics = _check_semantics(semantics)
    safe_file = Path(safe_path)
    orig_file = Path(orig_onnx_path)
    if not safe_file.is_file():
        raise ValueError(f"Nie znaleziono pliku SafeTensors: {safe_file}")
    if not orig_file.is_file():
        raise ValueError(f"Nie znaleziono pliku ONNX: {orig_file}")
    orig_bytes = orig_file.read_bytes()

    if output is not None and Path(output).exists():
        raise ValueError(f"Plik wynikowy już istnieje: {output}. Podaj nową nazwę.")

    clean_batches = tuple(dict.fromkeys(batches))
    if len(clean_batches) < 2 or any(type(b) is not int or b <= 0 for b in clean_batches):
        raise ValueError("Podaj co najmniej dwa różne dodatnie rozmiary partii.")

    t0 = perf_counter_ns()
    try:
        int_bytes, cost_meta = build_integer_onnx(safe_file, input_max=input_max, semantics=semantics)
    except ValueError as exc:
        return {
            "accepted": False,
            "selected": "original",
            "reason": str(exc),
            "input_max": input_max,
            "semantics": semantics,
            "orig_bytes": len(orig_bytes),
            "output": None,
            "batches": [],
        }
    build_ms = (perf_counter_ns() - t0) / 1e6

    safe_prog = FrameProgram.open(safe_file)
    width = safe_prog.width
    data = rows if rows is not None else _synthetic_samples(
        width, input_max=input_max, count=max(256, min(safe_prog.limit, 1024)), seed=seed
    )
    if not isinstance(data, np.ndarray) or data.dtype != np.uint8 or data.ndim != 2 or data.shape[1] != width:
        raise ValueError(f"Oczekiwano tablicy testowej uint8[N, {width}].")
    if data.size and int(data.max()) > input_max:
        raise ValueError(
            f"Dane wejściowe zawierają wartość {int(data.max())} przekraczającą warunek input_max={input_max}."
        )

    orig_session = ort_session(orig_bytes)
    int_session = ort_session(int_bytes)

    tensors = load_tensors(safe_file.read_bytes())
    plan, networks, _ = decode_plan(tensors)
    check_exact_int = semantics == "exact-int" and any(
        p["mode"] == "exact_i32" and not all(lr["fits_float32_exact"] for lr in p["layers"])
        for p in cost_meta["proofs"].values()
    )

    for start in range(0, len(data), safe_prog.limit):
        chunk = np.ascontiguousarray(data[start : start + safe_prog.limit], dtype=np.uint8)
        st_ports = safe_prog.run(chunk)
        orig_ports = tuple(orig_session.run(["output", "length", "status"], {"input": chunk}))
        int_ports = tuple(int_session.run(["output", "length", "status"], {"input": chunk}))
        if check_exact_int:
            # Niezależnie od trybu semantyki nowego grafu oba oryginały muszą zgadzać się ze sobą.
            orig_diff = _compare_ports("SafeTensors", st_ports, "ONNX oryg", orig_ports)
            if orig_diff is not None:
                return {
                    "accepted": False,
                    "selected": "original",
                    "reason": orig_diff,
                    "input_max": input_max,
                    "semantics": semantics,
                    "orig_bytes": len(orig_bytes),
                    "int_bytes": len(int_bytes),
                    "build_ms": round(build_ms, 3),
                    "output": None,
                    "batches": [],
                }
            ok_oracle, oracle_err = _verify_exact_oracle(plan, networks, chunk, int_ports)
            if not ok_oracle:
                return {
                    "accepted": False,
                    "selected": "original",
                    "reason": oracle_err,
                    "input_max": input_max,
                    "semantics": semantics,
                    "orig_bytes": len(orig_bytes),
                    "int_bytes": len(int_bytes),
                    "build_ms": round(build_ms, 3),
                    "output": None,
                    "batches": [],
                }
        else:
            for label_a, pa, label_b, pb in (
                ("SafeTensors", st_ports, "ONNX int", int_ports),
                ("ONNX oryg", orig_ports, "ONNX int", int_ports),
            ):
                diff = _compare_ports(label_a, pa, label_b, pb)
                if diff is not None:
                    return {
                        "accepted": False,
                        "selected": "original",
                        "reason": diff,
                        "input_max": input_max,
                        "semantics": semantics,
                        "orig_bytes": len(orig_bytes),
                        "int_bytes": len(int_bytes),
                        "build_ms": round(build_ms, 3),
                        "output": None,
                        "batches": [],
                    }

    perf = measure_pair(
        safe_file,
        orig_bytes,
        int_bytes,
        data,
        batches=clean_batches,
        trials=trials,
        warmup=warmup,
        seed=seed,
        check_parity=not check_exact_int,
    )

    modes = cost_meta["modes"]
    mode_label = modes[0] if len(modes) == 1 else ",".join(modes)
    p50_ok = all(row.get("_raw_speedup_p50", row["speedup_p50"]) >= min_speedup for row in perf["batches"])
    largest_batch = max(perf["batches"], key=lambda row: row["batch"])
    p95_ok = largest_batch.get("_raw_speedup_p95", largest_batch["speedup_p95"]) >= 1.0
    for row in perf["batches"]:
        row.pop("_raw_speedup_p50", None)
        row.pop("_raw_speedup_p95", None)
    accepted = bool(p50_ok and p95_ok)
    reason = None
    saved_path: str | None = None
    if not accepted:
        reason = (
            f"Nie osiągnięto progu przyspieszenia (min_speedup={min_speedup} dla p50 "
            "lub brak poprawy p95 na największej partii); zostawiono oryginał."
        )
    elif output is not None:
        saved_path = str(_write_new_atomic(Path(output), int_bytes))

    return {
        "accepted": accepted,
        "selected": "integer" if accepted else "original",
        "mode": mode_label,
        "reason": reason,
        "input_max": input_max,
        "semantics": semantics,
        "build_ms": round(build_ms, 3),
        "proofs": cost_meta["proofs"],
        "output": saved_path,
        **perf,
    }
