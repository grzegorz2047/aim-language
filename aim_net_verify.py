"""Porównanie kolejnych działań net z oryginalnym grafem ONNX na CPU."""
from __future__ import annotations

from hashlib import sha256
from itertools import chain

import numpy as np
import onnx
import onnxruntime as ort


ATOL, RTOL = 1e-6, 1e-5
SEED = 230


def make_session(model: onnx.ModelProto, *, optimize: bool = True) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize
                                        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    try:
        return ort.InferenceSession(model.SerializeToString(), options,
                                    providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(f"Nie można uruchomić grafu w ONNX Runtime: {exc}") from exc


def _probes(shape, dtype):
    """Stała kolejność. Generujemy po jednym wejściu niezależnie od wielkości tensora."""
    rng = np.random.default_rng(SEED)
    low, high = (0, 1) if dtype.kind == "b" else (0, 255)
    if dtype.kind in "if":
        low = -1
    if dtype == np.int8:
        high = 127
    for value in (0, 1, low, min(16, high), high):
        yield np.full(shape, value, dtype=dtype)
    stripe = np.zeros(shape, dtype=dtype)
    stripe.flat[::2] = high
    stripe.flat[1::2] = low
    yield stripe
    for _ in range(4):
        yield rng.integers(0, min(16, high) + 1, shape, dtype=np.int16).astype(dtype)
    for _ in range(3):
        yield rng.integers(low, high + 1, shape, dtype=np.int16).astype(dtype)
    for _ in range(3):
        if dtype.kind == "f":
            yield rng.uniform(-1, 1, shape).astype(dtype)
        else:
            yield rng.integers(low * 16, min(16, high) + 1, shape, dtype=np.int16).astype(dtype)


def _layout(info):
    tensor = info.type.tensor_type
    shape = tuple(dim.dim_value for dim in tensor.shape.dim)
    if not tensor.HasField("shape") or any(d <= 0 for d in shape):
        raise ValueError(f"Potrzebny stały kształt tensora {info.name!r}.")
    dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type))
    if dtype.kind not in "biuf":
        raise ValueError(f"Nieobsługiwany typ {dtype} tensora {info.name!r}.")
    return shape, dtype


def _trace(model):
    # infer_shapes zwraca kopię. Wzorzec musi pozostać bez zmian dla zwykłej sesji.
    try:
        traced = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    except Exception as exc:
        raise ValueError(f"Nie można ustalić kształtów warstw ONNX: {exc}") from exc
    graph = traced.graph
    infos = {v.name: v for v in [*graph.value_info, *graph.output]}
    names = []
    for node in graph.node:
        if len(node.output) != 1 or node.output[0] not in infos:
            raise ValueError(f"Potrzebny pojedynczy wynik o znanym typie dla {node.op_type}.")
        names.append(node.output[0])
    outputs = [infos[name] for name in names]
    del graph.output[:]
    graph.output.extend(outputs)
    return make_session(traced, optimize=False), names, [_layout(v) for v in outputs]


def _run(session, names, feed, index):
    try:
        return session.run(names, feed)
    except Exception as exc:
        raise ValueError(f"Błąd ONNX Runtime dla próby {index}: {exc}") from exc


def _stats(name, candidate, layout):
    shape, dtype = layout
    return dict(reference=name, candidate=candidate, shape=list(shape), dtype=dtype.name,
                exact=True, within_tolerance=True, mismatches=0, outside_tolerance=0)


def _record(stats, expected, actual, layout, index):
    if (expected.shape, expected.dtype) != layout or (actual.shape, actual.dtype) != layout:
        raise ValueError(f"Niezgodny kształt lub typ {stats['reference']!r} w próbie {index}.")
    floating = expected.dtype.kind == "f"
    if floating and (not np.isfinite(expected).all() or not np.isfinite(actual).all()):
        raise ValueError(f"NaN lub nieskończoność w {stats['reference']!r} w próbie {index}.")
    if expected.tobytes() == actual.tobytes():
        return True
    stats["exact"] = False
    stats["mismatches"] += 1
    # Wynik wzorcowy jest drugim argumentem isclose. Każda liczba ma własny próg.
    with np.errstate(over="ignore"):
        close = floating and np.isclose(actual.astype(np.float64), expected.astype(np.float64),
                                        rtol=RTOL, atol=ATOL).all()
    if not close:
        stats["within_tolerance"] = False
        stats["outside_tolerance"] += 1
    return False


def _difference(expected, actual, x, index, user_count, layer):
    # Porównanie całych elementów bajt po bajcie wykrywa również zmianę znaku zera.
    raw = np.dtype((np.void, expected.dtype.itemsize))
    different = expected.reshape(-1).view(raw) != actual.reshape(-1).view(raw)
    offset = int(different.argmax())
    position = [int(i) for i in np.unravel_index(offset, expected.shape)]
    user = index < user_count
    return dict(index=index, source="user" if user else "generated",
                source_index=index if user else index - user_count,
                input_sha256=sha256(x.tobytes()).hexdigest(),
                stage="layer" if layer is not None else "final", layer=layer,
                position=position, reference=expected.flat[offset].item(),
                candidate=actual.flat[offset].item())


def compare(original: onnx.ModelProto, candidate: onnx.ModelProto,
            cases: np.ndarray | None = None) -> dict:
    """Porównaj zwalidowane grafy. Indeksy od zera, najpierw dane użytkownika.

    Warstwy liczymy bez optymalizacji, wynik końcowy w osobnych, zwykłych sesjach.
    Zgodność dotyczy tylko zbadanych przypadków. Stały wzorzec nie rozstrzyga próby.
    """
    a, b = original.graph, candidate.graph
    if any(len(g.input) != 1 or len(g.output) != 1 for g in (a, b)):
        raise ValueError("Porównanie wymaga jednego wejścia i jednego wyjścia.")
    if not a.node or len(a.node) != len(b.node):
        raise ValueError("Potrzebna jednakowa, niezerowa liczba warstw.")
    xinfo, yinfo = _layout(a.input[0]), _layout(a.output[0])
    if xinfo != _layout(b.input[0]) or yinfo != _layout(b.output[0]):
        raise ValueError("Niezgodny kształt lub typ wejścia albo wyjścia.")
    shape, dtype = xinfo
    if cases is not None and (not isinstance(cases, np.ndarray) or cases.dtype != dtype
                              or cases.ndim != len(shape) + 1 or cases.shape[1:] != shape
                              or not len(cases)):
        raise ValueError(f"Podaj niepustą tablicę typu {dtype} o kształcie (N, *{shape}).")
    user_count = 0 if cases is None else len(cases)
    user = (cases[i:i + 1].reshape(shape) for i in range(user_count))
    left, left_names, layouts = _trace(original)
    right, right_names, other_layouts = _trace(candidate)
    if layouts != other_layouts:
        raise ValueError("Niezgodny kształt lub typ warstwy po konwersji.")
    reference, program = make_session(original), make_session(candidate)
    layers = [dict(_stats(ln, rn, data), layer=i, op=a.node[i].op_type)
              for i, (ln, rn, data) in enumerate(zip(left_names, right_names, layouts))]
    final = _stats(a.output[0].name, b.output[0].name, yinfo)
    classes = sum(d > 1 for d in yinfo[0]) == 1
    class_mismatches = total = 0
    first = initial = None
    constant = True
    for index, x in enumerate(chain(user, _probes(shape, dtype))):
        if dtype.kind == "f" and not np.isfinite(x).all():
            raise ValueError(f"NaN lub nieskończoność na wejściu w próbie {index}.")
        f1, f2 = {a.input[0].name: x}, {b.input[0].name: x}
        before = _run(left, left_names, f1, index)
        after = _run(right, right_names, f2, index)
        for i, (u, v) in enumerate(zip(before, after, strict=True)):
            if not _record(layers[i], u, v, layouts[i], index) and first is None:
                first = _difference(u, v, x, index, user_count, i)
        u, = _run(reference, None, f1, index)
        v, = _run(program, None, f2, index)
        same = _record(final, u, v, yinfo, index)
        if not same:
            if first is None:
                first = _difference(u, v, x, index, user_count, None)
            if classes and u.argmax() != v.argmax():
                class_mismatches += 1
        if initial is None:
            initial = u.copy()
        elif constant and not np.array_equal(initial, u):
            constant = False
        total += 1

    return dict(exact=first is None, within_tolerance=all(
                    s["within_tolerance"] for s in [*layers, final]),
                atol=ATOL, rtol=RTOL, constant_reference=constant, first_mismatch=first,
                layers=layers, final=final, cases=total, user_cases=user_count,
                generated_cases=total - user_count, seed=SEED,
                classes_checked=classes, class_mismatches=class_mismatches,
                runtime=dict(ort=ort.__version__, provider="CPUExecutionProvider", threads=1,
                             layers="disabled", final="all"))
