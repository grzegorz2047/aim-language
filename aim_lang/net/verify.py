"""Porównanie kolejnych działań net z oryginalnym grafem ONNX na CPU."""
from __future__ import annotations

from hashlib import sha256
from itertools import chain
from struct import pack

import numpy as np
import onnx
import onnxruntime as ort

from .build import _outline, standard_domain
from .memory import _raw


ATOL, RTOL = 1e-6, 1e-5
SEED = 230


def make_session(model: onnx.ModelProto | bytes, *, optimize: bool = True) -> ort.InferenceSession:
    options = ort.SessionOptions()
    # Przechwycone błędy trafią do CLI. Natywny logger może wypisać surowe nazwy z pliku.
    options.log_severity_level = 4
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize
                                        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    try:
        data = model if isinstance(model, bytes) else model.SerializeToString()
        return ort.InferenceSession(data, options,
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


def _tensor_key(tensor):
    # ONNX dopuszcza zarówno surowy bufor, jak i pola liczbowe protobuf.
    # Sprowadzamy je do tych samych bajtów, bez zaokrąglania ani tolerancji.
    if tensor.external_data or tensor.data_location != onnx.TensorProto.DEFAULT:
        raise ValueError("Przed porównaniem struktury trzeba wczytać zewnętrzne wagi.")
    return tensor.data_type, tuple(tensor.dims), _raw(onnx.numpy_helper.to_array(tensor))


def _attributes(node):
    attrs = {}
    for attr in node.attribute:
        value = onnx.helper.get_attribute_value(attr)
        if attr.type == onnx.AttributeProto.TENSOR:
            value = _tensor_key(value)
        elif attr.type == onnx.AttributeProto.FLOAT:
            value = pack("<f", value)  # Również +0.0 i -0.0 mają różne znaczniki.
        attrs[attr.name] = (attr.type, value)
    return attrs


def _connections(graph):
    """Numeruj wagi przy pierwszym użyciu, a wyniki według pozycji w grafie."""
    origins = {v.name: ("input", i) for i, v in enumerate(graph.input)}
    by_name = {v.name: v for v in graph.initializer}
    weights = []

    def origin(name):
        if name not in origins:
            origins[name] = ("weight", len(weights))
            weights.append(by_name[name])
        return origins[name]

    args = []
    for i, node in enumerate(graph.node):
        args.append(tuple(map(origin, node.input)))
        for j, name in enumerate(node.output):
            origins[name] = ("layer", i, j)
    return args, tuple(origin(v.name) for v in graph.output), weights


def structure(original: onnx.ModelProto, candidate: onnx.ModelProto) -> dict:
    """Sprawdź strukturę dwóch zwalidowanych grafów niezależnie od próbek.

    Warstwa jest zgodna lokalnie, gdy ma tę samą instrukcję, atrybuty, źródła
    argumentów i bajty używanych wag. Numery warstw zaczynają się od zera.
    """
    def version(model):
        return model.ir_version, sorted((v.domain, v.version) for v in model.opset_import)

    original, candidate = standard_domain(original), standard_domain(candidate)
    a, b = original.graph, candidate.graph
    first = None
    if version(original) != version(candidate):
        first = dict(stage="model", layer=None, reason="version")
    elif list(map(_layout, a.input)) != list(map(_layout, b.input)):
        first = dict(stage="model", layer=None, reason="input")

    left, out_a, weights_a = _connections(a)
    right, out_b, weights_b = _connections(b)
    # Jedno porównanie na parę, także dla wag współdzielonych przez wiele warstw.
    changed = {("weight", i) for i, (x, y) in enumerate(zip(weights_a, weights_b))
               if _tensor_key(x) != _tensor_key(y)}
    layers = []
    for i in range(max(len(a.node), len(b.node))):
        reason = None
        if i >= len(a.node) or i >= len(b.node):
            reason = "layer_count"
        else:
            x, y = a.node[i], b.node[i]
            if (x.domain, x.op_type, x.overload) != (y.domain, y.op_type, y.overload):
                reason = "operator"
            elif _attributes(x) != _attributes(y):
                reason = "attributes"
            elif left[i] != right[i]:
                reason = "connections"
            elif not changed.isdisjoint(left[i]):
                reason = "weights"
        layers.append(reason is None)
        if reason and first is None:
            first = dict(stage="layer", layer=i, reason=reason)
    if first is None and (out_a != out_b or not changed.isdisjoint(out_a)
                          or list(map(_layout, a.output)) != list(map(_layout, b.output))):
        first = dict(stage="final", layer=None, reason="output")
    return dict(exact=first is None, first_mismatch=first, layers=layers)


def _layer_outputs(model):
    """Opisy wyników wszystkich warstw. Kształty nie zależą od danych dużych wag."""
    try:
        traced = onnx.shape_inference.infer_shapes(_outline(model)[0], strict_mode=True)
    except Exception as exc:
        raise ValueError(f"Nie można ustalić kształtów warstw ONNX: {exc}") from exc
    graph = traced.graph
    infos = {v.name: v for v in [*graph.value_info, *graph.output]}
    names = []
    for node in graph.node:
        if len(node.output) != 1 or node.output[0] not in infos:
            raise ValueError(f"Potrzebny pojedynczy wynik o znanym typie dla {node.op_type}.")
        names.append(node.output[0])
    return [infos[name] for name in names]


def _trace(model):
    model = standard_domain(model)
    outputs = _layer_outputs(model)
    graph, saved = model.graph, onnx.GraphProto()
    saved.output.extend(graph.output)
    # Wzorzec musi pozostać bez zmian dla zwykłej sesji. Podmieniamy wyjścia tylko na czas zapisu.
    try:
        graph.ClearField("output")
        graph.output.extend(outputs)
        data = model.SerializeToString()
    finally:
        graph.ClearField("output")
        graph.output.extend(saved.output)
    return make_session(data, optimize=False), [v.name for v in outputs], [_layout(v) for v in outputs]


def _run(session, names, feed, index):
    try:
        return session.run(names, feed)
    except Exception as exc:
        raise ValueError(f"Błąd ONNX Runtime dla próby {index}: {exc}") from exc


def _stats(name, candidate, layout):
    shape, dtype = layout
    return dict(reference=name, candidate=candidate, shape=list(shape), dtype=dtype.name,
                exact=True, within_tolerance=True, mismatches=0, outside_tolerance=0)


def _check_reference(value, name, index):
    if value.dtype.kind == "f" and not np.isfinite(value).all():
        raise ValueError(f"NaN lub nieskończoność we wzorcu {name!r} w próbie {index}.")


def _record(stats, expected, actual, layout, index):
    if (expected.shape, expected.dtype) != layout or (actual.shape, actual.dtype) != layout:
        raise ValueError(f"Niezgodny kształt lub typ {stats['reference']!r} w próbie {index}.")
    _check_reference(expected, stats["reference"], index)
    if expected.tobytes() == actual.tobytes():
        return True
    stats["exact"] = False
    stats["mismatches"] += 1
    # Wynik wzorcowy jest drugim argumentem isclose. Każda liczba ma własny próg.
    with np.errstate(over="ignore"):
        close = expected.dtype.kind == "f" and np.isfinite(actual).all() and np.isclose(
            actual.astype(np.float64), expected.astype(np.float64), rtol=RTOL, atol=ATOL).all()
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
    value = actual.flat[offset].item()
    if actual.dtype.kind == "f" and not np.isfinite(value):
        value = "NaN" if np.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return dict(index=index, source="user" if user else "generated",
                source_index=index if user else index - user_count,
                input_sha256=sha256(x.tobytes()).hexdigest(),
                stage="layer" if layer is not None else "final", layer=layer,
                position=position, reference=expected.flat[offset].item(),
                candidate=value)


def _inputs(cases, auto, info):
    """Kolejne próby. Każde wywołanie daje te same wejścia w tej samej kolejności."""
    shape, dtype = info
    user = () if cases is None else (cases[i:i + 1].reshape(shape) for i in range(len(cases)))
    for index, x in enumerate(chain(user, _probes(shape, dtype) if auto else ())):
        if dtype.kind == "f" and not np.isfinite(x).all():
            raise ValueError(f"NaN lub nieskończoność na wejściu w próbie {index}.")
        yield index, x


def _is_classifier(info):
    return sum(d > 1 for d in info[0]) == 1


def _identical(original, candidate, cases, auto, xinfo, yinfo):
    """Potwierdź zgodność co do bitu wszystkich warstw i wyniku albo zwróć None.

    Naraz działa jedna sesja, więc w pamięci nie ma czterech kopii wag. Wyniki obu modeli
    porównujemy przez typ, wymiary i SHA-256. None nie rozstrzyga niczego. Różnicę lub błąd
    opisuje wtedy _paired.
    """
    def digest(model, session, names, layouts):
        checksum, first, constant, total = sha256(), None, True, 0
        for index, x in _inputs(cases, auto, xinfo):
            values = _run(session, names, {model.graph.input[0].name: x}, index)
            for value, layout in zip(values, layouts, strict=True):
                if (value.shape, value.dtype) != layout:
                    raise ValueError("Niezgodny kształt lub typ wyniku.")
                _check_reference(value, "", index)
                checksum.update(_raw(value))
            if first is None:
                first = values[-1].copy()
            constant = constant and np.array_equal(first, values[-1])
            total += 1
        return checksum.digest(), constant, total

    if len(original.graph.node) != len(candidate.graph.node):
        return None
    try:
        found = []
        for model in (original, candidate):
            session, names, layouts = _trace(model)
            found.append((names, layouts, digest(model, session, names, layouts)[0]))
            del session
        (left, layouts, a), (right, other, b) = found
        if layouts != other or a != b:
            return None
        result = digest(original, make_session(original), None, [yinfo])
        if digest(candidate, make_session(candidate), None, [yinfo])[0] != result[0]:
            return None
    except ValueError:
        return None
    layers = [dict(_stats(*names, layout), layer=i, op=original.graph.node[i].op_type)
              for i, (*names, layout) in enumerate(zip(left, right, layouts))]
    final = _stats(original.graph.output[0].name, candidate.graph.output[0].name, yinfo)
    return layers, final, None, result[1], 0, result[2]


def _paired(original, candidate, cases, auto, xinfo, yinfo):
    """Porównaj wyniki parami, żeby wskazać pierwszą różnicę. Wszystkie sesje działają naraz."""
    a, b = original.graph, candidate.graph
    user_count = 0 if cases is None else len(cases)
    left, left_names, layouts = _trace(original)
    layers = []
    if len(a.node) == len(b.node):
        right, right_names, other_layouts = _trace(candidate)
        if layouts == other_layouts:
            layers = [dict(_stats(ln, rn, data), layer=i, op=a.node[i].op_type)
                      for i, (ln, rn, data) in enumerate(zip(left_names, right_names, layouts))]
    reference, program = make_session(original), make_session(candidate)
    final = _stats(a.output[0].name, b.output[0].name, yinfo)
    classes = _is_classifier(yinfo)
    class_mismatches = total = 0
    first = initial = None
    constant = True
    for index, x in _inputs(cases, auto, xinfo):
        f1, f2 = {a.input[0].name: x}, {b.input[0].name: x}
        before = _run(left, left_names, f1, index)
        if layers:
            after = _run(right, right_names, f2, index)
            for i, (u, v) in enumerate(zip(before, after, strict=True)):
                if not _record(layers[i], u, v, layouts[i], index) and first is None:
                    first = _difference(u, v, x, index, user_count, i)
        else:
            for name, value in zip(left_names, before, strict=True):
                _check_reference(value, name, index)
        u, = _run(reference, None, f1, index)
        v, = _run(program, None, f2, index)
        same = _record(final, u, v, yinfo, index)
        if not same:
            if first is None:
                first = _difference(u, v, x, index, user_count, None)
            if classes and (not np.isfinite(v).all() or u.argmax() != v.argmax()):
                class_mismatches += 1
        if initial is None:
            initial = u.copy()
        elif constant and not np.array_equal(initial, u):
            constant = False
        total += 1
    return layers, final, first, constant, class_mismatches, total


def compare(original: onnx.ModelProto, candidate: onnx.ModelProto,
            cases: np.ndarray | None = None, *, auto: bool = True) -> dict:
    """Porównaj zwalidowane grafy. Indeksy od zera, najpierw dane użytkownika.

    Warstwy liczymy bez optymalizacji, wynik końcowy w osobnych, zwykłych sesjach.
    Gdy nie da się zestawić warstw parami, porównujemy wyłącznie wyniki końcowe.
    Opcja auto=False ogranicza sprawdzenie do dostarczonych danych.
    Zgodność dotyczy tylko zbadanych przypadków. Stały wzorzec nie rozstrzyga próby.
    """
    a, b = original.graph, candidate.graph
    if any(len(g.input) != 1 or len(g.output) != 1 for g in (a, b)):
        raise ValueError("Porównanie wymaga jednego wejścia i jednego wyjścia.")
    if cases is None and not auto:
        raise ValueError("Bez prób automatycznych trzeba podać dane do porównania.")
    xinfo, yinfo = _layout(a.input[0]), _layout(a.output[0])
    if xinfo != _layout(b.input[0]) or yinfo != _layout(b.output[0]):
        raise ValueError("Niezgodny kształt lub typ wejścia albo wyjścia.")
    shape, dtype = xinfo
    if cases is not None and (not isinstance(cases, np.ndarray) or cases.dtype != dtype
                              or cases.ndim != len(shape) + 1 or cases.shape[1:] != shape
                              or not len(cases)):
        raise ValueError(f"Podaj niepustą tablicę typu {dtype} o kształcie (N, *{shape}).")
    user_count = 0 if cases is None else len(cases)
    args = original, candidate, cases, auto, xinfo, yinfo
    layers, final, first, constant, class_mismatches, total = _identical(*args) or _paired(*args)
    classes = _is_classifier(yinfo)
    return dict(exact=first is None, within_tolerance=all(
                    s["within_tolerance"] for s in [*layers, final]),
                atol=ATOL, rtol=RTOL, constant_reference=constant, first_mismatch=first,
                layers=layers, layers_compared=bool(layers), final=final, cases=total,
                user_cases=user_count, generated_cases=total - user_count, seed=SEED if auto else None,
                classes_checked=classes, class_mismatches=class_mismatches if classes else None,
                runtime=dict(ort=ort.__version__, provider="CPUExecutionProvider", threads=1,
                             layers="disabled", final="all"))
