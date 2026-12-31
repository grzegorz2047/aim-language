"""Porównanie kolejnych działań net z oryginalnym grafem ONNX na CPU."""
from __future__ import annotations

from collections import ChainMap
from hashlib import sha256
from itertools import chain
from struct import pack

import numpy as np
import onnx
import onnxruntime as ort

from .branches import flat_nodes, flatten, has_if, subgraphs
from .build import _outline, standard_domain
from .memory import _raw


ATOL, RTOL = 1e-6, 1e-5
# Każda gałąź ma własne sesje z własną kopią wag. Mały plik mógłby inaczej zająć setki GB.
MAX_IFS, MAX_BRANCH_WEIGHTS = 256, 1 << 30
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
        if attr.type == onnx.AttributeProto.GRAPH:
            value = None  # Działania w gałęziach mają własne pozycje i są porównywane osobno.
        elif attr.type == onnx.AttributeProto.TENSOR:
            value = _tensor_key(value)
        elif attr.type == onnx.AttributeProto.FLOAT:
            value = pack("<f", value)  # Również +0.0 i -0.0 mają różne znaczniki.
        attrs[attr.name] = (attr.type, value)
    return attrs


def _connections(graph):
    """Numeruj wagi przy pierwszym użyciu, a wyniki według pozycji w grafie.

    Gałęzie If sięgają po nazwy z zewnątrz, choć nie ma ich w node.input. Przechodzimy więc w głąb,
    w kolejności flat_nodes. Źródłami wyniku If są warunek i wyniki obu gałęzi.
    """
    origins = {v.name: ("input", i) for i, v in enumerate(graph.input)}
    by_name = {v.name: v for v in graph.initializer}
    weights = []

    def origin(name, scope):
        if name not in scope:
            origins[name] = ("weight", len(weights))
            weights.append(by_name[name])
        return scope[name]

    args = []

    def visit(nodes, scope):
        for node in nodes:
            i = len(args)
            args.append(tuple(origin(name, scope) for name in node.input))
            if node.op_type == "If":
                for branch in subgraphs(node):
                    inner = ChainMap({}, scope)
                    visit(branch.node, inner)
                    args[i] += origin(branch.output[0].name, inner),
            for j, name in enumerate(node.output):
                scope[name] = ("layer", i, j)

    visit(graph.node, origins)
    return args, tuple(origin(v.name, origins) for v in graph.output), weights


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
    nodes_a, nodes_b = list(flat_nodes(a)), list(flat_nodes(b))
    for i in range(max(len(nodes_a), len(nodes_b))):
        reason = None
        if i >= len(nodes_a) or i >= len(nodes_b):
            reason = "layer_count"
        else:
            (place_a, x), (place_b, y) = nodes_a[i], nodes_b[i]
            if place_a != place_b:
                reason = "branch"
            elif (x.domain, x.op_type, x.overload) != (y.domain, y.op_type, y.overload):
                reason = "operator"
            elif _attributes(x) != _attributes(y):
                reason = "attributes"
            elif left[i] != right[i]:
                reason = "connections"
            elif not changed.isdisjoint(left[i]):
                reason = "weights"
        layers.append(reason is None)
        if reason and first is None:
            place = (nodes_a if i < len(nodes_a) else nodes_b)[i][0]
            first = dict(stage="layer", layer=i, reason=reason,
                         **({"branch": place[1]} if len(place) == 3 else {}))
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


def _fixed(graph):
    """Wagi i stałe głównego grafu. ORT traktuje je tak samo, więc graf pomocniczy też musi."""
    constants = {n.output[0]: n.attribute[0].t for n in graph.node if n.op_type == "Constant"}
    return {**{t.name: t for t in graph.initializer}, **constants}


def _captured(branch):
    """Nazwy spoza gałęzi w kolejności użycia."""
    made = {node.output[0] for node in branch.node}
    return dict.fromkeys(name for node in branch.node for name in node.input if name not in made)


def _check_cost(*models):
    """Odmów przed utworzeniem sesji, gdy kopie wag dla gałęzi zajęłyby zbyt dużo pamięci."""
    size = 0
    for model in models:
        sizes = {name: len(t.raw_data) or t.ByteSize() for name, t in _fixed(model.graph).items()}
        ifs = [node for node in model.graph.node if node.op_type == "If"]
        if len(ifs) > MAX_IFS:
            raise ValueError(f"Porównanie sieci obejmuje najwyżej {MAX_IFS} warunków if, a ta ma {len(ifs)}.")
        size += sum(sizes.get(name, 0) * min(2, len(branch.node))
                    for node in ifs for branch in subgraphs(node) for name in _captured(branch))
    if size > MAX_BRANCH_WEIGHTS:
        raise ValueError(f"Porównanie sieci z if wymaga osobnych kopii wag dla gałęzi, razem {-(-size >> 20)} MiB. "
                         f"Limit to {MAX_BRANCH_WEIGHTS >> 20} MiB.")


class _Conditional:
    """Wyniki wszystkich działań sieci z If, także z gałęzi, której sieć nie wybrała.

    Główne działania liczy kopia diagnostyczna z If. Każdą gałąź liczy osobny graf bez If, który
    dostaje wartości z tej kopii. If ma w kopii drugi wynik, znacznik wybranej gałęzi, bo obie
    gałęzie mogą dać te same liczby.
    """
    def __init__(self, model):
        model = standard_domain(model)
        try:
            flat = onnx.shape_inference.infer_shapes(flatten(_outline(model)[0])[0], strict_mode=True).graph
        except Exception as exc:
            raise ValueError(f"Nie można ustalić kształtów warstw ONNX: {exc}") from exc
        infos = {v.name: v for v in (*flat.input, *flat.value_info, *flat.output)}
        graph = model.graph
        self.input, self.output = graph.input[0].name, graph.output[0].name
        self.nodes = list(flat_nodes(graph))
        self.names = [node.output[0] for _, node in self.nodes]
        self.layouts = [_layout(infos[name]) for name in self.names]
        self.top = [node.output[0] for node in graph.node]
        weights = _fixed(graph)
        taken = {*infos, *weights, *self.names}
        copy = onnx.ModelProto()
        copy.CopyFrom(model)
        self.ifs, markers = [], []
        for i, node in enumerate(copy.graph.node):
            if node.op_type != "If":
                continue
            marker = f"{node.output[0]}__marker"
            while not taken.isdisjoint({marker, f"{marker}_then", f"{marker}_else"}):
                marker += "_"
            sides = {}
            for side, chosen, branch in zip(("then", "else"), (True, False), subgraphs(graph.node[i])):
                sides[side] = self._branch(model, branch, infos, weights)
                target = next(a.g for a in node.attribute if a.name == f"{side}_branch")
                value = onnx.numpy_helper.from_array(np.array(chosen))
                target.node.append(onnx.helper.make_node("Constant", [], [f"{marker}_{side}"], value=value))
                target.output.append(onnx.helper.make_tensor_value_info(
                    f"{marker}_{side}", onnx.TensorProto.BOOL, []))
            node.output.append(marker)
            markers.append(onnx.helper.make_tensor_value_info(marker, onnx.TensorProto.BOOL, []))
            compared = graph.node[i - 1]
            self.ifs.append((i, node.output[0], compared, sides))
        self.markers = [v.name for v in markers]
        # Zwykłe wyjście i znaczniki, z optymalizacją jak w normalnym użyciu.
        copy.graph.output.extend(markers)
        self.optimized = make_session(copy)
        copy.graph.ClearField("output")
        copy.graph.output.extend([*(infos[name] for name in self.top), *markers])
        self.session = make_session(copy, optimize=False)

    def _branch(self, model, branch, infos, weights):
        """Sesje z działaniami jednej gałęzi. Przechwycone wyniki stają się wejściami.

        Pierwsza zwraca wszystkie działania, druga sam wynik, tak jak prawdziwa gałąź. Dodatkowe
        wyjścia potrafią zmienić zaokrąglenia, bo ORT liczy f16 przez f32 i usuwa zbędne rzutowania.
        """
        used = _captured(branch)
        feeds = [name for name in used if name not in weights]
        names = [node.output[0] for node in branch.node]
        result = onnx.ModelProto(ir_version=model.ir_version, opset_import=model.opset_import)
        result.graph.name = "branch"
        result.graph.node.extend(branch.node)
        result.graph.input.extend(infos[name] for name in feeds)
        for name in used:
            if name in weights:
                result.graph.initializer.add().CopyFrom(weights[name])
                result.graph.initializer[-1].name = name  # Constant ma nazwę wyniku, a nie tensora.
        result.graph.output.extend(infos[name] for name in names)
        every = make_session(result, optimize=False)
        output = branch.output[0].name
        if len(names) == 1:
            return every, every, feeds, names, output
        result.graph.ClearField("output")
        result.graph.output.append(infos[output])
        return every, make_session(result, optimize=False), feeds, names, output

    def run(self, x, index, check):
        """Zwróć wartości wszystkich działań, wybrane gałęzie i te same wybory po optymalizacji.

        Wartość None oznacza, że działania gałęzi spoza ścieżki nie dało się policzyć.
        check kończy pracę, gdy warunek porównuje NaN. Zwykłe wykonanie wybrałoby wtedy else.
        """
        feed = {self.input: x}
        found = _run(self.session, [*self.top, *self.markers], feed, index)
        values = dict(zip(self.top, found))
        markers = [bool(m) for m in found[len(self.top):]]
        outer = {**values, self.input: x}
        for (i, name, compared, sides), marker in zip(self.ifs, markers):
            for operand in compared.input if check else ():
                value = outer.get(operand)  # Wagi są już sprawdzone i skończone.
                if value is not None and value.dtype.kind == "f" and np.isnan(value).any():
                    raise ValueError(f"NaN w operandzie {operand!r} warunku if w próbie {index}. "
                                     "Zwykłe wykonanie wybrałoby else.")
            if values[compared.output[0]].size != 1 or bool(values[compared.output[0]].item()) != marker:
                raise ValueError(f"Wybrana gałąź {name!r} nie zgadza się z warunkiem w próbie {index}.")
            for side, (session, alone, feeds, names, result) in sides.items():
                chosen = marker == (side == "then")
                captured = {key: outer[key] for key in feeds}
                try:
                    inner = _run(session, names, captured, index)
                except ValueError:
                    if chosen:
                        raise
                    inner = [None] * len(names)
                values.update(zip(names, inner))
                if chosen and _raw(_run(alone, [result], captured, index)[0]) != _raw(values[name]):
                    raise ValueError(f"Osobno policzona gałąź {side} nie odtwarza wyniku {name!r} "
                                     f"w próbie {index}.")
        final, *after = _run(self.optimized, [self.output, *self.markers], feed, index)
        return [values[name] for name in self.names], markers, [bool(m) for m in after], final


def _check_reference(value, name, index):
    if value.dtype.kind == "f" and not np.isfinite(value).all():
        raise ValueError(f"NaN lub nieskończoność we wzorcu {name!r} w próbie {index}.")


def _record(stats, expected, actual, layout, index, forced=False):
    if (expected.shape, expected.dtype) != layout or (actual.shape, actual.dtype) != layout:
        raise ValueError(f"Niezgodny kształt lub typ {stats['reference']!r} w próbie {index}.")
    if not forced:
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

    def plain(array):
        value = array.flat[offset].item()
        if array.dtype.kind == "f" and not np.isfinite(value):
            value = "NaN" if np.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        return value

    return dict(index=index, source="user" if user else "generated",
                source_index=index if user else index - user_count,
                input_sha256=sha256(x.tobytes()).hexdigest(),
                stage="layer" if layer is not None else "final", layer=layer,
                position=position, reference=plain(expected),
                candidate=plain(actual))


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


def _undefined(value):
    return value is None or value.dtype.kind == "f" and not np.isfinite(value).all()


def _paired_if(original, candidate, cases, auto, xinfo, yinfo):
    """Jak _paired, ale z warunkiem, obiema gałęziami i licznikiem prób w każdej z nich.

    Gałąź spoza ścieżki liczymy na siłę. Może wtedy dzielić przez zero lub wyjść poza zakres.
    To nie jest błąd sieci, więc taki przypadek ma osobny licznik, a wyniki obu modeli i tak
    muszą być takie same.
    """
    a, b = original.graph, candidate.graph
    user_count = 0 if cases is None else len(cases)
    _check_cost(standard_domain(original), standard_domain(candidate))
    left, right = _Conditional(original), _Conditional(candidate)
    comparable = ([place for place, _ in left.nodes] == [place for place, _ in right.nodes]
                  and left.layouts == right.layouts)
    layers = []
    for i, ((place, node), ln, layout) in enumerate(zip(left.nodes, left.names, left.layouts)):
        extra = {"branch": place[1], "forced_undefined": 0} if len(place) == 3 else {}
        layers.append(dict(_stats(ln, right.names[i] if comparable else None, layout), layer=i,
                           op=node.op_type, **extra))
    position = {place: i for i, (place, _) in enumerate(left.nodes)}
    order = [i for i, *_ in left.ifs]
    conditions = [{"layer": position[i,], "output": name, "then": 0, "else": 0, "choice_differs": 0,
                   "forced_undefined": 0} for i, name, *_ in left.ifs]
    reference, program = make_session(original), make_session(candidate)
    final = _stats(a.output[0].name, b.output[0].name, yinfo)
    classes = _is_classifier(yinfo)
    class_mismatches = total = 0
    first = initial = None
    constant = True
    for index, x in _inputs(cases, auto, xinfo):
        before, markers, optimized, marked = left.run(x, index, True)
        after, _, other_optimized, other_marked = right.run(x, index, False)
        chosen = dict(zip(order, markers))
        skipped = set()
        for i, ((place, _), u, v) in enumerate(zip(left.nodes, before, after if comparable else before)):
            forced = len(place) == 3 and chosen[place[0]] != (place[1] == "then")
            if forced and _undefined(u):
                layers[i]["forced_undefined"] += 1
                skipped.add(place[0])
            if u is None or v is None:
                if (u is None) != (v is None):
                    layers[i].update(exact=False, within_tolerance=False)
                    layers[i]["mismatches"] += 1
                    layers[i]["outside_tolerance"] += 1
                    first = first or dict(
                        index=index, source="user" if index < user_count else "generated",
                        source_index=index if index < user_count else index - user_count,
                        input_sha256=sha256(x.tobytes()).hexdigest(), stage="layer", layer=i, branch=place[1],
                        position=None, reference="error" if u is None else "value",
                        candidate="error" if v is None else "value")
            elif not _record(layers[i], u, v, left.layouts[i], index, forced) and first is None:
                first = _difference(u, v, x, index, user_count, i)
                if len(place) == 3:
                    first["branch"] = place[1]
        for entry, i, plain, quick in zip(conditions, order, markers, optimized):
            entry["forced_undefined"] += i in skipped
            if plain == quick:
                entry["then" if plain else "else"] += 1
            else:
                entry["choice_differs"] += 1
        u, = _run(reference, None, {a.input[0].name: x}, index)
        v, = _run(program, None, {b.input[0].name: x}, index)
        # Znacznik nie może zmienić obliczeń, inaczej mówiłby o innym grafie niż badany.
        if _raw(u) != _raw(marked) or _raw(v) != _raw(other_marked):
            raise ValueError(f"Kopia ze znacznikiem gałęzi daje inny wynik niż sieć w próbie {index}.")
        same = _record(final, u, v, yinfo, index)
        if same and comparable and optimized != other_optimized:
            # Liczby są te same, ale z innej gałęzi.
            first = first or dict(index=index, stage="choice", layer=None, position=None,
                                  reference=optimized, candidate=other_optimized)
        elif not same:
            first = first or _difference(u, v, x, index, user_count, None)
            if classes and (not np.isfinite(v).all() or u.argmax() != v.argmax()):
                class_mismatches += 1
        if initial is None:
            initial = u.copy()
        elif constant and not np.array_equal(initial, u):
            constant = False
        total += 1
    for entry in conditions:
        entry["complete"] = entry["then"] > 0 and entry["else"] > 0
    return (layers if comparable else [], final, first, constant, class_mismatches, total), conditions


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
    extra = {}
    if has_if(a) or has_if(b):
        result, conditions = _paired_if(*args)
        # Zero prób w gałęzi oznacza, że jej zwykłego wykonania nikt nie zobaczył.
        extra = dict(conditions=conditions, branches_complete=all(c["complete"] for c in conditions))
    else:
        result = _identical(*args) or _paired(*args)
    layers, final, first, constant, class_mismatches, total = result
    classes = _is_classifier(yinfo)
    return dict(exact=first is None, within_tolerance=all(
                    s["within_tolerance"] for s in [*layers, final]),
                atol=ATOL, rtol=RTOL, constant_reference=constant, first_mismatch=first,
                layers=layers, layers_compared=bool(layers), final=final, cases=total,
                user_cases=user_count, generated_cases=total - user_count, seed=SEED if auto else None,
                classes_checked=classes, class_mismatches=class_mismatches if classes else None,
                runtime=dict(ort=ort.__version__, provider="CPUExecutionProvider", threads=1,
                             layers="disabled", final="all"), **extra)
