"""Porównanie kolejnych działań net z oryginalnym grafem ONNX na CPU."""
from __future__ import annotations

from collections import ChainMap
from hashlib import sha256
from itertools import chain, islice
from math import prod
from pathlib import Path
from struct import pack
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort

from .branches import flat_nodes, flatten, has_if, subgraphs
from .build import _outline, standard_domain
from .memory import _raw


ATOL, RTOL = 1e-6, 1e-5
# Gałąź liczy osobna sesja z własną kopią wag. Naraz istnieje jedna, więc o pamięci decyduje
# największa gałąź, a o czasie suma po wszystkich. Bez drugiego limitu mały plik z wagą wspólną
# dla setek warunków liczyłby się godzinami. Utworzenie najmniejszej sesji liczymy jak 1 MiB.
MAX_BRANCH_WEIGHTS, MAX_BRANCH_WORK, SESSION_WORK = 1 << 30, 64 << 30, 1 << 20
# Wyniki prób czekają na porównanie w pamięci. Każda porcja prób tworzy wszystkie sesje od nowa,
# a to potrafi trwać dłużej niż same próby. Dlatego porcja ma co najmniej 16 prób, o ile mieszczą
# się w MAX_BATCH. ARRAY to narzut Pythona na jedną tablicę.
MIN_BATCH, MAX_BATCH, ARRAY = 32 << 20, 256 << 20, 512
SEED, GENERATED = 230, 16


def make_session(model: onnx.ModelProto | bytes | Path, *, optimize: bool = True, save=None) -> ort.InferenceSession:
    """save to plik w istniejącym katalogu, w którym ONNX Runtime zapisze sieć po optymalizacji."""
    options = ort.SessionOptions()
    # Przechwycone błędy trafią do CLI. Natywny logger może wypisać surowe nazwy z pliku.
    options.log_severity_level = 4
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize
                                        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    try:
        if save is not None:
            options.optimized_model_filepath = str(save)
            # Duże wagi osobno. Można je czytać po kawałku, a plik nie przekroczy limitu 2 GiB.
            options.add_session_config_entry("session.optimized_model_external_initializers_file_name", save.name + ".wagi")
        data = (model if isinstance(model, bytes) else str(model) if isinstance(model, Path)
                else model.SerializeToString())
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


def _output(graph, i):
    """Wskazanie wyjścia w opisie różnicy. Przy jednym wyjściu niczego nie dodaje."""
    return dict(output=i, output_name=graph.output[i].name) if len(graph.output) > 1 else {}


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
        if len(out_a) == len(out_b) > 1:
            first |= _output(a, next(i for i, (x, y) in enumerate(zip(out_a, out_b)) if x != y or x in changed
                                     or _layout(a.output[i]) != _layout(b.output[i])))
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


def _owned(*args):
    """Jak _run, ale wyniki przeżyją sesję bez jej pamięci.

    ORT zwraca okno na swój bufor. Trzymałoby ono cały obszar pamięci sesji, także z kopią wag.
    """
    return [value.copy() for value in _run(*args)]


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


class _Conditional:
    """Wyniki wszystkich działań sieci z If, także z gałęzi, której sieć nie wybrała.

    Główne działania liczy kopia diagnostyczna z If. Każdą gałąź liczy osobny graf bez If, który
    dostaje wartości z tej kopii. If ma w kopii drugi wynik, znacznik wybranej gałęzi, bo obie
    gałęzie mogą dać te same liczby.
    """
    def __init__(self, model):
        self.model = model = standard_domain(model)
        try:
            flat = onnx.shape_inference.infer_shapes(flatten(_outline(model)[0])[0], strict_mode=True).graph
        except Exception as exc:
            raise ValueError(f"Nie można ustalić kształtów warstw ONNX: {exc}") from exc
        self.infos = {v.name: v for v in (*flat.input, *flat.value_info, *flat.output)}
        graph = model.graph
        self.input, self.outputs = graph.input[0].name, [v.name for v in graph.output]
        nodes = list(flat_nodes(graph))
        self.nodes = [(place, node.op_type) for place, node in nodes]
        self.names = [node.output[0] for _, node in nodes]
        self.layouts = [_layout(self.infos[name]) for name in self.names]
        self.top = [node.output[0] for node in graph.node]
        self.weights = _fixed(graph)
        # Małe liczby całkowite zajmują w pliku nawet 8 razy mniej niż w sesji.
        self.sizes = {name: prod(t.dims) * np.dtype(onnx.helper.tensor_dtype_to_np_dtype(t.data_type)).itemsize
                      for name, t in self.weights.items()}
        taken = {*self.infos, *self.weights, *self.names}
        self.ifs, self.markers = [], []
        for i, node in enumerate(graph.node):
            if node.op_type != "If":
                continue
            marker = f"{node.output[0]}__marker"
            while not taken.isdisjoint({marker, f"{marker}_then", f"{marker}_else"}):
                marker += "_"
            self.markers.append(marker)
            branches = []
            for branch in subgraphs(node):
                branches.append(onnx.GraphProto())
                branches[-1].CopyFrom(branch)  # _marked na chwilę zmienia oryginał.
            test = graph.node[i - 1]
            self.ifs.append((i, node.output[0], test.output[0], list(test.input), branches))

    def _marked(self, every):
        """Bajty sieci ze znacznikami i zwykłymi wynikami albo, dla every, z wynikami głównych działań.

        Zmieniamy sieć tylko na czas zapisu. Jej kopia zajęłaby drugie tyle co wagi.
        """
        graph, saved = self.model.graph, onnx.GraphProto()
        saved.output.extend(graph.output)
        saved.node.extend(graph.node[i] for i, *_ in self.ifs)
        try:
            if every:
                graph.ClearField("output")
                graph.output.extend(self.infos[name] for name in self.top)
            for (i, *_), marker in zip(self.ifs, self.markers):
                node = graph.node[i]
                for side, chosen, branch in zip(("then", "else"), (True, False), subgraphs(node)):
                    name, value = f"{marker}_{side}", onnx.numpy_helper.from_array(np.array(chosen))
                    branch.node.append(onnx.helper.make_node("Constant", [], [name], value=value))
                    branch.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.BOOL, []))
                node.output.append(marker)
                graph.output.append(onnx.helper.make_tensor_value_info(marker, onnx.TensorProto.BOOL, []))
            return self.model.SerializeToString()
        finally:
            graph.ClearField("output")
            graph.output.extend(saved.output)
            for (i, *_), node in zip(self.ifs, saved.node):
                graph.node[i].CopyFrom(node)

    def _branch(self, branch, outputs):
        """Bajty grafu z działaniami jednej gałęzi. Przechwycone wyniki stają się wejściami."""
        model = self.model
        result = onnx.ModelProto(ir_version=model.ir_version, opset_import=model.opset_import)
        result.graph.name = "branch"
        result.graph.node.extend(branch.node)
        for name in _captured(branch):
            if name in self.weights:
                result.graph.initializer.add().CopyFrom(self.weights[name])
                result.graph.initializer[-1].name = name  # Constant ma nazwę wyniku, a nie tensora.
            else:
                result.graph.input.append(self.infos[name])
        result.graph.output.extend(self.infos[name] for name in outputs)
        return result.SerializeToString()

    def costs(self):
        """Bajty wag kopiowanych przez kolejne sesje gałęzi."""
        for *_, branches in self.ifs:
            for branch in branches:
                yield from [sum(self.sizes.get(name, 0) for name in _captured(branch))] * min(2, len(branch.node))

    def run(self, probes, check):
        """Policz po kolei każdy graf dla wszystkich prób (numer, wejście).

        Zwraca wyniki prób sprzed pierwszego błędu i treść tego błędu albo None. Każda próba ma
        wartości wszystkich działań, wybrane gałęzie i te same wybory po optymalizacji. Wartość None
        oznacza, że działania gałęzi spoza ścieżki nie dało się policzyć. check kończy pracę,
        gdy warunek porównuje NaN. Zwykłe wykonanie wybrałoby wtedy else.
        """
        states = [SimpleNamespace(index=index, values={self.input: x}) for index, x in probes]
        failure = None

        def each(step):
            nonlocal failure
            for j, state in enumerate(states):
                try:
                    step(state)
                except ValueError as exc:
                    # Sam tekst. Wyjątek trzymałby przy życiu sesję razem z kopią wag.
                    failure = str(exc)
                    del states[j:]
                    return

        def main(state):
            found = _owned(session, [*self.top, *self.markers], {self.input: state.values[self.input]}, state.index)
            state.values.update(zip(self.top, found))
            state.markers = [bool(m) for m in found[len(self.top):]]

        def condition(state):
            for operand in operands if check else ():
                value = state.values.get(operand)  # Wagi są już sprawdzone i skończone.
                if value is not None and value.dtype.kind == "f" and np.isnan(value).any():
                    raise ValueError(f"NaN w operandzie {operand!r} warunku if w próbie {state.index}. "
                                     "Zwykłe wykonanie wybrałoby else.")
            if state.values[test].size != 1 or bool(state.values[test].item()) != state.markers[k]:
                raise ValueError(f"Wybrana gałąź {name!r} nie zgadza się z warunkiem w próbie {state.index}.")

        def feed(state):
            return {key: state.values[key] for key in feeds}

        def every(state):
            try:
                found = _owned(session, names, feed(state), state.index)
            except ValueError:
                if state.markers[k] == chosen:
                    raise
                found = [None] * len(names)
            state.values.update(zip(names, found))

        def alone(state):
            # Dodatkowe wyjścia potrafią zmienić zaokrąglenia, bo ORT liczy f16 przez f32 i usuwa
            # zbędne rzutowania. Dlatego sam wynik gałęzi liczy sesja bez nich, tak jak w sieci.
            if state.markers[k] == chosen and _raw(_run(session, [result], feed(state), state.index)[0]) != _raw(
                    state.values[name]):
                raise ValueError(f"Osobno policzona gałąź {side} nie odtwarza wyniku {name!r} "
                                 f"w próbie {state.index}.")

        def optimized(state):
            found = _owned(session, [*self.outputs, *self.markers], {self.input: state.values[self.input]}, state.index)
            state.finals = found[:len(self.outputs)]
            state.optimized = [bool(m) for m in found[len(self.outputs):]]

        # Wszystkie sesje powstają nawet bez prób. Błąd budowy ma pierwszeństwo przed błędem próby.
        broken = session = None
        try:
            session = make_session(self._marked(True), optimize=False)
        except ValueError as exc:
            broken, states = str(exc), []
        each(main)
        for k, (_, name, test, operands, branches) in enumerate(self.ifs):
            each(condition)
            for side, chosen, branch in zip(("then", "else"), (True, False), branches):
                feeds = [key for key in _captured(branch) if key not in self.weights]
                names, result = [node.output[0] for node in branch.node], branch.output[0].name
                session = None  # Najpierw zwolnij poprzednią kopię wag.
                session = make_session(self._branch(branch, names), optimize=False)
                each(every)
                if len(names) > 1:
                    session = None
                    session = make_session(self._branch(branch, [result]), optimize=False)
                each(alone)
        session = None
        session = make_session(self._marked(False))
        each(optimized)
        if broken:
            raise ValueError(broken)
        return states, failure


def _finals(model, probes):
    """Zwykłe wyniki sieci, jedna lista wszystkich wyjść na próbę, i treść pierwszego błędu albo None."""
    session, found = make_session(model), []
    for index, x in probes:
        try:
            found.append(_owned(session, None, {model.graph.input[0].name: x}, index))
        except ValueError as exc:
            return found, str(exc)
    return found, None


def _batches(inputs, size):
    """Porcje prób. Błąd wejścia wraca z próbami sprzed niego, bo one też mogą skończyć się błędem."""
    while True:
        batch, broken = [], None
        try:
            for item in islice(inputs, size):
                batch.append(item)
        except ValueError as exc:
            broken = str(exc)
        if batch or broken:
            yield batch, broken
        if broken or len(batch) < size:
            return


def _batch_size(left, right, xinfo, yinfos, total):
    """Ile prób policzyć na raz. Odmów przed utworzeniem sesji, gdy gałęzie wymagają zbyt wiele."""
    costs = [*left.costs(), *right.costs()]
    largest = max(costs)
    if largest > MAX_BRANCH_WEIGHTS:
        raise ValueError(f"Porównanie sieci z if wymaga osobnej kopii wag dla gałęzi, największa ma "
                         f"{-(-largest >> 20)} MiB. Limit to {MAX_BRANCH_WEIGHTS >> 20} MiB.")
    weights = max(sum(side.sizes.values()) for side in (left, right))
    probe = sum(ARRAY + prod(shape) * dtype.itemsize
                for shape, dtype in (xinfo, *left.layouts, *right.layouts, *[*yinfos] * 4))
    copies = sum(costs)
    work = copies + len(costs) * SESSION_WORK
    # Dla 1 GiB kopii opłaca się porcja 1 GiB. Trzymane naraz zajęłyby tyle samo.
    size = max(1, max(MIN_BATCH, weights, min(MAX_BRANCH_WEIGHTS, copies)) // probe,
               min(GENERATED, MAX_BATCH // probe))
    # Przy umiarkowanych kopiach liczba własnych prób to wybór użytkownika. Przy większych
    # o czasie decyduje plik, więc liczy się każda próba.
    counted = total if copies > MAX_BRANCH_WEIGHTS else min(GENERATED, total)
    work *= -(-counted // size)
    if work > MAX_BRANCH_WORK:
        raise ValueError("Porównanie sieci z if tworzy zbyt wiele sesji i kopii wag dla gałęzi. Łączny koszt to "
                         f"{-(-work >> 30)} GiB, a limit {MAX_BRANCH_WORK >> 30} GiB. "
                         "Koszt rośnie z liczbą warunków, rozmiarem wag i liczbą prób.")
    return size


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


class _Finals:
    """Porównanie zwykłych wyników. Każde wyjście ma własne liczniki i własną kontrolę stałego wzorca."""

    def __init__(self, a, b, yinfos):
        self.graph, self.yinfos = a, yinfos
        self.stats = [_stats(u.name, v.name, info) for u, v, info in zip(a.output, b.output, yinfos, strict=True)]
        self.classes = [0 if _is_classifier(info) else None for info in yinfos]
        self.constant, self.initial = [True] * len(yinfos), None

    def watch(self, references):
        """Zapamiętaj pierwszy wynik wzorca i zauważ każde wyjście, które się od niego różni."""
        if self.initial is None:
            self.initial = [u.copy() for u in references]
        else:
            self.constant = [same and np.array_equal(first, u)
                             for same, first, u in zip(self.constant, self.initial, references)]

    def record(self, references, programs, x, index, user_count):
        """Porównaj jedną próbę. Zwraca opis pierwszej różnicy albo None."""
        different = None
        for i, (u, v) in enumerate(zip(references, programs, strict=True)):
            if _record(self.stats[i], u, v, self.yinfos[i], index):
                continue
            if different is None:
                different = _difference(u, v, x, index, user_count, None) | _output(self.graph, i)
            if self.classes[i] is not None and (not np.isfinite(v).all() or u.argmax() != v.argmax()):
                self.classes[i] += 1
        self.watch(references)
        return different


def _earliest(first, different):
    """Pierwsza różnica. Gdy to zmiana działania, dopisujemy pierwsze wyjście, do którego dotarła.

    Mogła do niego dotrzeć dopiero w późniejszej próbie. Przy jednym wyjściu niczego nie dopisujemy.
    """
    if first and different and "output" not in first:
        first.update({key: different[key] for key in ("output", "output_name") if key in different})
    return first or different


def _identical(original, candidate, cases, auto, xinfo, yinfos):
    """Potwierdź zgodność co do bitu wszystkich warstw i wyników albo zwróć None.

    Naraz działa jedna sesja, więc w pamięci nie ma czterech kopii wag. Wyniki obu modeli
    porównujemy przez typ, wymiary i SHA-256. None nie rozstrzyga niczego. Różnicę lub błąd
    opisuje wtedy _paired.
    """
    def digest(model, session, names, layouts, watch=None):
        checksum, total = sha256(), 0
        for index, x in _inputs(cases, auto, xinfo):
            values = _run(session, names, {model.graph.input[0].name: x}, index)
            for value, layout in zip(values, layouts, strict=True):
                if (value.shape, value.dtype) != layout:
                    raise ValueError("Niezgodny kształt lub typ wyniku.")
                _check_reference(value, "", index)
                checksum.update(_raw(value))
            if watch:
                watch(values)
            total += 1
        return checksum.digest(), total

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
        finals = _Finals(original.graph, candidate.graph, yinfos)
        expected, total = digest(original, make_session(original), None, yinfos, finals.watch)
        if digest(candidate, make_session(candidate), None, yinfos)[0] != expected:
            return None
    except ValueError:
        return None
    layers = [dict(_stats(*names, layout), layer=i, op=original.graph.node[i].op_type)
              for i, (*names, layout) in enumerate(zip(left, right, layouts))]
    return layers, finals, None, total


def _paired(original, candidate, cases, auto, xinfo, yinfos):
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
    finals, first, total = _Finals(a, b, yinfos), None, 0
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
        references = _run(reference, None, f1, index)
        different = finals.record(references, _run(program, None, f2, index), x, index, user_count)
        first = _earliest(first, different)
        total += 1
    return layers, finals, first, total


def _undefined(value):
    return value is None or value.dtype.kind == "f" and not np.isfinite(value).all()


def _paired_if(original, candidate, cases, auto, xinfo, yinfos):
    """Jak _paired, ale z warunkiem, obiema gałęziami i licznikiem prób w każdej z nich.

    Gałąź spoza ścieżki liczymy na siłę. Może wtedy dzielić przez zero lub wyjść poza zakres.
    To nie jest błąd sieci, więc taki przypadek ma osobny licznik, a wyniki obu modeli i tak
    muszą być takie same.

    Kolejne sesje działają jedna po drugiej, każda dla całej porcji prób. Dopiero potem próby są
    porównywane po kolei, więc wynik i pierwszy błąd nie zależą od wielkości porcji.
    """
    a, b = original.graph, candidate.graph
    user_count = 0 if cases is None else len(cases)
    left, right = _Conditional(original), _Conditional(candidate)
    size = _batch_size(left, right, xinfo, yinfos, user_count + GENERATED * auto)
    comparable = ([place for place, _ in left.nodes] == [place for place, _ in right.nodes]
                  and left.layouts == right.layouts)
    layers = []
    for i, ((place, op), ln, layout) in enumerate(zip(left.nodes, left.names, left.layouts)):
        extra = {"branch": place[1], "forced_undefined": 0} if len(place) == 3 else {}
        layers.append(dict(_stats(ln, right.names[i] if comparable else None, layout), layer=i,
                           op=op, **extra))
    position = {place: i for i, (place, _) in enumerate(left.nodes)}
    order = [i for i, *_ in left.ifs]
    conditions = [{"layer": position[i,], "output": name, "then": 0, "else": 0, "choice_differs": 0,
                   "forced_undefined": 0} for i, name, *_ in left.ifs]
    finals, first, total = _Finals(a, b, yinfos), None, 0
    for batch, broken in _batches(_inputs(cases, auto, xinfo), size):
        before, failure = left.run(batch, True)
        after, other_failure = right.run(batch[:len(before)], False)
        references, reference_failure = _finals(original, batch[:len(after)])
        programs, program_failure = _finals(candidate, batch[:len(references)])
        for j, ((index, x), p, q) in enumerate(zip(batch, before, after)):
            chosen = dict(zip(order, p.markers))
            skipped = set()
            expected = [p.values[name] for name in left.names]
            actual = [q.values[name] for name in right.names] if comparable else expected
            for i, ((place, _), u, v) in enumerate(zip(left.nodes, expected, actual)):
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
            for entry, i, plain, quick in zip(conditions, order, p.markers, p.optimized):
                entry["forced_undefined"] += i in skipped
                if plain == quick:
                    entry["then" if plain else "else"] += 1
                else:
                    entry["choice_differs"] += 1
            if j == len(programs):
                # Program liczył tylko próby sprzed błędu wzorca, więc jego błąd jest wcześniejszy.
                raise ValueError(program_failure or reference_failure)
            # Znacznik nie może zmienić obliczeń, inaczej mówiłby o innym grafie niż badany.
            if any(_raw(u) != _raw(v) for u, v in zip((*references[j], *programs[j]), (*p.finals, *q.finals), strict=True)):
                raise ValueError(f"Kopia ze znacznikiem gałęzi daje inny wynik niż sieć w próbie {index}.")
            different = finals.record(references[j], programs[j], x, index, user_count)
            if different is None and comparable and p.optimized != q.optimized:
                # Liczby są te same, ale z innej gałęzi.
                different = dict(index=index, stage="choice", layer=None, position=None,
                                 reference=p.optimized, candidate=q.optimized)
            first = _earliest(first, different)
            total += 1
        # Po ostatniej porównanej próbie był błąd działań, a jeśli nie, to błąd samego wejścia.
        if other_failure or failure or broken:
            raise ValueError(other_failure or failure or broken)
        batch = before = after = p = q = expected = actual = None  # Zwolnij wyniki przed następną porcją.
    for entry in conditions:
        entry["complete"] = entry["then"] > 0 and entry["else"] > 0
    return (layers if comparable else [], finals, first, total), conditions


def compare(original: onnx.ModelProto, candidate: onnx.ModelProto,
            cases: np.ndarray | None = None, *, auto: bool = True) -> dict:
    """Porównaj zwalidowane grafy. Indeksy od zera, najpierw dane użytkownika.

    Warstwy liczymy bez optymalizacji, wynik końcowy w osobnych, zwykłych sesjach.
    Gdy nie da się zestawić warstw parami, porównujemy wyłącznie wyniki końcowe.
    Opcja auto=False ogranicza sprawdzenie do dostarczonych danych.
    Zgodność dotyczy tylko zbadanych przypadków. Stały wzorzec nie rozstrzyga próby.
    Zgodność wymaga wszystkich wyjść. Przy kilku wyjściach wynik ma listę finals zamiast pola final.
    """
    a, b = original.graph, candidate.graph
    if any(len(g.input) != 1 or not g.output for g in (a, b)):
        raise ValueError("Porównanie wymaga jednego wejścia i co najmniej jednego wyjścia.")
    if len(a.output) != len(b.output):
        raise ValueError(f"Niezgodna liczba wyjść: wzorzec ma {len(a.output)}, a program {len(b.output)}.")
    if cases is None and not auto:
        raise ValueError("Bez prób automatycznych trzeba podać dane do porównania.")
    xinfo, yinfos = _layout(a.input[0]), list(map(_layout, a.output))
    alike = xinfo == _layout(b.input[0])
    others = list(map(_layout, b.output)) if alike else []
    if alike and len(yinfos) > 1 and yinfos != others:
        i = next(i for i, (u, v) in enumerate(zip(yinfos, others)) if u != v)
        raise ValueError(f"Niezgodny kształt lub typ wyjścia {i}: wzorzec ma {a.output[i].name!r} {yinfos[i][1]} "
                         f"{list(yinfos[i][0])}, a program {b.output[i].name!r} {others[i][1]} {list(others[i][0])}.")
    if not alike or yinfos != others:
        raise ValueError("Niezgodny kształt lub typ wejścia albo wyjścia.")
    shape, dtype = xinfo
    if cases is not None and (not isinstance(cases, np.ndarray) or cases.dtype != dtype
                              or cases.ndim != len(shape) + 1 or cases.shape[1:] != shape
                              or not len(cases)):
        raise ValueError(f"Podaj niepustą tablicę typu {dtype} o kształcie (N, *{shape}).")
    user_count = 0 if cases is None else len(cases)
    args = original, candidate, cases, auto, xinfo, yinfos
    extra = {}
    if has_if(a) or has_if(b):
        result, conditions = _paired_if(*args)
        # Zero prób w gałęzi oznacza, że jej zwykłego wykonania nikt nie zobaczył.
        extra = dict(conditions=conditions, branches_complete=all(c["complete"] for c in conditions))
    else:
        result = _identical(*args) or _paired(*args)
    layers, finals, first, total = result
    each = [dict(constant_reference=constant, classes_checked=classes is not None, class_mismatches=classes)
            for constant, classes in zip(finals.constant, finals.classes)]
    single = len(each) == 1
    # Przy kilku wyjściach pola z each są we wpisach. Ich brak ma zatrzymać program, który czyta tylko jedno.
    constant = {"constant_reference": each[0].pop("constant_reference")} if single else {}
    return dict(exact=first is None, within_tolerance=all(
                    s["within_tolerance"] for s in [*layers, *finals.stats]),
                atol=ATOL, rtol=RTOL, **constant, first_mismatch=first,
                layers=layers, layers_compared=bool(layers),
                **({"final": finals.stats[0]} if single else {"finals": [
                    dict(position=i, **stats, **extra) for i, (stats, extra) in enumerate(zip(finals.stats, each))]}),
                cases=total,
                user_cases=user_count, generated_cases=total - user_count, seed=SEED if auto else None,
                **(each[0] if single else {}),
                runtime=dict(ort=ort.__version__, provider="CPUExecutionProvider", threads=1,
                             layers="disabled", final="all"), **extra)
