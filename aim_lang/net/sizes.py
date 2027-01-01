"""Wymiary podane w --dim: wpisanie ich w wejście i ustalenie wszystkich pozostałych wymiarów sieci.

Oryginał z wpisanymi wymiarami zostaje bez innych zmian. Obok powstaje wersja do tłumaczenia na AIM.
Nieustalone wymiary w opisach wyników zastępują w niej liczby wyliczone z wejścia i kolejnych działań,
a działania na samych rozmiarach zastępują gotowe stałe.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import math
import re

import onnx
from onnx import TensorProto as T, TypeProto, helper, numpy_helper

from .branches import check_ifs, dependent, flat_nodes, has_if, match_ifs, subgraphs
from .build import (Port, _TYPES, _check_node, _check_shape, _check_tensor, _outline, check_frame, check_sizes,
                    dims_hint, inferred_shapes, open_dims, source_port, standard_domain)
from .precompute import PRECOMPUTED, STARTS, Values, shape_of
from .wire import copy_fields


_FLOATS = (T.FLOAT, T.FLOAT16, T.DOUBLE)
_SMALL = 64  # Kształt ma najwyżej 16 liczb. Większych tablic nie przekazujemy do wnioskowania.


def parse_dims(texts):
    """Zamień zapisy NAZWA=LICZBA lub WEJŚCIE:NUMER=LICZBA na pary. Nie zgaduj intencji."""
    pairs = {}
    for text in texts:
        key, _, number = text.rpartition("=")
        if not key:
            raise ValueError(f"Niepoprawny zapis --dim {text!r}. Podaj NAZWA=LICZBA, np. --dim seq_len=32.")
        if not re.fullmatch("[0-9]+", number) or not number.strip("0"):
            raise ValueError(f"Wymiar {key!r} w --dim musi być liczbą całkowitą od 1, a podano {number!r}.")
        if key in pairs:
            raise ValueError(f"Wymiar {key!r} podano w --dim więcej niż raz.")
        number = number.lstrip("0")
        if len(number) > 18:
            raise ValueError(f"Za duży wymiar {key!r} w --dim.")
        pairs[key] = int(number)
    return pairs


def _axes(source, key):
    """Numery wymiarów wejścia, których dotyczy klucz z --dim."""
    dims = source.type.tensor_type.shape.dim
    named = [i for i, name in open_dims(source) if name and name == key]
    place = re.fullmatch("(.*):(0|[1-9][0-9]{0,3})", key, re.DOTALL)
    numbered = place is not None and place[1] == source.name
    if named:
        if numbered and (int(place[2]), "") in open_dims(source):
            raise ValueError(f"Niejednoznaczny --dim {key!r}: to nazwa wymiaru i zarazem numer wymiaru wejścia.")
        return named
    if not numbered:
        known = ", ".join(dict.fromkeys(repr(name) for _, name in open_dims(source) if name))
        raise ValueError(f"Wejście {source.name!r} nie ma wymiaru o nazwie {key!r}. "
                         + (f"Nazwy do ustalenia: {known}." if known else dims_hint(source) if open_dims(source)
                            else "Wszystkie jego wymiary są już stałe."))
    i = int(place[2])
    if i >= len(dims):
        raise ValueError(f"Wejście {source.name!r} ma {len(dims)} wymiarów, liczonych od zera. Nie ma wśród nich {i}.")
    if dims[i].WhichOneof("value") == "dim_value":
        raise ValueError(f"Wymiar {key!r} jest już stały i ma wartość {dims[i].dim_value}.")
    if dims[i].dim_param:
        raise ValueError(f"Wymiar {key!r} ma nazwę. Podaj go jako --dim NAZWA=LICZBA, gdzie nazwa to "
                         f"{dims[i].dim_param!r}.")
    return [i]


def bind(source, pairs, limits):
    """Wpisz wymiary w opis wejścia. Zwróć listę zmian do raportu."""
    if not source.type.tensor_type.HasField("shape"):
        raise ValueError(f"Opis wejścia {source.name!r} nie podaje nawet liczby wymiarów, więc --dim nie wystarczy.")
    chosen = {key: _axes(source, key) for key in pairs}
    changes = []
    for key, axes in chosen.items():
        size = pairs[key]
        if size > limits.elements:
            raise limits.weights_error(f"Za duży wymiar {key!r} w --dim", 4 * size)
        for i in axes:
            dim = source.type.tensor_type.shape.dim[i]
            changes.append({"input": source.name, "axis": i, "name": dim.dim_param or None, "size": size})
            dim.dim_value = size
    source_port(source, limits)  # Odmawia też, gdy któregoś wymiaru jeszcze brakuje.
    return sorted(changes, key=lambda change: change["axis"])


def _shown(kind):
    return f"{_TYPES.get(kind.tensor_type.elem_type, '?')} {shape_of(kind)}"


def _settle(value, found):
    """Uzupełnij opis wyniku. Sprzeczność między plikiem a wyliczonym kształtem to odmowa."""
    if value.type.WhichOneof("value") != "tensor_type":
        raise ValueError(f"Opis wyniku {value.name!r} w pliku ONNX nie mówi, że to tensor.")
    tensor, known = value.type.tensor_type, found.tensor_type
    if not tensor.HasField("shape"):
        tensor.shape.CopyFrom(known.shape)
    given = [dim.dim_value if dim.WhichOneof("value") == "dim_value" else None for dim in tensor.shape.dim]
    shape = shape_of(found)
    if (tensor.elem_type != known.elem_type or len(given) != len(shape)
            or any(a is not None and a != b for a, b in zip(given, shape))):
        declared = ", ".join("?" if d is None else str(d) for d in given)
        raise ValueError(f"Tensor {value.name!r} ma typ {_shown(found)}, a plik ONNX podaje "
                         f"{_TYPES.get(tensor.elem_type, '?')} [{declared}].")
    for dim, size in zip(tensor.shape.dim, shape):
        if dim.WhichOneof("value") != "dim_value":
            dim.dim_value = size


class _Walk:
    """Typ i wymiary każdego wyniku, ustalone po kolei z wejścia i działań. Opisów z pliku nie czytamy."""

    def __init__(self, model, limits):
        self.limits, self.graph = limits, model.graph
        self.opsets, self.ir = model.opset_import, model.ir_version
        self.opset = model.opset_import[0].version
        source = self.graph.input[0].type.tensor_type
        self.types, self.total = {}, 0
        self.fixed = {}  # Wagi i stałe zapisane w pliku.
        self.made = {}   # Działania już obejrzane, według nazwy wyniku.
        self.branched = set()  # Wyniki działań w gałęziach if.
        self.values = Values(model, limits, self.types, self.fixed)
        # Warunku If nie liczymy nigdy, nawet jeśli zależy tylko od rozmiaru.
        self.tests = {node.input[0] for node in self.graph.node if node.op_type == "If"}
        self.add(self.graph.input[0].name, helper.make_tensor_type_proto(
            source.elem_type, [dim.dim_value for dim in source.shape.dim]))
        for tensor in self.graph.initializer:
            self.add_fixed(tensor.name, tensor)

    def add_fixed(self, name, tensor):
        self.fixed[name] = tensor
        self.add(name, helper.make_tensor_type_proto(tensor.data_type, tensor.dims))

    def add(self, name, kind):
        shape = shape_of(kind)
        if self.values.known(name):
            shape = [max(1, d) for d in shape]  # Pusta lista rozmiarów jest poprawna, dopóki nie trafi do programu.
        _check_shape(name, kind.tensor_type.elem_type, shape, self.limits)
        self.total += math.prod(shape)
        if self.total > 4 * self.limits.elements:
            raise self.limits.weights_error("Za duża suma rozmiarów tensorów w sieci AIM", self.total)
        self.types[name] = kind

    def run(self):
        for node in self.graph.node:
            if node.op_type == "If":
                self.choose(node)
            else:
                self.visit(node)

    def visit(self, node, inside=False):
        name = node.output[0]
        self.made[name] = node
        if inside:
            self.branched.add(name)
        if node.op_type == "Constant":
            self.add_fixed(name, node.attribute[0].t)
            return
        ready = (not inside and name not in self.tests and node.op_type in PRECOMPUTED
                 and (node.op_type in STARTS or all(map(self.values.known, node.input))))
        kind = self.infer(node, ready)
        if ready:
            self.values.add(node)
        self.add(name, kind)
        # Działanie, które potem znika, i tak policzy oryginał. Dlatego sprawdzamy każde.
        if ready:
            self.values.refuse_unsafe(node)
        elif node.op_type in ("Div", "Mod") and kind.tensor_type.elem_type not in _FLOATS:
            raise ValueError(f"{node.op_type} w sieci AIM wymaga liczb zmiennoprzecinkowych.")
        check_sizes(node, self.ports(*node.input, name))

    def ports(self, *names):
        return {name: Port(name, _TYPES[self.types[name].tensor_type.elem_type], tuple(shape_of(self.types[name])))
                for name in names}

    def choose(self, node):
        found = []
        for branch in subgraphs(node):
            for inner in branch.node:
                self.visit(inner, inside=True)
            found.append(branch.output[0].name)
        names = node.input[0], *found
        match_ifs({node.output[0]: names}, self.ports(*names))
        self.add(node.output[0], self.types[found[0]])
        self.made[node.output[0]] = node

    def data(self, node, name, ready):
        """Wartość, od której może zależeć kształt: krótka lista liczb całkowitych, np. wymiary lub osie."""
        kind = self.types[name].tensor_type
        if (len(kind.shape.dim) > 1 or math.prod(shape_of(self.types[name])) > _SMALL
                or kind.elem_type not in (T.INT64, T.INT32) and node.op_type != "Range"):
            return None
        if name in self.fixed:
            return self.fixed[name]
        # Działań na samych stałych nie liczymy, chyba że są argumentem działania na rozmiarach.
        if name in self.values.sized or ready and self.values.known(name):
            return numpy_helper.from_array(self.values.get(name))
        return None

    def infer(self, node, ready):
        kinds = {name: self.types[name] for name in node.input}
        data = {name: value for name in kinds if (value := self.data(node, name, ready)) is not None}
        if node.op_type in ("Reshape", "Expand", "Tile", "ConstantOfShape"):
            largest = max((abs(size) for name in node.input[-1:] if name in data
                           for size in numpy_helper.to_array(data[name]).reshape(-1).tolist()), default=0)
            if largest > self.limits.elements:
                raise self.limits.weights_error(f"Zbyt duży tensor {node.output[0]!r}", 4 * largest)
        # Opis tych dwóch porównań w ONNX bywa bez kształtu, a reguły typów i wymiarów mają takie jak Less.
        rules = "Less" if node.op_type in ("LessOrEqual", "GreaterOrEqual") else node.op_type
        try:
            found = onnx.shape_inference.infer_node_outputs(
                onnx.defs.get_schema(rules, self.opset, ""), node, kinds, data,
                opset_imports=list(self.opsets), ir_version=self.ir)
        except onnx.checker.ValidationError as exc:
            raise ValueError(f"Niepoprawna sieć ONNX. Działanie {node.op_type}, które daje {node.output[0]!r}. "
                             f"{exc}") from exc
        except (onnx.shape_inference.InferenceError, ValueError, RuntimeError):
            raise self.misfit(node, data) from None
        kind = found.get(node.output[0], TypeProto())
        if not kind.tensor_type.HasField("shape") or any(
                dim.WhichOneof("value") != "dim_value" for dim in kind.tensor_type.shape.dim):
            obstacle = self.obstacle(node)
            raise ValueError(f"Nie udało się ustalić wymiarów wyniku {node.output[0]!r} działania {node.op_type}. " + (
                f"Zależą od wyniku {obstacle.output[0]!r} działania {obstacle.op_type}, a " + (
                    "w gałęziach if AIM niczego nie liczy z góry." if obstacle.output[0] in self.branched else
                    "tego działania AIM nie liczy z góry.") if obstacle else
                "Zależą od danych albo od działań na stałych, a nie tylko od rozmiaru wejścia."))
        shape = shape_of(kind)
        # Samo wnioskowanie ONNX nie porównuje liczby elementów przed zmianą kształtu i po niej.
        if any(d < 0 for d in shape) or (node.op_type == "Reshape"
                                        and math.prod(shape) != math.prod(shape_of(kinds[node.input[0]]))):
            raise self.misfit(node, data)
        return kind

    def obstacle(self, node):
        """Działanie spoza listy albo z gałęzi if, które dostało rozmiar, a od jego wyniku zależą wymiary.

        Gdy wymiary zależą też od danych, samo to działanie niczego nie tłumaczy.
        """
        waiting = list(node.input if node.op_type in ("Range", "ConstantOfShape") else node.input[1:])
        seen, found = set(), None
        while waiting:
            name = waiting.pop()
            if not name or name in seen or self.values.known(name):
                continue
            if name not in self.made:
                return None  # Wejście sieci, czyli dane.
            seen.add(name)
            made = self.made[name]
            uses = list(made.input)
            if made.op_type == "If":  # Warunku też nie liczymy, więc patrzymy, z czego powstaje.
                uses += [*(self.made[uses[0]].input if uses[0] in self.made else ()),
                         *(branch.output[0].name for branch in subgraphs(made))]
            if ((made.op_type not in PRECOMPUTED or name in self.branched)
                    and not self.values.sized.isdisjoint(uses)):
                found = made
            waiting += uses
        return found

    def misfit(self, node, data):
        shown = ", ".join(f"{name!r} {_shown(self.types[name])}" + (
            f" o wartości {numpy_helper.to_array(data[name]).tolist()}" if name in data else "")
            for name in dict.fromkeys(node.input))
        return ValueError(f"Działanie {node.op_type}, które daje {node.output[0]!r}, nie przyjmuje wymiarów "
                          f"wynikających z --dim. Argumenty: {shown}. "
                          "Model może działać tylko dla długości, dla której go zapisano.")


def _check_nodes(model, limits):
    """Każde działanie oryginału musi być znane, zanim cokolwiek policzymy lub pominiemy."""
    def check(node, limits):
        _check_node(node, limits, PRECOMPUTED)

    graph = model.graph
    inputs = {v.name for v in graph.input}
    for tensor in graph.initializer:
        if tensor.name in inputs:
            raise ValueError("Waga sieci nie może być równocześnie wejściem ONNX.")
        _check_tensor(tensor, limits)
    if has_if(graph):
        check_ifs(graph, limits, check)
        for place, node in flat_nodes(graph):
            if len(place) == 3:  # W gałęzi niczego nie liczymy z góry.
                _check_node(node, limits)
    else:
        for node in graph.node:
            check(node, limits)
    try:
        onnx.checker.check_model(_outline(model)[0])
    except (onnx.checker.ValidationError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Niepoprawna sieć ONNX. {exc}") from exc


def _uses(node):
    """Nazwy potrzebne działaniu, także te, po które sięgają gałęzie If."""
    yield from node.input
    if node.op_type == "If":
        for branch in subgraphs(node):
            for inner in branch.node:
                yield from inner.input


def _needed(graph, replaced=()):
    """Nazwy, które wpływają na którekolwiek wyjście, gdy wartości z replaced są gotowymi stałymi."""
    found = {v.name for v in graph.output}
    for node in reversed(graph.node):
        if node.output[0] in found and node.output[0] not in replaced:
            found.update(_uses(node))
    return found


def _translatable(node, limits):
    try:
        _check_node(node, limits)
    except ValueError:
        return False
    return True


def _replaced(graph, walk, limits):
    """Wyniki, które staną się stałymi. Idziemy od wyjść, więc zostają tylko naprawdę potrzebne.

    Liczby całkowite i logiczne zastępujemy zawsze. Ułamki tylko tam, gdzie stoi działanie spoza AIM,
    bo usunięcie pozostałych mogłoby zmienić optymalizację, a z nią ostatnie bity wyniku.
    """
    found, replaced = {v.name for v in graph.output}, set()
    for node in reversed(graph.node):
        name = node.output[0]
        if name not in found:
            continue
        if name in walk.values.sized and (walk.types[name].tensor_type.elem_type not in _FLOATS
                                          or not _translatable(node, limits)):
            replaced.add(name)
        else:
            found.update(_uses(node))
    return replaced


def _describe(graph, types):
    """Uzupełnij opisy wyjść, wyników pośrednich i gałęzi wymiarami ustalonymi z działań."""
    own = {v.name for v in (*graph.input, *graph.initializer)}.union(*(node.output for node in graph.node))
    for value in (*graph.value_info, *graph.output):
        if value.name not in own:
            raise ValueError(f"Nieznany tensor ONNX {value.name!r}.")
        _settle(value, types[value.name])
    for node in graph.node:
        if node.op_type == "If":
            for branch in subgraphs(node):
                for value in (*branch.value_info, *branch.output):
                    if value.HasField("type"):  # ONNX pozwala pominąć typ wyniku gałęzi.
                        _settle(value, types[value.name])


def _only_sizes(graph, replaced):
    """Wyjścia zależne od wejścia wyłącznie przez jego rozmiar.

    Kilka wyjść wymaga osądu z samego grafu. Ułamek liczony z rozmiaru albo działanie spoza listy nie trafia
    do replaced, a w gotowym programie wyglądałby jak wyjście, które z wejściem nie ma nic wspólnego.
    """
    names = [v.name for v in graph.output]
    if len(names) == 1:
        return [name for name in names if name in replaced]
    reached, data = dependent(graph), dependent(graph, STARTS)
    return [name for name in names if name in reached and name not in data]


def _prepare(source, limits):
    """Wersja do tłumaczenia i opis policzonych stałych."""
    _check_nodes(source, limits)
    graph = source.graph
    before = _needed(graph)
    for node in reversed(graph.node):
        if node.output[0] not in before:
            raise ValueError(f"Wynik działania {node.output[0]!r} nie wpływa na wyjście sieci.")
    walk = _Walk(source, limits)
    walk.run()
    replaced = _replaced(graph, walk, limits)
    for name in _only_sizes(graph, replaced):
        raise ValueError(f"Wyjście {name!r} zależy tylko od rozmiaru wejścia, a nie od danych.")
    for value in graph.output:
        if value.name in replaced:  # Możliwe tylko przy kilku wyjściach, np. Size na wadze.
            raise ValueError(f"Wyjście {value.name!r} to stała liczona z rozmiaru wagi działaniem, którego nie ma w AIM. "
                             "Program musiałby zwrócić samą wagę, a wyjście wymaga działania.")
    after = _needed(graph, replaced)

    result = onnx.ModelProto()
    copy_fields(result, source, {"graph"})
    copy_fields(result.graph, graph, {"node", "initializer", "value_info"})
    # Opisy porównujemy wszystkie, także tych wyników, które zaraz znikną.
    draft = onnx.GraphProto(input=graph.input, output=result.graph.output, value_info=graph.value_info,
                            node=(node for node in graph.node if node.op_type != "Constant"))
    draft.initializer.extend(T(name=name) for name in walk.fixed)
    _describe(draft, walk.types)
    for value, settled in zip(result.graph.output, draft.output, strict=True):
        value.CopyFrom(settled)
    result.graph.value_info.extend(v for v in draft.value_info if v.name in after and v.name not in replaced)
    settled = {node.output[0]: node for node in draft.node if node.op_type == "If"}
    for node in graph.node:
        name = node.output[0]
        if name in after and name not in replaced:
            result.graph.node.append(settled.get(name, node))
    # Waga zbędna już w oryginale zostaje i dostanie taką samą odmowę jak bez --dim.
    result.graph.initializer.extend(t for t in graph.initializer if t.name in after or t.name not in before)
    found = {"values": [], "floats": [], "removed_operations": len(graph.node) - len(result.graph.node),
             "removed_weights": len(graph.initializer) - len(result.graph.initializer)}
    for node in graph.node:
        if node.output[0] in replaced:
            name, kind = node.output[0], walk.types[node.output[0]]
            result.graph.initializer.append(numpy_helper.from_array(walk.values.get(name), name))
            found["floats" if kind.tensor_type.elem_type in _FLOATS else "values"].append(
                {"name": name, "operator": node.op_type, "dtype": _TYPES[kind.tensor_type.elem_type],
                 "shape": shape_of(kind)})
    return result, found


@dataclass
class Sized:
    """Oryginał z wpisanymi wymiarami wejścia i jego wersja do tłumaczenia na AIM."""
    source: onnx.ModelProto      # Tylko wejście ma wpisane wymiary.
    opened: onnx.ValueInfoProto  # Opis wejścia z nietkniętego pliku.
    model: onnx.ModelProto       # Ustalone wszystkie wymiary i policzone wartości zależne od rozmiaru.
    shapes: onnx.ModelProto      # Zarys model z inferred_shapes.
    dimensions: list
    precomputed: dict

    @contextmanager
    def untouched(self):
        """Nietknięty oryginał na czas bloku. Nie kopiuje wag."""
        entry = self.source.graph.input[0]
        bound = onnx.ValueInfoProto()
        bound.CopyFrom(entry)
        try:
            entry.CopyFrom(self.opened)
            yield self.source
        finally:
            entry.CopyFrom(bound)


def resize(pairs, model, limits):
    """Wpisz wymiary w model i przygotuj wersję do tłumaczenia. Niczego nie uruchamia."""
    source = standard_domain(model)
    check_frame(source, limits)
    opened = onnx.ValueInfoProto()
    opened.CopyFrom(source.graph.input[0])
    dimensions = bind(source.graph.input[0], pairs, limits)
    result, precomputed = _prepare(source, limits)
    return Sized(source, opened, result, inferred_shapes(result, limits), dimensions, precomputed)
