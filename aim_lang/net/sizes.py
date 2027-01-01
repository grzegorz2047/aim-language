"""Wymiary podane w --dim: wpisanie ich w wejście i ustalenie wszystkich pozostałych wymiarów sieci.

Oryginał z wpisanymi wymiarami zostaje bez innych zmian. Obok powstaje jego kopia, w której
nieustalone wymiary w opisach wyników zastępują liczby wyliczone z wejścia i kolejnych działań.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import math
import re

import onnx
from onnx import TensorProto as T, TypeProto, helper, numpy_helper

from .branches import check_ifs, has_if, subgraphs
from .build import (_TYPES, _check_node, _check_shape, _check_tensor, _outline, check_frame, dims_hint,
                    inferred_shapes, open_dims, source_port, standard_domain)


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
    if place is None or place[1] != source.name:
        if named:
            return named
        known = ", ".join(dict.fromkeys(repr(name) for _, name in open_dims(source) if name))
        raise ValueError(f"Wejście {source.name!r} nie ma wymiaru o nazwie {key!r}. "
                         + (f"Nazwy do ustalenia: {known}." if known else dims_hint(source) if open_dims(source)
                            else "Wszystkie jego wymiary są już stałe."))
    if named:
        raise ValueError(f"Niejednoznaczny --dim {key!r}: to nazwa wymiaru i zarazem numer wymiaru wejścia.")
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
    if open_dims(source):
        raise ValueError(f"Wejście {source.name!r} ma jeszcze wymiary bez liczby. {dims_hint(source)}")
    source_port(source, limits)
    return sorted(changes, key=lambda change: change["axis"])


def _shape(kind):
    return [dim.dim_value for dim in kind.tensor_type.shape.dim]


def _shown(kind):
    return f"{_TYPES.get(kind.tensor_type.elem_type, '?')} {_shape(kind)}"


def _settle(value, found):
    """Uzupełnij opis wyniku. Sprzeczność między plikiem a wyliczonym kształtem to odmowa."""
    if value.type.WhichOneof("value") != "tensor_type":
        return  # Brak typu lub inny rodzaj wartości oceniają dalsze kontrole.
    tensor, known = value.type.tensor_type, found.tensor_type
    if not tensor.HasField("shape"):
        tensor.shape.CopyFrom(known.shape)
    given = [dim.dim_value if dim.WhichOneof("value") == "dim_value" else None for dim in tensor.shape.dim]
    shape = _shape(found)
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
        self.add(self.graph.input[0].name, helper.make_tensor_type_proto(
            source.elem_type, [dim.dim_value for dim in source.shape.dim]))
        for tensor in self.graph.initializer:
            self.add_fixed(tensor.name, tensor)

    def add_fixed(self, name, tensor):
        self.fixed[name] = tensor
        self.add(name, helper.make_tensor_type_proto(tensor.data_type, tensor.dims))

    def add(self, name, kind):
        shape = _shape(kind)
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

    def visit(self, node):
        if node.op_type == "Constant":
            self.add_fixed(node.output[0], node.attribute[0].t)
        else:
            self.add(node.output[0], self.infer(node))

    def choose(self, node):
        found = []
        for branch in subgraphs(node):
            for inner in branch.node:
                self.visit(inner)
            found.append(self.types[branch.output[0].name])
        if _shown(found[0]) != _shown(found[1]):
            raise ValueError(f"Gałęzie if dla {node.output[0]!r} dają różne wyniki: {_shown(found[0])} "
                             f"i {_shown(found[1])}. Typ i wymiary muszą być takie same.")
        self.add(node.output[0], found[0])

    def data(self, node, name):
        """Wartość, od której może zależeć kształt: krótka lista liczb całkowitych, np. wymiary lub osie."""
        tensor = self.fixed.get(name)
        if (tensor is not None and tensor.data_type in (T.INT64, T.INT32)
                and len(tensor.dims) < 2 and math.prod(tensor.dims) <= _SMALL):
            return tensor
        return None

    def infer(self, node):
        kinds = {name: self.types[name] for name in node.input}
        data = {name: value for name in kinds if (value := self.data(node, name)) is not None}
        try:
            found = onnx.shape_inference.infer_node_outputs(
                onnx.defs.get_schema(node.op_type, self.opset, ""), node, kinds, data,
                opset_imports=list(self.opsets), ir_version=self.ir)
        except (onnx.shape_inference.InferenceError, ValueError, RuntimeError):
            raise self.misfit(node, data) from None
        kind = found.get(node.output[0], TypeProto())
        if not kind.tensor_type.HasField("shape") or any(
                dim.WhichOneof("value") != "dim_value" for dim in kind.tensor_type.shape.dim):
            raise ValueError(f"Nie udało się ustalić wymiarów wyniku {node.output[0]!r} działania {node.op_type}. "
                             "Zależą od danych, a nie tylko od rozmiaru wejścia.")
        shape = _shape(kind)
        # Samo wnioskowanie ONNX nie porównuje liczby elementów przed zmianą kształtu i po niej.
        if any(d < 0 for d in shape) or (node.op_type == "Reshape"
                                        and math.prod(shape) != math.prod(_shape(kinds[node.input[0]]))):
            raise self.misfit(node, data)
        return kind

    def misfit(self, node, data):
        shown = ", ".join(f"{name!r} {_shape(self.types[name])}" + (
            f" o wartości {numpy_helper.to_array(data[name]).tolist()}" if name in data else "")
            for name in dict.fromkeys(node.input))
        return ValueError(f"Działanie {node.op_type}, które daje {node.output[0]!r}, nie przyjmuje wymiarów "
                          f"wynikających z --dim. Argumenty: {shown}. "
                          "Model może działać tylko dla długości, dla której go zapisano.")


def _check_nodes(model, limits):
    """Każde działanie oryginału musi być znane, zanim cokolwiek policzymy lub pominiemy."""
    graph = model.graph
    inputs = {v.name for v in graph.input}
    for tensor in graph.initializer:
        if tensor.name in inputs:
            raise ValueError("Waga sieci nie może być równocześnie wejściem ONNX.")
        _check_tensor(tensor, limits)
    if has_if(graph):
        check_ifs(graph, limits, _check_node)
    else:
        for node in graph.node:
            _check_node(node, limits)
    try:
        onnx.checker.check_model(_outline(model)[0])
    except (onnx.checker.ValidationError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Niepoprawna sieć ONNX. {exc}") from exc


def _describe(graph, types):
    """Uzupełnij opisy wyjścia, wyników pośrednich i gałęzi wymiarami ustalonymi z działań."""
    own = {v.name for v in (*graph.input, *graph.initializer)}.union(*(node.output for node in graph.node))
    for value in (*graph.value_info, *graph.output):
        if value.name not in own:
            raise ValueError(f"Nieznany tensor ONNX {value.name!r}.")
        _settle(value, types[value.name])
    for node in graph.node:
        if node.op_type == "If":
            for branch in subgraphs(node):
                for value in (*branch.value_info, *branch.output):
                    _settle(value, types[value.name])


@dataclass
class Sized:
    """Oryginał z wpisanymi wymiarami wejścia i jego wersja do tłumaczenia na AIM."""
    source: onnx.ModelProto      # Tylko wejście ma wpisane wymiary.
    opened: onnx.ValueInfoProto  # Opis wejścia z nietkniętego pliku.
    model: onnx.ModelProto       # Ustalone wszystkie wymiary.
    shapes: onnx.ModelProto      # Zarys model z inferred_shapes.
    dimensions: list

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
    _check_nodes(source, limits)
    walk = _Walk(source, limits)
    walk.run()
    result = onnx.ModelProto()
    result.CopyFrom(source)
    _describe(result.graph, walk.types)
    return Sized(source, opened, result, inferred_shapes(result, limits), dimensions)
