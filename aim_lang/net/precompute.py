"""Liczenie z góry wartości, które zależą wyłącznie od rozmiarów i stałych.

Każde działanie liczy osobna sesja ONNX Runtime na jednym wątku, tak jak przy porównaniach.
Rozmiar wyniku znamy i sprawdzamy, zanim cokolwiek policzymy.
"""

import math

import numpy as np
from onnx import TensorProto as T, helper, numpy_helper

from .verify import make_session


# Początkiem jest zawsze Shape lub Size. Pozostałe działania liczymy tylko na znanych już wartościach.
STARTS = frozenset({"Shape", "Size"})
PRECOMPUTED = STARTS | frozenset((
    "Gather", "Slice", "Squeeze", "Unsqueeze", "Concat", "Reshape", "Transpose", "Cast", "Identity",
    "Add", "Sub", "Mul", "Div", "Mod", "Neg", "Abs", "Sign", "Min", "Max", "ReduceProd", "ReduceSum",
    "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Not", "And", "Or",
    "Where", "Range", "Expand", "Tile", "ConstantOfShape",
    "Exp", "Log", "Sqrt", "Pow", "Sin", "Cos", "Atan",
))


def shape_of(kind):
    return [dim.dim_value for dim in kind.tensor_type.shape.dim]


class Values:
    """Wartości działań zależnych od rozmiaru. Liczymy tylko te, o które ktoś zapyta."""

    def __init__(self, model, limits, types, fixed):
        self.opsets, self.ir, self.limits = model.opset_import, model.ir_version, limits
        self.types, self.fixed = types, fixed
        self.recipes = {}   # Wynik i działanie, które da się policzyć ze znanych argumentów.
        self.sized = set()  # Wyniki zależne od rozmiaru. Pozostałe zależą tylko od stałych.
        self.done, self.used = {}, 0

    def known(self, name):
        return name in self.fixed or name in self.recipes

    def add(self, node):
        name = node.output[0]
        self.recipes[name] = node
        if node.op_type in STARTS or not self.sized.isdisjoint(node.input):
            self.sized.add(name)

    def get(self, name):
        waiting = [name]  # Łańcuch działań bywa dłuższy niż dozwolona głębokość wywołań Pythona.
        while waiting:
            current = waiting[-1]
            if current in self.fixed or current in self.done:
                waiting.pop()
                continue
            node = self.recipes[current]
            missing = [] if node.op_type in STARTS else [
                arg for arg in node.input if arg not in self.fixed and arg not in self.done]
            if missing:
                waiting += missing
            else:
                self.done[current] = self._compute(node)
        return numpy_helper.to_array(self.fixed[name]) if name in self.fixed else self.done[name]

    def _compute(self, node):
        name = node.output[0]
        kind, shape = self.types[name], tuple(shape_of(self.types[name]))
        dtype = np.dtype(helper.tensor_dtype_to_np_dtype(kind.tensor_type.elem_type))
        self.used += math.prod(shape) * dtype.itemsize
        if self.used > self.limits.bytes:
            raise self.limits.weights_error("Za dużo wartości liczonych z góry na podstawie rozmiaru", self.used)
        if node.op_type in STARTS:
            size = shape_of(self.types[node.input[0]])
            if node.op_type == "Size":
                return np.array(math.prod(size), np.int64)
            ends = {attr.name: attr.i for attr in node.attribute}
            return np.array(size[ends.get("start", 0):ends.get("end")], np.int64)
        args = {arg: self.get(arg) for arg in node.input}
        graph = helper.make_graph([node], "value", [helper.make_value_info(arg, self.types[arg]) for arg in args],
                                  [helper.make_value_info(name, kind)])
        try:
            session = make_session(helper.make_model(graph, opset_imports=self.opsets, ir_version=self.ir),
                                   optimize=False)
            value = np.asarray(session.run([name], args)[0])
        except Exception as exc:
            raise ValueError(f"Nie udało się policzyć z góry działania {node.op_type}, które daje {name!r}. Model może "
                             f"działać tylko dla długości, dla której go zapisano. Szczegóły: {exc}") from exc
        if value.dtype != dtype or value.shape != shape:
            raise ValueError(f"Działanie {node.op_type}, które daje {name!r}, dało {value.dtype} {list(value.shape)}, "
                             f"a ONNX zapowiada {dtype} {list(shape)}.")
        return value.copy()

    def refuse_unsafe(self, node):
        """Odmów, zanim ONNX Runtime zakończy cały proces albo policzy inny rozmiar niż zapowiedziany."""
        what = f"Działanie {node.op_type}, które daje {node.output[0]!r},"
        integers = self.types[node.input[0]].tensor_type.elem_type not in (T.FLOAT, T.FLOAT16, T.DOUBLE)
        if node.op_type in ("Div", "Mod") and integers:
            a, b = map(self.get, node.input)
            if (b == 0).any():
                raise ValueError(f"{what} dzieli przez zero dla wymiarów z --dim.")
            if a.dtype.kind == "i" and (b == -1).any() and (a == np.iinfo(a.dtype).min).any():
                raise ValueError(f"{what} przekracza zakres liczb całkowitych.")
        if node.op_type == "Range" and not all(
                np.isfinite(arg).all() and (abs(arg.astype(np.float64)) <= 2**53).all()
                for arg in map(self.get, node.input)):
            raise ValueError(f"{what} dostaje liczby spoza bezpiecznego zakresu.")
