"""Zapis planu na osiach rekordu i kandydata w standardowych operacjach ONNX."""
import numpy as np
from onnx import TensorProto as T

from .axes import NUMBER
from aim_lang.frames.ir import BOOL, REDUCTIONS
from aim_lang.frames.onnx_graph import Graph, OP


class GridGraph(Graph):
    """Skalar ma kształt [B|1, K|1], wycinek [B|1, 1, szerokość]. Liczby są typu int32."""

    def number(self, value):
        return self.const(value, NUMBER)

    def compute(self, steps, candidates, last):
        self.names = {}
        self.candidates, self.last = candidates, last
        for step in steps:
            if isinstance(step, tuple):
                self.names[step[1]] = self.dot(*step[2:])
            else:
                self.names[step] = self.scalar(step, *self.plan.ops[step])

    def gather(self, columns):
        return self.op("Gather", "input", self.const(columns), axis=1)

    def dot(self, products, rest, dtype):
        kind = T.FLOAT if dtype == np.float32 else T.DOUBLE
        fields = [self.plan.ops[a] for a, _, _ in products]
        if all(op[0] == "field" for op in fields):
            left = self.gather([op[1] for op in fields])
        else:
            left = self.op("Concat", *(self.names[a] for a, _, _ in products), axis=1)
        right = self.op("Concat", *(self.names[b] if sign > 0 else self.op("Neg", self.names[b])
                                    for _, b, sign in products), axis=0)
        value = self.cast(self.op("MatMul", self.cast(left, kind), self.cast(right, kind)), T.INT32)
        for k, sign in rest:
            value = self.op("Add" if sign > 0 else "Sub", value, self.names[k])
        return value

    def scalar(self, index, op, *args):
        if op == "const":
            return self.number([[args[0]]])
        if op in ("true", "false"):
            return self.const([[op == "true"]], np.bool_)
        if op == "field":
            return self.candidates if args[0] == self.last else self.cast(self.gather([args[0]]), T.INT32)
        if op == "at":
            picked = self.op("Gather", self.names[args[0]], self.const([args[1]]), axis=2)
            return self.op("Squeeze", picked, self.const([2]))
        if op == "vector":
            x = self.op("Slice", "input", self.const([args[0]]), self.const([args[1]]), self.const([1]))
            return self.cast(self.op("Unsqueeze", x, self.const([1])), T.INT32)
        if op == "ngrams":
            v2 = self.cast(self.op("Squeeze", self.names[args[0]], self.const([1])), T.INT64)
            res = self.ngrams_tensor(v2, self.plan.type(args[0]).width, args[1])
            return self.cast(self.op("Unsqueeze", res, self.const([1])), T.INT32)
        if op in ("overlap", "trim_prefix"):
            a2 = self.cast(self.op("Squeeze", self.names[args[0]], self.const([1])), T.INT64)
            b2 = self.cast(self.op("Squeeze", self.names[args[1]], self.const([1])), T.INT64)
            wa, wb = self.plan.type(args[0]).width, self.plan.type(args[1]).width
            if op == "overlap":
                return self.cast(self.overlap_tensor(a2, wa, b2, wb), T.INT32)
            res = self.trim_prefix_tensor(a2, wa, b2, wb)
            return self.cast(self.op("Unsqueeze", res, self.const([1])), T.INT32)
        x = [self.names[k] for k in (args[:1] if op in ("digit", "at", "ngrams") else args)]
        if op in REDUCTIONS:
            return self.reduction(op, x, self.plan.type(args[0]).width)
        if op == "select":
            if self.plan.type(index) == BOOL:
                return self.op("Or", self.op("And", x[0], x[1]),
                               self.op("And", self.op("Not", x[0]), x[2]))
            return self.op("Where", *x)
        if op == "!=":
            return self.op("Not", self.op("Equal", *x))
        if op in ("/", "%"):
            # Where nie wyłącza obliczeń nieaktywnej gałęzi. Dzielnik zawsze dodatni.
            divisor = self.op("Max", x[1], self.number(1))
            return self.op("Div" if op == "/" else "Mod", x[0], divisor)
        if op == "digit":
            value = self.op("Div", x[0], self.number(10 ** args[1]))
            return self.op("Add", self.op("Mod", value, self.number(10)), self.number(48))
        return self.op(OP[op], *x)

    def reduction(self, op, x, width):
        if not width:
            if op == "count" and len(x) == 2:
                # Zachowaj oś argumentu wyszukiwanego również dla pustego wycinka.
                return self.op("Expand", self.number([[0]]), self.op("Shape", x[1]))
            return self.number([[-1 if op in ("argmin", "argmax") else 0]])
        if op in ("argmin", "argmax"):
            best = self.op("ArgMin" if op == "argmin" else "ArgMax", x[0], axis=2, keepdims=0,
                           select_last_index=0)
            return self.cast(best, T.INT32)
        if op in ("min", "max"):
            return self.op("ReduceMin" if op == "min" else "ReduceMax", x[0], axes=[2], keepdims=0)
        values = x[0]
        if op == "count":
            other = (self.op("Equal", values, self.op("Unsqueeze", x[1], self.const([2]))) if len(x) == 2
                     else self.op("Greater", values, self.number(0)))
            values = self.cast(other, T.INT32)
        elif op == "masked_sum":
            values = self.op("Where", self.op("Greater", x[1], self.number(0)), values, self.number(0))
        return self.op("ReduceSum", values, self.const([2]), keepdims=0)
