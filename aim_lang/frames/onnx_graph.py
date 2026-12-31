"""Eksport planu ramki do samodzielnych, standardowych operacji ONNX."""

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx.helper import make_graph, make_node, make_model, make_opsetid, make_tensor_value_info as port
from onnx.numpy_helper import from_array

from aim_lang.core.contracts import KEY, write_onnx_contract
from .ir import BOOL, PLAN, REDUCTIONS


OP = {"+": "Add", "-": "Sub", "*": "Mul", ">": "Greater", "<": "Less",
      ">=": "GreaterOrEqual", "<=": "LessOrEqual", "==": "Equal",
      "and": "And", "or": "Or", "not": "Not", "abs": "Abs"}


class Graph:
    def __init__(self, plan, tensors, info):
        self.plan, self.info = plan, info
        self.nodes = []
        self.params = {k: v for k, v in tensors.items() if k not in (PLAN, KEY)}
        self.names = []
        self.invalid = None
        self.constants = {}
        self.shape = self.op("Shape", "input", start=0, end=1)
        self.column = self.op("Concat", self.shape, self.const([1]), axis=0)

    def const(self, data, dtype=np.int64):
        v = np.asarray(data, dtype=dtype)
        name = (v.dtype.str, v.shape, v.tobytes())
        if name not in self.constants:
            alias = f"aux.{len(self.constants)}"
            self.constants[name] = alias
            self.params[alias] = v
        return self.constants[name]

    def op(self, kind, *args, name=None, **attrs):
        result = name or f"t{len(self.nodes)}"
        self.nodes.append(make_node(kind, list(args), [result], **attrs))
        return result

    def cast(self, x, dtype, name=None):
        return self.op("Cast", x, to=dtype, name=name)

    def concat(self, items):
        return items[0] if len(items) == 1 else self.op("Concat", *items, axis=1)

    def model(self, name, args):
        x = self.concat([self.names[k] for k in args]) if args else "input"
        p = f"model.{self.info['models'][name]['index']}.layers."
        double = self.plan.precision == "f64"
        for i in range(len(self.plan.sizes[name]) - 1):
            if i:
                x = self.op("Relu", x)
            w, b = p + f"{i}.weight", p + f"{i}.bias"
            if double:
                w, b = self.cast(w, T.DOUBLE), self.cast(b, T.DOUBLE)
                x = self.cast(x, T.DOUBLE)
            elif not i:
                x = self.cast(x, T.FLOAT)
            x = self.op("Gemm", x, w, b, transB=1)
            if double:
                x = self.cast(x, T.FLOAT)
        return x

    def reduce(self, op, args):
        if args and not self.plan.type(args[0]).width:
            missing = -1 if op in ("argmin", "argmax") else 0
            return self.op("Expand", self.const(missing), self.column)
        x = self.names[args[0]] if args else self.cast("input", T.INT64)
        if op in ("argmin", "argmax"):
            return self.op("ArgMin" if op == "argmin" else "ArgMax",
                           x, axis=1, keepdims=1, select_last_index=0)
        if op in ("min", "max"):
            return self.op("ReduceMin" if op == "min" else "ReduceMax", x, axes=[1], keepdims=1)
        if op == "count":
            present = (self.op("Equal", x, self.names[args[1]]) if len(args) == 2
                       else self.op("Greater", x, self.const(0)))
            x = self.cast(present, T.INT64)
        elif op == "masked_sum":
            present = self.op("Greater", self.names[args[1]], self.const(0))
            x = self.op("Where", present, x, self.const(0))
        return self.op("ReduceSum", x, self.const([1]), keepdims=1)

    def expr(self, index, op, *args):
        if op == "const":
            return self.op("Expand", f"frame.c.{index}", self.column)
        if op in ("true", "false"):
            return self.op("Expand", self.const(op == "true", np.bool_), self.column)
        if op == "field":
            x = self.op("Gather", "input", self.const([args[0]]), axis=1)
            return self.cast(x, T.INT64)
        if op == "vector":
            x = "input"
            if args[0] != 0 or args[1] != self.plan.width:
                x = self.op("Slice", x, self.const([args[0]]), self.const([args[1]]), self.const([1]))
            return self.cast(x, T.INT64)
        if op in REDUCTIONS:
            return self.reduce(op, args)
        if op == "call":
            return self.model(args[0], args[1:])
        if op == "bound":
            ref, low, high = args
            x = self.names[ref]
            minimum = self.const(low)
            bad = self.op("Or", self.op("Less", x, minimum),
                          self.op("Greater", x, self.const(high)))
            self.invalid = bad if self.invalid is None else self.op("Or", self.invalid, bad)
            return self.op("Where", bad, minimum, x)
        if op == "digit":
            x = self.names[args[0]]
            if self.plan.type(args[0]).high >= 10:
                if args[1]:
                    x = self.op("Div", x, self.const(10 ** args[1]))
                if self.plan.type(args[0]).high >= 10 ** (args[1] + 1):
                    x = self.op("Mod", x, self.const(10))
            return self.op("Add", x, self.const(48))
        x = [self.names[k] for k in args]
        if op == "label":
            return self.op("ArgMax", x[0], axis=1, keepdims=1)
        if op == "score":
            logits = self.cast(x[0], T.DOUBLE)
            peak = self.op("ReduceMax", logits, axes=[1], keepdims=1)
            exps = self.op("Exp", self.op("Sub", logits, peak))
            total = self.op("ReduceSum", exps, self.const([1]), keepdims=1)
            best = self.op("Div", self.const(1., np.float64), total)
            scaled = self.op("Mul", best, self.const(100., np.float64))
            rounded = self.op("Add", scaled, self.const(.5, np.float64))
            return self.cast(self.op("Floor", rounded), T.INT64)
        if op == "select":
            if self.plan.type(index) == BOOL:
                return self.op("Or", self.op("And", x[0], x[1]),
                               self.op("And", self.op("Not", x[0]), x[2]))
            return self.op("Where", *x)
        if op == "!=":
            return self.op("Not", self.op("Equal", *x))
        if op in ("/", "%"):
            # Where nie wyłącza obliczeń nieaktywnej gałęzi. Dzielnik zawsze dodatni.
            divisor = self.op("Max", x[1], self.const(1))
            return self.op("Div" if op == "/" else "Mod", x[0], divisor)
        return self.op(OP[op], *x)

    def finish(self):
        for index, row in enumerate(self.plan.ops):
            self.names.append(self.expr(index, *row))
        width, slots = self.plan.output, self.plan.slots
        failure = self.names[self.plan.failure]
        error = self.op("Mul", self.cast(failure, T.INT64), self.const(3))
        if self.invalid is not None:
            error = self.op("Where", self.invalid, self.const(1), error)
            failure = self.op("Or", failure, self.invalid)
        self.op("Squeeze", error, self.const([1]), name="status")
        if (self.invalid is None and all(self.plan.ops[flag] == ("true",) for _, flag in slots)
                and self.plan.ops[self.plan.failure] == ("false",)):
            # Stałe długości. Można pominąć upakowanie bajtów.
            self.op("Expand", self.const(len(slots)), self.shape, name="length")
            columns = [self.names[code] for code, _ in slots]
            if len(slots) < width:
                size = self.op("Concat", self.shape, self.const([width - len(slots)]), axis=0)
                columns.append(self.op("Expand", self.const(0), size))
            self.cast(self.concat(columns), T.UINT8, "output")
            return

        if not slots:
            # Sama ocena wyrażenia w let może dać błąd mimo braku instrukcji print.
            self.op("Expand", self.const(0), self.shape, name="length")
            size = self.op("Concat", self.shape, self.const([width]), axis=0)
            self.op("Expand", self.const(0, np.uint8), size, name="output")
            return

        codes = self.concat([self.names[c] for c, _ in slots])
        flags = self.concat([self.names[e] for _, e in slots])
        live = self.op("And", flags, self.op("Not", failure))
        bits = self.cast(live, T.INT64)
        self.op("ReduceSum", bits, self.const([1]), keepdims=0, name="length")
        # Każdy pominięty bajt trafia do osobnej dodatkowej kolumny. Indeksy
        # ScatterElements są unikalne, również dla całkowicie pustego wiersza.
        positions = self.op("CumSum", bits, self.const(1), exclusive=1)
        extra = self.const(np.arange(width, width + len(slots), dtype=np.int64))
        indices = self.op("Where", live, positions, extra)
        size = self.op("Concat", self.shape, self.const([width + len(slots)]), axis=0)
        buffer = self.op("Expand", self.const(0), size)
        data = self.op("ScatterElements", buffer, indices, codes, axis=1)
        kept = self.op("Slice", data, self.const([0]), self.const([width]), self.const([1]))
        self.cast(kept, T.UINT8, "output")


def export(plan, tensors, info, metadata):
    graph = Graph(plan, tensors, info)
    graph.finish()
    model = make_model(make_graph(
        graph.nodes, "AIM frames", [port("input", T.UINT8, ["B", plan.width])],
        [port("output", T.UINT8, ["B", plan.output]), port("length", T.INT64, ["B"]),
         port("status", T.INT64, ["B"])],
        initializer=[from_array(a, key) for key, a in graph.params.items()]),
        opset_imports=[make_opsetid("", 17)], ir_version=8)
    for k, v in metadata.items():
        model.metadata_props.add(key=k, value=v)
    if KEY in tensors:
        write_onnx_contract(model, tensors[KEY])
    # Zewnętrzny odbiorca może ustalić B=1 przed optymalizacją grafu.
    # Wtedy DivMulFusion zmienia wynik dzielenia całkowitego (1 / x) * y.
    if any(node.op_type == "Div" for node in graph.nodes):
        from aim_lang.core.onnx_safety import protect_division
        protect_division(model)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
