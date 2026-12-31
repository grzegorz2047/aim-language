"""Eksperyment Lab 04. Zamień dwie cyfry AIM na raster indeksów palety."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from onnx.numpy_helper import from_array

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))

from aim_lang.frames.compiler import _prepare
from aim_lang.frames.onnx_graph import OP


WIDTH, HEIGHT = 192, 108


class Raster:
    """Kształty [1,W], [H,1] i [] odkładają broadcasting do pierwszej zależności od obu osi."""

    def __init__(self, plan):
        self.plan = plan
        self.nodes = []
        self.params = {}
        self.cache = {}
        self.names = {}

    def constant(self, value, dtype=np.int32):
        data = np.asarray(value, dtype)
        key = (data.dtype.str, data.shape, data.tobytes())
        if key not in self.cache:
            name = f"c{len(self.cache)}"
            self.cache[key] = name
            self.params[name] = data
        return self.cache[key]

    def op(self, kind, *args, name=None, **attrs):
        value = name or f"v{len(self.nodes)}"
        self.nodes.append(h.make_node(kind, list(args), [value], **attrs))
        return value

    def value(self, ref):
        if ref not in self.names:
            self.names[ref] = self.emit(*self.plan.ops[ref])
        return self.names[ref]

    def emit(self, op, *args):
        if op == "const":
            return self.constant(args[0])
        if op in ("true", "false"):
            return self.constant(op == "true", np.bool_)
        if op == "field":
            i = args[0]
            if i == 0:
                return self.constant(np.arange(WIDTH)[None, :])
            if i == 1:
                return self.constant(np.arange(HEIGHT)[:, None])
            scalar = self.op("Gather", "input", self.constant(i-2, np.int64), axis=0)
            return self.op("Cast", scalar, to=T.INT32)
        if op == "digit":
            ref, exponent = args
            x = self.value(ref)
            if exponent:
                x = self.op("Div", x, self.constant(10**exponent))
            if self.plan.type(ref).high >= 10**(exponent+1):
                x = self.op("Mod", x, self.constant(10))
            return self.op("Add", x, self.constant(48))
        if op not in OP and op not in ("/", "%", "select", "!="):
            raise ValueError(f"Operacja {op} nie jest dostępna w eksperymencie.")
        values = [self.value(ref) for ref in args]
        if op == "!=":
            return self.op("Not", self.op("Equal", *values))
        if op == "select":
            return self.op("Where", *values)
        if op in ("/", "%"):
            return self.op("Div" if op == "/" else "Mod", *values)
        return self.op(OP[op], *values)

    def palette(self, a, b):
        # Rozdzielanie obu cyfr tym samym warunkiem wymaga tylko jednego Where.
        p, q = self.plan.ops[a], self.plan.ops[b]
        if p[0] == q[0] == "select" and p[1] == q[1]:
            return self.op("Where", self.value(p[1]), self.palette(p[2], q[2]),
                           self.palette(p[3], q[3]))
        if p[0] == q[0] == "const":
            return self.constant(10 * (p[1] - 48) + (q[1] - 48))
        tens = self.op("Mul", self.value(a), self.constant(10))
        return self.op("Sub", self.op("Add", tens, self.value(b)), self.constant(11 * 48))

    def export(self, source):
        index = self.palette(*(code for code, _ in self.plan.slots))
        full = self.op("Expand", index, self.constant([HEIGHT, WIDTH], np.int64))
        self.op("Cast", full, to=T.UINT8, name="output")
        graph = h.make_graph(self.nodes, "AIM Lab 04",
                             [h.make_tensor_value_info("input", T.UINT8, [2])],
                             [h.make_tensor_value_info("output", T.UINT8, [HEIGHT, WIDTH])],
                             initializer=[from_array(v, k) for k, v in self.params.items()])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
        normalized = source.replace("\r\n", "\n").encode("utf-8")
        h.set_model_props(model, {"experiment": "AIM Lab 04 raster",
                                  "source.sha256": sha256(normalized).hexdigest()})
        onnx.checker.check_model(model, full_check=True)
        return model.SerializeToString()


def compile_raster(source, base_dir="."):
    plan, _, _ = _prepare(source, base_dir, "f64", True)
    if plan.width != 4 or plan.sizes or len(plan.slots) != 2:
        raise ValueError("Potrzebna jest ramka czterech bajtów bez modeli i z dwiema cyframi.")
    for ref, live in plan.slots:
        t = plan.type(ref)
        if plan.ops[live] != ("true",) or t.low < 48 or t.high > 57:
            raise ValueError("Każdy piksel musi zwracać dokładnie dwie cyfry ASCII.")
    # Wykonanie bez statusu tylko po wykluczeniu dzielenia przez zero w całym planie.
    for op, *args in plan.ops:
        if op in ("/", "%") and plan.type(args[1]).low < 1:
            raise ValueError("Dzielnik musi być zawsze dodatni.")
    try:
        return Raster(plan).export(source)
    except RecursionError as exc:
        raise ValueError("Za głęboki graf w eksperymencie Lab 04. Użyj raster AIM 7.") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "north.aim")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() != ".onnx":
            raise ValueError("Podaj wyjście .onnx.")
        raw = compile_raster(args.source.read_text("utf-8"), args.source.parent)
        with args.output.open("xb") as target:
            target.write(raw)
        print(f"{args.output} ({len(raw)} B)")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"raster: {exc}\n")
