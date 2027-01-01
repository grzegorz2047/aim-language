"""Losowe sieci z if i jednym wyjściem: czy kontrola po optymalizacji nie odrzuca dobrych sieci, a przyjęte dają te same bity.

  python research/net-wyjscia/jeden_if.py [LICZBA] [PIERWSZE_ZIARNO]

Wyniki liczymy bez udziału verify, na 60 danych od 0,1 do 30 000, w zwykłym użyciu ONNX Runtime.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import random
import re
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import aim  # noqa: E402
from aim_lang.net.verify import make_session  # noqa: E402

UNARY = ["Relu", "Tanh", "Sigmoid", "Neg", "Abs", "Identity"]


class Output(io.StringIO):
    def reconfigure(self, **kwargs):
        pass


def cli(*args):
    out, err = Output(), Output()
    sys.argv = ["aim", *map(str, args)]
    with redirect_stdout(out), redirect_stderr(err):
        try:
            aim.main()
            code = 0
        except SystemExit as exc:
            code = exc.code or 0
    return code, out.getvalue(), err.getvalue()


def network(rng):
    """Sieć z jednym lub dwoma if. Gałęzie mają działania, które ONNX Runtime łączy, także na f16."""
    data = np.random.default_rng(rng.randrange(1 << 30))
    kind = rng.choice([TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.FLOAT16, TensorProto.DOUBLE])
    dtype = helper.tensor_dtype_to_np_dtype(kind)
    shape = [2, 3, 4][-rng.choice([2, 3, 3]):]
    last = len(shape) - 1
    weights = {"limit": np.array(rng.choice([0, .5, -1]), dtype), "k": np.array(1.5, dtype),
               "shared": data.normal(size=(4, 4)).astype(dtype), "flat": np.int64([-1, 4]), "full": np.int64(shape)}
    names = iter(range(1 << 20))

    def weight(*size):
        name = f"w{next(names)}"
        weights[name] = data.normal(size=size).astype(dtype)
        return name

    def op(nodes, kind, args, **attributes):
        name = f"t{next(names)}"
        nodes.append(helper.make_node(kind, args, [name], **attributes))
        return name

    def step(nodes, x, visible):
        what = rng.choice(["MatMul", "MatMul", "Gemm", "jedno", "jedno", "dwa", "stała", "Transpose", "Reshape", "Cast",
                           "średnia", "Softmax", "suma"])
        if what == "MatMul":
            product = op(nodes, "MatMul", [x, rng.choice([weight(4, 4), "shared"])])
            return op(nodes, "Add", [product, weight(4)])
        if what == "Gemm" and last == 1:
            return op(nodes, "Gemm", [x, weight(4, 4), weight(4)])
        if what == "dwa":
            return op(nodes, rng.choice(["Add", "Mul", "Sub", "Max"]), [x, rng.choice(visible)])
        if what == "stała":  # Działanie na samych wagach ONNX Runtime liczy z góry.
            return op(nodes, "Mul", [x, op(nodes, "Add", [weight(4), "k"])])
        if what == "Transpose":
            order = [*range(last - 1), last, last - 1]
            inner = op(nodes, rng.choice(["Relu", "Identity"]), [op(nodes, "Transpose", [x], perm=order)])
            return op(nodes, "Transpose", [inner], perm=order)
        if what == "Reshape":
            inner = op(nodes, rng.choice(["Tanh", "Neg"]), [op(nodes, "Reshape", [x, "flat"])])
            return op(nodes, "Reshape", [inner, "full"])
        if what == "Cast":
            other = rng.choice([TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16])
            return op(nodes, "Cast", [op(nodes, "Relu", [op(nodes, "Cast", [x], to=other)])], to=kind)
        if what == "średnia":
            return op(nodes, "Sub", [x, op(nodes, "ReduceMean", [x], axes=[last])])
        if what == "Softmax":
            return op(nodes, "Softmax", [x], axis=last)
        if what == "suma":
            return op(nodes, "Add", [op(nodes, "Relu", [x]), x])
        return op(nodes, rng.choice(UNARY), [x])

    nodes, visible = [], ["x"]
    for _ in range(rng.randint(1, 4)):
        visible.append(step(nodes, visible[-1], visible))
    for _ in range(rng.choice([1, 1, 2])):
        top = op(nodes, "ReduceMax", [rng.choice(visible)], keepdims=0)
        test = op(nodes, rng.choice(["Greater", "Less", "LessOrEqual"]), [top, "limit"])
        branches = []
        for side in ("then", "else"):
            inner, x, seen = [], rng.choice(visible), list(visible)
            for _ in range(rng.randint(1, 5)):
                x = step(inner, x, seen)
                seen.append(x)
            branches.append(helper.make_graph(inner, side, [], [onnx.ValueInfoProto(name=x)]))
        visible.append(op(nodes, "If", [test], then_branch=branches[0], else_branch=branches[1]))
        visible.append(step(nodes, visible[-1], visible))
    needed, kept = {visible[-1]}, []
    for node in reversed(nodes):
        if node.output[0] in needed:
            needed.update(node.input, *(inner.input for a in node.attribute if a.type == a.GRAPH for inner in a.g.node))
            kept.append(node)
    graph = helper.make_graph(
        kept[::-1], "g", [helper.make_tensor_value_info("x", kind, shape)],
        [helper.make_tensor_value_info(visible[-1], kind, shape)],
        [numpy_helper.from_array(value, name) for name, value in weights.items() if name in needed])
    return helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", rng.choice([13, 15, 17]))]), dtype


def examine(seed):
    model, dtype = network(random.Random(seed))
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        onnx.save(model, folder / "m.onnx")
        code, out, err = cli("convert", folder / "m.onnx", "-o", folder / "p.aim", "--json")
        if code:
            reason = json.loads(out)["error"] if out else err
            return f"odmowa {code}: " + re.sub(r"'[^']*'|\d+", "…", reason.strip())[:150]
        code, _, err = cli("build", folder / "p.aim")
        if code:
            return f"BŁĄD build: {err}"
        built = onnx.load(folder / "p.onnx")
        left, right = make_session(model), make_session(built)
        data = np.random.default_rng(seed)
        for scale in (.1, 1, 10, 1e3, 3e4):
            for _ in range(12):
                x = (data.normal(size=left.get_inputs()[0].shape) * scale).clip(-6e4, 6e4).astype(dtype)
                a, b = (s.run(None, {s.get_inputs()[0].name: x})[0] for s in (left, right))
                if (a.dtype, a.shape, a.tobytes()) != (b.dtype, b.shape, b.tobytes()):
                    return "BŁĄD: inne bity"
        return "zgodne"


def main():
    count, first = (int(v) for v in (*sys.argv[1:], *("3000", "0")[len(sys.argv) - 1:]))
    found, example = Counter(), {}
    with ProcessPoolExecutor(3) as pool:
        for seed, result in enumerate(pool.map(examine, range(first, first + count), chunksize=20), first):
            found[result] += 1
            example.setdefault(result, seed)
    for result, number in found.most_common():
        print(f"{number}: {result} (pierwsze ziarno {example[result]})")
    return any(result.startswith("BŁĄD") or "inaczej optymalizuje" in result for result in found)


if __name__ == "__main__":
    raise SystemExit(main())
