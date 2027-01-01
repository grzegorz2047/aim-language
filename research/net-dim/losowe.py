"""Losowe sieci ze zmiennymi wymiarami. Program AIM porównujemy z oryginałem bez udziału verify.

  python research/net-dim/losowe.py [LICZBA] [ZIARNO]

Każdą przyjętą sieć potem psujemy: w samej wersji do tłumaczenia albo tak samo w niej i w programie.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import onnxruntime as ort

from aim_lang.net.build import shapes_in
from aim_lang.net.convert import translate
from aim_lang.net.limits import DEFAULT
from aim_lang.net.origin import check_structure, compare_origin
from aim_lang.net.sizes import resize
from aim_lang.net.verify import compare, structure


class Builder:
    """Sieć o wejściu [N, T, K]. Bieżąca wartość ma zawsze wymiary (N, T, width)."""

    def __init__(self, rng, width):
        self.rng, self.width, self.number = rng, width, 0
        self.nodes, self.weights, self.described = [], {}, []
        self.current, self.sizes = "x", {}

    def op(self, kind, *args, **attrs):
        self.number += 1
        out = f"/v{self.number}/{kind}_output_0"
        self.nodes.append(helper.make_node(kind, list(args), [out], **attrs))
        return out

    def fixed(self, value):
        """Waga albo osobne działanie Constant, tak jak w plikach z różnych programów."""
        value = np.asarray(value)
        if self.rng.random() < .5:
            return self.op("Constant", value=numpy_helper.from_array(value))
        self.number += 1
        name = f"w{self.number}"
        self.weights[name] = value
        return name

    def floats(self, *shape):
        return self.fixed(np.random.default_rng(self.rng.randrange(1 << 30)).normal(size=shape).astype(np.float32))

    def size(self, axis):
        """Liczba z wymiaru bieżącej wartości, czasem odczytana okrężną drogą."""
        source = self.current
        if self.rng.random() < .3:
            source = self.op(self.rng.choice(["Relu", "Neg", "Sign", "Exp"]), source)
        shape = self.op("Shape", source)
        how = self.rng.random()
        if how < .5:
            return self.op("Gather", shape, self.fixed(np.int64(axis)), axis=0)
        if how < .8:
            part = self.op("Slice", shape, self.fixed([axis]), self.fixed([axis + 1]))
            return self.op("Squeeze", part, self.fixed([0]))
        whole = self.op("Size", source)
        rest = self.op("Mul", *(self.op("Gather", shape, self.fixed(np.int64(i))) for i in range(3) if i != axis))
        return self.op("Div", whole, rest)

    def lifted(self, scalar):
        return self.op("Unsqueeze", scalar, self.fixed([0]))

    def reshape(self):
        """Podział ostatniej osi na części i powrót, z kształtem liczonym z wejścia."""
        n, t = self.lifted(self.size(0)), self.lifted(self.size(1))
        parts = self.rng.choice([d for d in range(1, self.width + 1) if self.width % d == 0])
        split = self.op("Concat", n, t, self.fixed([parts]), self.fixed([self.width // parts]), axis=0)
        x = self.op("Reshape", self.current, split)
        x = self.op(self.rng.choice(["Softmax", "Tanh", "Relu"]), self.op("Transpose", x, perm=[0, 2, 1, 3]))
        back = self.op("Concat", n, t, self.fixed([self.rng.choice([-1, self.width])]), axis=0)
        self.current = self.op("Reshape", self.op("Transpose", x, perm=[0, 2, 1, 3]), back)

    def positions(self):
        """Tabela z numerów pozycji, dodana do każdego przykładu."""
        rng, steps = self.rng, self.op("Range", self.fixed(np.int64(0)), self.size(1), self.fixed(np.int64(1)))
        if rng.random() < .3:
            last = self.op("Sub", self.size(1), self.fixed(np.int64(1)))
            steps = self.op(rng.choice(["Sub", "Min", "Max"]), last, steps)
        if rng.random() < .3:
            steps = self.op("Mod", steps, self.fixed(np.int64(rng.randint(2, 5))))
        angle = self.op("Mul", self.op("Unsqueeze", self.op("Cast", steps, to=T.FLOAT), self.fixed([1])),
                        self.floats(1, self.width))
        table = self.op(rng.choice(["Sin", "Cos", "Atan", "Exp", "Abs", "Sign"]), angle)
        if rng.random() < .4:
            table = self.op(rng.choice(["Add", "Mul"]), table, self.op(rng.choice(["Cos", "Sin"]), angle))
        self.current = self.op("Add", self.current, table)

    def scale(self):
        value = self.op("Cast", self.size(self.rng.choice([0, 1])), to=T.FLOAT)
        value = self.op(self.rng.choice(["Sqrt", "Log", "Identity", "Sin"]), self.op("Add", value, self.fixed(np.float32(1))))
        self.current = self.op(self.rng.choice(["Mul", "Div"]), self.current, value)

    def mask(self):
        """Wagi zależne od pozycji, wybrane przez porównanie i Where."""
        rng, t = self.rng, self.size(1)
        steps = self.op("Range", self.fixed(np.int64(0)), t, self.fixed(np.int64(1)))
        half = self.op("Div", t, self.fixed(np.int64(2)))
        test = self.op(rng.choice(["Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Equal"]), steps, half)
        if rng.random() < .4:
            test = self.op("Not", test)
        filled = self.op("ConstantOfShape", self.lifted(t), value=numpy_helper.from_array(np.float32([rng.random()])))
        value = self.op("Where", test, filled, self.fixed(np.float32(rng.random() + 1)))
        self.current = self.op("Mul", self.current, self.op("Unsqueeze", value, self.fixed([1])))

    def last(self):
        """Odczyt ostatniej pozycji przez indeks policzony z długości i dodanie jej do wszystkich."""
        index = self.op("Sub", self.size(1), self.fixed(np.int64(1)))
        self.current = self.op("Add", self.current, self.op("Gather", self.current, self.lifted(index), axis=1))

    def spread(self):
        shape = self.op("Concat", self.lifted(self.size(1)), self.fixed([self.width]), axis=0)
        value = self.op("Cast", self.size(1), to=T.FLOAT)
        table = self.op("Expand", value, shape) if self.rng.random() < .5 else self.op("Tile", self.op(
            "Reshape", value, self.fixed([1, 1])), shape)
        self.current = self.op("Add", self.current, table)

    def choice(self):
        """Warunek if na danych. Gałęzie sięgają po liczbę policzoną z rozmiaru w głównym grafie."""
        value = self.op("Cast", self.size(1), to=T.FLOAT)
        limit = self.fixed(np.float32(self.rng.uniform(-1, 3)))
        top = self.op("ReduceMax", self.current, keepdims=0)
        test = self.op(self.rng.choice(["Less", "LessOrEqual", "Greater", "GreaterOrEqual"]), top, limit)
        branches = []
        for name in ("then", "else"):
            first, last = f"{test}_{name}_1", f"{test}_{name}_2"
            steps = [helper.make_node(self.rng.choice(["Add", "Mul", "Div"]), [self.current, value], [first]),
                     helper.make_node(self.rng.choice(["Tanh", "Relu", "Neg"]), [first], [last])]
            branches.append(helper.make_graph(steps, name, [], [helper.make_tensor_value_info(
                last, T.FLOAT, self.rng.choice([None, ["N", "T", self.width]]))]))
        self.current = self.op("If", test, then_branch=branches[0], else_branch=branches[1])

    def plain(self):
        if self.rng.random() < .5:
            width = self.rng.randint(1, 6)
            self.current, self.width = self.op("MatMul", self.current, self.floats(self.width, width)), width
        else:
            self.current = self.op(self.rng.choice(["Relu", "Tanh", "Sigmoid", "Softmax", "Abs"]), self.current)

    def finish(self):
        """Opisy wyników pośrednich z nazwami zamiast liczb, tak jak zapisują je programy uczące."""
        for node in self.nodes:
            if node.op_type == "MatMul" and self.rng.random() < .5:
                self.described.append(helper.make_tensor_value_info(node.output[0], T.FLOAT, ["N", None, "inna"]))
        self.nodes.append(helper.make_node("Mul", [self.current, "x0"], ["y"]))
        self.weights["x0"] = np.float32(.5)
        used = {name for node in self.nodes for inner in (node, *(n for a in node.attribute for n in a.g.node))
                for name in inner.input} | {"y"}
        self.nodes = [node for node in self.nodes if node.output[0] in used]


def network(rng):
    width = rng.randint(1, 6)
    b = Builder(rng, width)
    b.plain()
    for _ in range(rng.randint(1, 4)):
        rng.choice([b.reshape, b.positions, b.scale, b.mask, b.last, b.spread, b.plain, b.choice])()
    b.finish()
    names = rng.choice([("N", "T"), ("N", "N"), (None, "T"), ("batch size", "seq.len")])
    graph = helper.make_graph(
        b.nodes, "losowa", [helper.make_tensor_value_info("x", T.FLOAT, [*names, width])],
        [helper.make_tensor_value_info("y", T.FLOAT, [names[0], rng.choice([None, "T"]), b.width])],
        [numpy_helper.from_array(np.asarray(v), k) for k, v in b.weights.items()], value_info=b.described)
    n, t = rng.choice([1, 2, 3, 5]), rng.choice([1, 2, 3, 7, 16])
    if names[0] == names[1]:
        t = n
    pairs = {names[0] or "x:0": n, names[1]: t}
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", rng.choice([13, 15, 17, 18, 21]))],
                             ir_version=8), pairs, (n, t, width)


def outputs(model, samples, optimize):
    """Zwykłe uruchomienie na jednym wątku, bez funkcji z AIM."""
    options = ort.SessionOptions()
    options.log_severity_level = 4
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    if not optimize:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return [(y.dtype.str, y.shape, y.tobytes()) for x in samples for y in session.run(None, {"x": x})]


def spoil(rng, sized, program):
    """Jedna zmiana. Zwraca jej nazwę albo None, gdy w tej sieci nie ma czego zepsuć."""
    graph = sized.model.graph
    made = {node.output[0] for node in sized.source.graph.node}
    ready = [i for i, tensor in enumerate(graph.initializer) if tensor.name in made]
    kind = rng.choice(["stała w obu", "stała w obu", "zgubione działanie", "zamienione działanie", "zbędna waga"])
    if kind == "stała w obu":
        if not ready:
            return None
        tensor = graph.initializer[rng.choice(ready)]
        value = numpy_helper.to_array(tensor).copy()
        i = rng.randrange(value.size)
        old = value.flat[i]
        value.flat[i] = ~old if value.dtype == bool else old + 1 if value.dtype.kind == "i" else np.nextafter(
            old, np.float32(9))
        raw = numpy_helper.to_array(tensor).tobytes()
        twins = [t for t in program.graph.initializer if numpy_helper.to_array(t).tobytes() == raw
                 and list(t.dims) == list(tensor.dims)]
        for target in (tensor, *twins):
            target.CopyFrom(numpy_helper.from_array(value, target.name))
    elif kind == "zgubione działanie":
        i = rng.randrange(len(graph.node))
        lost = graph.node[i]
        if lost.output[0] == "y" or not lost.input:
            return None
        for node in graph.node[i + 1:]:
            node.input[:] = [lost.input[0] if name == lost.output[0] else name for name in node.input]
        del graph.node[i]
    elif kind == "zamienione działanie":
        node = rng.choice(graph.node)
        node.op_type = "Sub" if node.op_type == "Add" else "Add"
    else:
        graph.initializer.append(numpy_helper.from_array(np.float32([1]), "nowa"))
    return kind


def examine(seed):
    rng = random.Random(seed)
    model, pairs, shape = network(rng)
    original = onnx.ModelProto.FromString(model.SerializeToString())
    try:
        sized = resize(pairs, model, DEFAULT)
        check_structure(sized, pairs)
        with shapes_in(sized.model, sized.shapes) as shaped:
            _, _, program, _ = translate(shaped, "losowa")
        checked = structure(sized.model, program)["exact"] and compare(sized.model, program)["exact"]
        report = compare_origin(sized, program, None, True, True)
    except ValueError as exc:
        return "odmowa: " + re.sub("'[^']*'|[0-9]+", "…", str(exc))[:160], None, None
    data = np.random.default_rng(seed)
    samples = [data.normal(size=shape, scale=scale).astype(np.float32) for scale in (.01, 1, 1, 30, 1000)]
    for dim, size in zip(original.graph.input[0].type.tensor_type.shape.dim, shape):
        dim.dim_value = size
    fast, plain = (outputs(original, samples, on) == outputs(program, samples, on) for on in (True, False))
    if not checked or not plain or not report["layers"]["exact"] or not report["untouched"]["plain"]["exact"]:
        return "BŁĄD: różnica bez optymalizacji", None, None
    if not report["final"]["exact"]:
        # ONNX Runtime nie zastępuje stałą Size ani dwóch porównań sprzed opsetu 16, bo nie zna ich kształtu.
        left = {"Size"} | ({"LessOrEqual", "GreaterOrEqual"} if original.opset_import[0].version < 16 else set())
        reason = "odmowa" if left & {node.op_type for node in original.graph.node} else "BŁĄD"
        return f"{reason}: różnica tylko po optymalizacji, rozmiary w oryginale nie stały się stałymi", None, None
    if not fast:
        return "BŁĄD: verify mówi, że zgodne, a wyniki są inne", None, None
    ready = {**sized.precomputed, "untouched": report["untouched"]["optimized"]}
    kind = spoil(rng, sized, program)
    if kind is None:
        return "zgodne", ready, None
    try:
        check_structure(sized, pairs)
        noticed = not compare_origin(sized, program, None, True, True)["exact"]
    except (ValueError, KeyError):
        noticed = True
    return "zgodne", ready, (kind, noticed)


def main():
    count, first = (int(v) for v in (*sys.argv[1:], *("1500", "0")[len(sys.argv) - 1:]))
    results, faults, values, gaps = Counter(), Counter(), Counter(), []
    with ProcessPoolExecutor(3) as pool:
        for seed, (result, ready, fault) in enumerate(pool.map(examine, range(first, first + count), chunksize=20), first):
            results[result] += 1
            if result != "zgodne" and results[result] == 1:
                print(f"  ziarno {seed}: {result}", flush=True)
            if ready:
                values.update(stałe=len(ready["values"]), ułamkowe=len(ready["floats"]),
                              usunięte=ready["removed_operations"], z_rozmiarami=bool(ready["values"]))
                if not ready["untouched"]["exact"]:
                    gaps.append(ready["untouched"]["max_relative"])
            if fault:
                faults[fault] += 1
                if not fault[1]:
                    print(f"  ziarno {seed}: NIE WYKRYTO, {fault[0]}", flush=True)
    for name, counter in (("Sieci", results), ("Policzone z góry", values), ("Uszkodzenia (rodzaj, wykryte)", faults)):
        print(name)
        for key, number in counter.most_common():
            print(f"  {number}: {key}")
    print(f"Nietknięty plik z optymalizacją dał inne bity w {len(gaps)} zgodnych sieciach, "
          f"względnie najwyżej {max(gaps, default=0):.2g}, mediana {sorted(gaps)[len(gaps) // 2] if gaps else 0:.2g}")
    return any(key.startswith("BŁĄD") for key in results) or any(not noticed for _, noticed in faults)


if __name__ == "__main__":
    raise SystemExit(main())
