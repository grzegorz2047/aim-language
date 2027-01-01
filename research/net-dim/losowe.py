"""Losowe sieci ze zmiennymi wymiarami. Program AIM porównujemy z oryginałem bez udziału verify.

  python research/net-dim/losowe.py [LICZBA] [ZIARNO]

Przyjęta sieć musi dać te same bity na 205 własnych wejściach i mieć tę samą postać po optymalizacji.
Każdą przyjętą sieć potem psujemy: w samej wersji do tłumaczenia albo tak samo w niej i w programie.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import onnxruntime as ort

from aim_lang.net.build import shapes_in
from aim_lang.net.convert import translate
from aim_lang.net.limits import DEFAULT
from aim_lang.net.origin import check_optimized, check_structure, compare_origin
from aim_lang.net.sizes import resize
from aim_lang.net.verify import compare, structure

EXTRA = 200  # Dodatkowe wejścia, których verify nie widzi.


class Builder:
    """Sieć o wejściu [N, T, K]. Bieżąca wartość ma zawsze wymiary (N, T, width)."""

    def __init__(self, rng, width):
        self.rng, self.width, self.number = rng, width, 0
        self.nodes, self.weights, self.described = [], {}, []
        self.current, self.sizes_allowed = "x", True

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
        if how < .93 or not self.sizes_allowed:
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
        steps = self.op("Cast", steps, to=T.FLOAT)
        # Pozycja jako ułamek długości. ONNX Runtime zamienia (1/n)*t na t/n, a wersja 1.20 przerywa na tym
        # cały proces już przy otwieraniu samego oryginału.
        if rng.random() < .2 and not ort.__version__.startswith("1.20."):
            part = self.op("Div", self.fixed(np.float32(1)), self.op("Cast", self.size(1), to=T.FLOAT))
            steps = self.op("Mul", *rng.sample([part, steps], 2))
        angle = self.op("Mul", self.op("Unsqueeze", steps, self.fixed([1])), self.floats(1, self.width))
        table = self.op(rng.choice(["Sin", "Cos", "Atan", "Exp", "Abs", "Sign"]), angle)
        if rng.random() < .4:
            table = self.op(rng.choice(["Add", "Mul"]), table, self.op(rng.choice(["Cos", "Sin"]), angle))
        self.current = self.op("Add", self.current, table)

    def chosen(self, yes, no):
        """Ułamek wybrany przez rozmiar. Where nie jest działaniem AIM, więc wynik trafia do wag."""
        return self.op("Where", self.op("Less", self.size(0), self.fixed(np.int64(4))), self.fixed(np.float32(yes)),
                       self.fixed(np.float32(no)))

    def reciprocals(self):
        """Dwa dzielenia, z których ONNX Runtime może połączyć z mnożeniem tylko jedno."""
        square = self.op("Mul", self.current, self.current)
        one = self.chosen(1, 1.37) if self.rng.random() < .7 else self.fixed(np.float32(1))
        parts = [self.op("Div", top, self.op("Add", square, self.fixed(np.float32(self.rng.random() + .5))))
                 for top in (self.fixed(np.float32(1)), one)]
        self.current = self.op("Mul", *self.rng.sample(parts, 2))

    def regrouped(self):
        """Podział na wiersze, których liczbę daje dzielenie liczb całkowitych.

        ONNX Runtime zamienia (1/n)*k na k/n, więc wychodzi mu inny kształt. Próby widzą to rzadko, bo wynik jest
        ograniczony z dołu. Podział nie zawsze pasuje do liczby elementów i wtedy jest odmowa.
        """
        part = self.op("Div", self.fixed(np.int64(1)), self.size(0))
        rows = self.op("Mul", part, self.fixed(np.int64(self.rng.randint(2, 7))))
        rows = self.op("Add", rows, self.fixed(np.int64(self.rng.choice([1, 1, 2]))))
        parts = self.op("Reshape", self.current, self.op("Concat", self.lifted(rows), self.fixed([-1]), axis=0))
        top = self.op("ReduceMax", self.op("ReduceSum", parts, self.fixed([1]), keepdims=0), keepdims=0)
        self.current = self.op("Add", self.current, self.op("Max", top, self.fixed(np.float32(3000))))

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
            inner, steps = value, []
            if self.rng.random() < .5:  # Stała, która po optymalizacji powstaje dopiero w gałęzi.
                inner = f"{test}_{name}_0"
                steps = [helper.make_node("Sqrt", [value], [inner])]
            steps += [helper.make_node(self.rng.choice(["Add", "Mul", "Div"]), [self.current, inner], [first]),
                     helper.make_node(self.rng.choice(["Tanh", "Relu", "Neg", "Softmax", "LeakyRelu"]), [first], [last])]
            branches.append(helper.make_graph(steps, name, [], [helper.make_tensor_value_info(
                last, T.FLOAT, self.rng.choice([None, ["N", "T", self.width]]))]))
        self.current = self.op("If", test, then_branch=branches[0], else_branch=branches[1])
        if self.rng.random() < .5:  # Rozmiar odczytany z wyniku warunku.
            self.scale()

    def scaled_conv(self):
        """Splot, za którym stoi liczba z rozmiaru. ONNX Runtime wlicza ją w wagi, jeśli uzna ją za stałą."""
        channels = self.rng.randint(1, 5)
        x = self.op("Transpose", self.current, perm=[0, 2, 1])
        bias = [self.floats(channels)] if self.rng.random() < .5 else []
        x = self.op("Conv", x, self.floats(channels, self.width, 1), *bias)
        factor = self.op("Cast", self.size(self.rng.choice([0, 1])), to=T.FLOAT)
        x = self.op(self.rng.choice(["Mul", "Add", "Div"]), x, factor)
        if self.rng.random() < .3:
            x = self.op("Mul", x, self.fixed(np.float32(self.rng.random() + .1)))
        self.current, self.width = self.op("Transpose", x, perm=[0, 2, 1]), channels

    def sign_of_zero(self):
        """Dzielenie przez różnicę z zerem policzonym z rozmiaru, czuły na znak zera."""
        axis = self.rng.choice([0, 1])
        size = self.size(axis)
        zero = self.op("Cast", self.op("Sub", size, self.size(axis)), to=T.FLOAT)
        shifted = self.op("Add", self.current, self.fixed(np.float32(.3)))  # Bez 0/0 w próbach.
        x = self.op(self.rng.choice(["Add", "Sub"]), self.op("Neg", shifted), zero)
        one, low, high = (self.fixed(np.float32(v)) for v in (1, -10, 10))
        self.current = self.op("Clip", self.op("Div", one, x), low, high)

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


def chain(rng):
    """Łańcuch Conv, MatMul, Gemm i BatchNormalization przepleciony liczbami z rozmiaru i zwykłymi stałymi.

    Właśnie takie sąsiedztwa ONNX Runtime łączy w jedno działanie, więc liczy się kolejność jego kroków.
    """
    b, conv, wide = Builder(rng, 1), rng.random() < .5, rng.randint(1, 3)
    shape = [3, wide, 3, 3] if conv else [3, wide]
    b.sizes_allowed = False
    spread = [wide, 1, 1] if conv else [wide]

    def scalar():
        value = b.op("Cast", b.size(0), to=T.FLOAT)
        how = rng.randrange(5)
        if how == 4:
            value = b.chosen(rng.choice([0, 1, rng.random() + .1]), 2)
        elif how < 2:
            value = b.op("Sub" if how else "Div", value, b.fixed(np.float32(3)))  # Równo 0 albo 1.
        elif how == 2:
            value = b.op(rng.choice(["Sqrt", "Log", "Sin"]), value)
        return b.op("Mul", value, b.floats(*spread)) if rng.random() < .4 else value

    # ONNX Runtime powtarza łączenie ograniczoną liczbę razy, dlatego część łańcuchów jest dłuższa.
    for _ in range(rng.randint(2, 7) if rng.random() < .7 else rng.randint(12, 24)):
        how, x = rng.random(), b.current
        if how < .3 and conv:
            b.current = b.op("Conv", x, b.floats(wide, wide, 1, 1), *([b.floats(wide)] if rng.random() < .5 else []))
        elif how < .3:
            b.current = (b.op("MatMul", x, b.floats(wide, wide)) if rng.random() < .5 else
                         b.op("Gemm", x, b.floats(wide, wide), b.floats(wide)))
        elif how < .38 and conv:
            ones = [b.fixed(np.random.default_rng(rng.randrange(1 << 30)).uniform(.1, 2, wide).astype(np.float32))
                    for _ in range(4)]
            b.current = b.op("BatchNormalization", x, *ones)
        elif how < .48:
            b.current = b.op(rng.choice(["Relu", "Identity", "Neg", "Abs", "Sigmoid", "Tanh"]), x)
        else:
            other = scalar() if rng.random() < .6 else b.floats(*rng.choice([[], [1], spread])) if rng.random() < .7 \
                else b.fixed(np.float32(rng.choice([0, 1])))
            kind = rng.choice(["Mul", "Add", "Sub", "Div", "Mul", "Add"])
            args = [other, x] if kind in ("Mul", "Add") and rng.random() < .3 else [x, other]
            b.current = b.op(kind, *args)
    b.nodes.append(helper.make_node("Add", [b.current, "x"], ["y"]))
    used = {name for node in b.nodes for name in node.input} | {"y"}
    while any(node.output[0] not in used for node in b.nodes):
        b.nodes = [node for node in b.nodes if node.output[0] in used]
        used = {name for node in b.nodes for name in node.input} | {"y"}
    graph = helper.make_graph(
        b.nodes, "losowa", [helper.make_tensor_value_info("x", T.FLOAT, ["N", *shape[1:]])],
        [helper.make_tensor_value_info("y", T.FLOAT, ["N", *shape[1:]])],
        [numpy_helper.from_array(np.asarray(v), k) for k, v in b.weights.items() if k in used])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", rng.choice([13, 17, 21]))],
                             ir_version=8), {"N": 3}, tuple(shape)


def branchy(rng):
    """Kształt liczony z długości, a potem if. Liczby f16 albo obraz ze splotami i poolingiem.

    ONNX Runtime daje wtedy czasem tę samą nazwę wynikowi w gałęzi i poza nią.
    """
    b, half = Builder(rng, 1), rng.random() < .5
    kind, dtype = (T.FLOAT16, np.float16) if half else (T.FLOAT, np.float32)
    n, wide = rng.choice([1, 2, 4, 5]), rng.choice([8, 16])

    def floats(*shape):
        name = f"c{len(b.weights)}"  # Zawsze waga, bo AIM nie przyjmuje stałej zapisanej w gałęzi.
        b.weights[name] = np.random.default_rng(rng.randrange(1 << 30)).normal(size=shape).astype(dtype)
        return name

    def grouped(*rest):
        size = b.op("Gather", b.op("Shape", b.current), b.fixed(np.int64(0)))
        b.current = b.op("Reshape", b.current, b.op("Concat", b.lifted(size), b.fixed(list(rest)), axis=0))

    def conv(channels):
        b.current = b.op("Conv", b.current, floats(wide, channels, 3, 3), pads=[1] * 4)
        if rng.random() < .6:
            b.current = b.op(rng.choice(["MaxPool", "AveragePool"]), b.current, kernel_shape=[3, 3], pads=[1] * 4)

    def simple(depth):
        for _ in range(depth):
            how = rng.choice(["Add", "Mul", "Relu", "Abs", "Neg"])
            b.current = b.op(how, b.current, *([floats()] if how in ("Add", "Mul") else []))

    inner = rng.choice([[1], [1, 1]]) if half else [1, 8, 8]
    grouped(*inner)
    if half:
        simple(rng.randint(0, 2))
    else:
        conv(1)
    for _ in range(rng.randint(1, 2)):
        test = b.op("Greater", b.op(rng.choice(["ReduceSum", "ReduceMax"]), b.current, keepdims=0), floats())
        start, outside, branches = b.current, b.nodes, []
        for name in ("then", "else"):
            b.current, b.nodes = start, []
            if not half and rng.random() < .8:
                conv(wide)
            simple(rng.randint(1, 2))
            branches.append(helper.make_graph(b.nodes, name, [], [helper.make_tensor_value_info(b.current, kind, None)]))
        b.nodes = outside
        b.current = b.op("If", test, then_branch=branches[0], else_branch=branches[1])
    last = inner if half else [wide, 8, 8]
    if rng.random() < .5:
        last = [int(np.prod(last))]
        grouped(rng.choice([-1, *last]))
    b.finish()
    b.weights["x0"] = dtype(.5)
    shape = (n,) if half else (n, 64)
    graph = helper.make_graph(b.nodes, "losowa", [helper.make_tensor_value_info("x", kind, ["N", *shape[1:]])],
                              [helper.make_tensor_value_info("y", kind, ["N", *last])],
                              [numpy_helper.from_array(np.asarray(v), k) for k, v in b.weights.items()])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", rng.choice([14, 17, 18, 21]))],
                             ir_version=8), {"N": n}, shape


def network(rng):
    how = rng.random()
    if how < .4:
        return chain(rng)
    if how < .5:
        return branchy(rng)
    width = rng.randint(1, 6)
    b = Builder(rng, width)
    b.plain()
    for _ in range(rng.randint(1, 4)):
        rng.choice([b.reshape, b.positions, b.scale, b.mask, b.last, b.spread, b.plain, b.choice, b.scaled_conv,
                    b.sign_of_zero, b.reciprocals, b.regrouped])()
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


def element(value):
    return helper.tensor_dtype_to_np_dtype(value.type.tensor_type.elem_type)


def separate(branch, prefix):
    """Odróżnij nazwy z gałęzi od nazw spoza niej. ONNX Runtime sam ich nie odróżnia, gdy zapisuje sieć."""
    kept = list({tensor.name: tensor for tensor in branch.initializer}.values())
    other = onnx.GraphProto(initializer=kept)
    branch.ClearField("initializer")
    branch.initializer.extend(other.initializer)
    own = {t.name for t in branch.initializer} | {name for node in branch.node for name in node.output if name}
    for item in (*branch.initializer, *branch.output, *branch.value_info):
        item.name = prefix + item.name if item.name in own else item.name
    for node in branch.node:
        for names in (node.input, node.output):
            names[:] = [prefix + name if name in own else name for name in names]


def optimized_form(model):
    """Skrót całej sieci po optymalizacji. Równe skróty to te same działania na tych samych liczbach."""
    def digest(*parts):
        return sha256(repr(parts).encode()).hexdigest()

    def tensor(value):
        return digest(value.data_type, tuple(value.dims), numpy_helper.to_array(value).tobytes())

    def visit(graph, scope):
        scope = {**scope, **{t.name: tensor(t) for t in graph.initializer}}
        for node in graph.node:
            attrs = {a.name: visit(a.g, scope) if a.type == a.GRAPH else tensor(a.t) if a.type == a.TENSOR
                     else helper.get_attribute_value(a) for a in node.attribute}
            if node.domain in ("", "ai.onnx"):  # ONNX Runtime czasem dopisuje wartości domyślne.
                known = onnx.defs.has(node.op_type, opset)
                for name, attr in onnx.defs.get_schema(node.op_type, opset).attributes.items() if known else ():
                    if attr.default_value.type:
                        attrs.setdefault(name, helper.get_attribute_value(attr.default_value))
            args = [scope.get(name, "") for name in node.input]
            if node.op_type == "Reshape" and node.output[0] in sizes:  # Ten sam wymiar bywa zapisany liczbą albo jako -1.
                args[1] = sizes[node.output[0]]
            key = digest(node.domain, node.op_type, sorted(attrs.items()), args)
            scope.update({name: digest(key, i) for i, name in enumerate(node.output)})
        return [scope[v.name] for v in graph.output]

    def load(model, path=None):
        options = ort.SessionOptions()
        options.log_severity_level = 4
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        if path:
            options.optimized_model_filepath = str(path)
        return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])

    with TemporaryDirectory() as folder:
        path = Path(folder) / "siec.onnx"
        load(model, path)
        result = onnx.load(path)
    opset = next(v.version for v in result.opset_import if v.domain in ("", "ai.onnx"))
    graph, probed = result.graph, onnx.ModelProto.FromString(result.SerializeToString())
    fixed = {t.name for t in graph.initializer}  # Kształt liczony w trakcie to zawsze różnica.
    names = [node.output[0] for node in graph.node if node.op_type == "Reshape" and node.input[1] in fixed]
    probed.graph.output.extend(onnx.ValueInfoProto(name=name) for name in names)
    for number, node in enumerate(probed.graph.node):
        for attr in node.attribute if node.op_type == "If" else ():
            separate(attr.g, f"{number} {attr.name} ")
    shape = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
    found = load(probed).run(names, {graph.input[0].name: np.ones(shape, element(graph.input[0]))}) if names else ()
    sizes = {name: value.shape for name, value in zip(names, found)}
    return visit(graph, {graph.input[0].name: "wejście"})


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
            old, old.dtype.type(9))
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
    data, dtype = np.random.default_rng(seed), element(original.graph.input[0])
    samples = [data.normal(size=shape, scale=scale).astype(dtype) for scale in (.01, 1, 1, 30, 1000)]
    for i in range(EXTRA):
        x = data.normal(size=shape) * 10.0 ** data.integers(-3, 4)
        samples.append((np.round(x) if i % 4 == 0 else x).astype(dtype))
    for dim, size in zip(original.graph.input[0].type.tensor_type.shape.dim, shape):
        dim.dim_value = size
    plain = outputs(original, samples[:5], False) == outputs(program, samples[:5], False)
    if not checked or not plain or not report["layers"]["exact"] or not report["untouched"]["plain"]["exact"]:
        return "BŁĄD: różnica bez optymalizacji", None, None
    fast = outputs(original, samples, True) == outputs(program, samples, True)
    alike = optimized_form(original) == optimized_form(program)
    try:
        check_optimized(sized, program)
    except ValueError as exc:
        if alike:
            return "BŁĄD: odmowa mimo tej samej sieci po optymalizacji", None, None
        why = "nie zamienia rozmiaru na stałą" if "nie zamienia na stałą" in str(exc) else "inaczej łączy działania"
        seen = ("te same bity" if fast else "INNE BITY") + ", próby " + (
            "nic nie widzą" if report["final"]["exact"] else "widzą różnicę")
        return f"odmowa: ONNX Runtime {why} ({seen})", None, None
    if not fast or not report["final"]["exact"]:
        return "BŁĄD: przyjęta sieć daje inne bity", None, None
    if not alike:
        return "BŁĄD: przyjęta sieć jest inaczej optymalizowana", None, None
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
