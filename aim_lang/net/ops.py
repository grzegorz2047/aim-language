"""Eksperymentalne rozwijanie wybranych operatorów com.microsoft v1.

Kontrakty: https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md
Kolejność obliczeń: onnxruntime/contrib_ops/cpu/bert/linear_attention_gates.cc
i causal_conv_with_state.cc. Inny kernel może różnić się zaokrągleniami.
Samo rozwinięcie nie potwierdza zgodności numerycznej z oryginałem.
"""

from itertools import count
import math

import onnx
from onnx import AttributeProto as A, TensorProto as T, helper


_FLOATS = (T.FLOAT, T.FLOAT16, T.BFLOAT16)
_MS = "com.microsoft"
_END = 2**63 - 1
MAX_NODES = 65_536


class _Unsupported(Exception):
    """Pozostaw węzeł źródłowy, gdy wariant wykracza poza sprawdzany kontrakt."""


def _require(condition):
    if not condition:
        raise _Unsupported


def _attrs(node, **defaults):
    kinds = {int: (A.INT, "i"), float: (A.FLOAT, "f"), bytes: (A.STRING, "s")}
    seen = set()
    for a in node.attribute:
        _require(a.name in defaults and a.name not in seen and not a.ref_attr_name)
        kind, field = kinds[type(defaults[a.name])]
        _require(a.type == kind and a.HasField(field))
        defaults[a.name] = getattr(a, field)
        seen.add(a.name)
    if "epsilon" in defaults:
        _require(math.isfinite(defaults["epsilon"]) and defaults["epsilon"] > 0)
    return defaults


def _specs(graph):
    """Wyłącznie deklaracje. Nie otwieraj plików wag ani nie wywołuj wykonawcy."""
    specs = {}
    for v in (*graph.input, *graph.output, *graph.value_info):
        t = v.type.tensor_type
        shape = None
        if t.HasField("shape"):
            shape = tuple(d.dim_value if d.HasField("dim_value") else None for d in t.shape.dim)
        specs[v.name] = (t.elem_type, shape)
    for w in graph.initializer:
        specs[w.name] = (w.data_type, tuple(w.dims))
    return specs


def _match(shape, expected):
    if shape is not None and expected is not None:
        _require(len(shape) == len(expected))
        _require(all(a is None or b is None or a == b for a, b in zip(shape, expected)))


def _common(specs, names):
    # T w schemacie obowiązuje też pośrednie aktywacje bez value_info.
    kinds = {specs[name][0] for name in names if name and name in specs}
    _require(len(kinds) == 1)
    dtype, = kinds
    _require(dtype in _FLOATS)
    return dtype


class _Graph:
    def __init__(self, model):
        g = model.graph
        self.specs = _specs(g)
        self.symbols = {}
        for v in (*g.input, *g.output, *g.value_info):
            t = v.type.tensor_type
            if t.HasField("shape"):
                self.symbols[v.name] = tuple(d.dim_value if d.HasField("dim_value")
                                             else d.dim_param or None for d in t.shape.dim)
        self.used = set(self.specs)
        for node in g.node:
            self.used.update((*node.input, *node.output, node.name))
        self.counter = count()
        self.nodes = []

    def shape(self, name):
        return self.specs.get(name, (None, None))[1]

    def declared(self, name):
        # Mul i Add rozgłaszają wymiar 1. Operator źródłowy wymaga zgodności
        # liczby wierszy, której nie potwierdzają dwa niezależne symbole.
        shape = self.symbols.get(name, self.shape(name))
        _require(shape and None not in shape)
        return shape

    def op(self, kind, *args, out=None, **attrs):
        if len(self.nodes) >= MAX_NODES:
            raise ValueError("Przekroczono limit węzłów po rozwinięciu ONNX.")
        if out is None:
            out = f"aim25_{next(self.counter)}"
            while out in self.used:
                out = f"aim25_{next(self.counter)}"
        self.nodes.append(helper.make_node(kind, list(args), [out], **attrs))
        return out

    def ints(self, *values):
        return self.op("Constant", value=helper.make_tensor("", T.INT64, [len(values)], values))

    def scalar(self, value):
        return self.op("Constant", value=helper.make_tensor("", T.FLOAT, [], [value]))

    def fp32(self, value, kind):
        return value if kind == T.FLOAT else self.op("Cast", value, to=T.FLOAT)

    def rounded(self, value, kind):
        if kind == T.FLOAT:
            return value
        return self.fp32(self.op("Cast", value, to=kind), kind)

    def emit(self, value, out, kind):
        if kind == T.FLOAT:
            self.op("Identity", value, out=out)
        else:
            self.op("Cast", value, to=kind, out=out)

    def slice(self, value, axis, start, end):
        return self.op("Slice", value, self.ints(start), self.ints(end), self.ints(axis))

    def transpose(self, value, swap):
        return self.op("Transpose", value, perm=[0, 2, 1]) if swap else value

    def rms(self, x, width, epsilon):
        # ReduceMean może zmienić kolejność dodawania względem pętli CPU ORT.
        # CumSum zachowuje kolejne sumy częściowe. Potrzebna jest ostatnia.
        square = self.op("Mul", x, x)
        axis = self.op("Constant", value=helper.make_tensor("", T.INT64, [], [-1]))
        sums = self.op("CumSum", square, axis)
        mean = self.op("Div", self.slice(sums, -1, -1, _END), self.scalar(float(width)))
        root = self.op("Sqrt", self.op("Add", mean, self.scalar(epsilon)))
        # DivMulFusion w ORT zmienia x * (1 / root) na x / root.
        # Osobny Reciprocal zachowuje zaokrąglenie odwrotności z kernela CPU.
        return self.op("Mul", x, self.op("Reciprocal", root))


def _gated_rms(g, node):
    _require(len(node.input) == 3 and all(node.input) and len(node.output) == 1)
    opts = _attrs(node, epsilon=1e-5, activation=b"silu")
    _require(opts["activation"] in (b"silu", b"swish", b"sigmoid"))
    x, scale, gate = node.input
    y, = node.output
    dtype = _common(g.specs, (x, scale, gate, y))
    weight = g.shape(scale)
    _require(weight and len(weight) == 1 and weight[0] and weight[0] > 0)
    width = weight[0]
    shape = g.shape(x)
    _require(g.declared(x) == g.declared(gate))
    _require(len(shape) <= 16 and all(d is None or d >= 0 for d in shape))
    _require(shape[-1] and shape[-1] % width == 0)
    _match(shape, g.shape(y))

    # C jest długością wagi, nie pełnym rozmiarem ostatniej osi H*C.
    restore = g.ints(*shape) if all(shape) else g.op("Shape", x)
    # Zera kopiują osie wejścia. Jawne H unika niejednoznacznego 0 / 0,
    # kiedy długość sekwencji wynosi zero i Reshape miałby wyznaczyć -1.
    groups = g.ints(*([0] * (len(shape) - 1)), shape[-1] // width, width)
    grouped = g.op("Reshape", g.fp32(x, dtype), groups)
    norm = g.rms(grouped, width, opts["epsilon"])
    scaled = g.op("Mul", norm, g.fp32(scale, dtype))
    z = g.fp32(gate, dtype)
    a = g.op("Sigmoid", z)
    if opts["activation"] != b"sigmoid":
        a = g.op("Mul", z, a)
    g.emit(g.op("Mul", g.op("Reshape", scaled, restore), a), y, dtype)


def _causal(g, node):
    # Tylko liniowy przebieg ze stanem. Odrzuć drzewa spekulacji i okna.
    _require(len(node.input) == 4 and len(node.output) in (2, 3))
    x, w, bias, past = node.input
    _require(x and w and past)
    a = _attrs(node, ndim=1, activation=b"none", dilation=1, channels_last=0,
               state_window=0, input_channel_offset=0, input_channels=0,
               state_channels_last=-1, state_length=0, state_update_capacity=0)
    d, last, state_last = a["dilation"], a["channels_last"], a["state_channels_last"]
    _require(a["ndim"] == 1 and a["state_window"] == 0 and d > 0)
    _require(last in (0, 1) and state_last in (-1, 0, 1))
    _require(a["activation"] in (b"none", b"silu", b"swish"))
    capture = a["state_update_capacity"]
    _require(0 <= capture <= 8 and len(node.output) == 2 + bool(capture))
    if state_last == -1:
        state_last = last
    dtype = _common(g.specs, (*node.input, *node.output))
    kernel = g.shape(w)
    _require(kernel and len(kernel) == 3 and kernel[1] == 1)
    channels, _, taps = kernel
    _require(channels and 0 < channels <= 2**31 - 1 and taps and 2 <= taps <= 8)
    history = d * (taps - 1)
    length = a["state_length"] or history
    _require(history <= length <= 2**31 - 1)
    offset, width = a["input_channel_offset"], a["input_channels"]
    _require(width in (0, channels) and 0 <= offset <= 2**31 - 1 - channels)
    _require(last or not (width or offset or capture))
    _require(width or not offset)
    shape, state = g.shape(x), g.shape(past)
    _require(state and len(state) == 3 and None not in state[1:])
    _require(shape is not None or width)  # rozszerzony wariant narzuca rangę 3
    _require(shape is None or len(shape) == 3)
    batch = shape[0] if shape else state[0]
    seq = shape[1 if last else 2] if shape else None
    if width:
        _require(not shape or shape[2] is None or shape[2] >= offset + width)
    else:
        _match(shape, (batch, seq, channels) if last else (batch, channels, seq))
    expected = (batch, length, channels) if state_last else (batch, channels, length)
    _match(state, expected)
    _match(g.shape(node.output[1]), expected)
    _match(g.shape(node.output[0]), (batch, seq, channels) if last else (batch, channels, seq))
    if bias:
        _require(g.shape(bias) == (channels,))
    if capture:
        _match(g.shape(node.output[2]), (batch, capture, channels))

    x = g.fp32(x, dtype)
    if width:
        x = g.slice(x, 2, offset, offset + width)
    if capture:
        # Bufor zawiera pierwsze surowe wiersze projekcji, dopełnione zerami.
        first = g.slice(x, 1, 0, capture)
        padded = g.op("Pad", first, g.ints(0, 0, 0, 0, capture, 0))
        g.emit(g.slice(padded, 1, 0, capture), node.output[2], dtype)
    old = g.transpose(g.fp32(past, dtype), state_last)
    data = g.op("Concat", old, g.transpose(x, last), axis=2)
    next_state = g.slice(data, 2, -length, _END)
    g.emit(g.transpose(next_state, state_last), node.output[1], dtype)

    # [B,C,T] * [C,1]. Zachowaj kolejność sumowania CPU, od biasu.
    weights = g.fp32(w, dtype)
    total = g.op("Reshape", g.fp32(bias, dtype), g.ints(channels, 1)) if bias else g.scalar(0.0)
    for j in range(taps):
        lag = (taps - 1 - j) * d
        values = g.slice(data, 2, length - lag, -lag if lag else _END)
        index = g.op("Constant", value=helper.make_tensor("", T.INT64, [], [j]))
        factor = g.op("Gather", weights, index, axis=2)
        total = g.op("Add", total, g.op("Mul", values, factor))
    if a["activation"] != b"none":
        denom = g.op("Add", g.scalar(1.0), g.op("Exp", g.op("Neg", total)))
        total = g.op("Div", total, denom)
    g.emit(g.transpose(total, last), node.output[0], dtype)


def _branch_rms(g, node):
    _require(len(node.input) in (1, 2) and node.input[0] and len(node.output) == 1)
    a = _attrs(node, epsilon=1e-5, num_branches=0)
    x, y = node.input[0], node.output[0]
    shape = g.shape(x)
    _require(shape and shape[-1] and shape[-1] > 0)
    _match(shape, g.shape(y))
    # Typ wagi M jest niezależny od T. Nie zgaduj T z precyzji skali.
    dtype = _common(g.specs, (x, y))
    count = a["num_branches"]
    _require(count >= 0)
    if count:
        _require(len(shape) <= 16 and shape[-1] % count == 0)
        branches, hidden = count, shape[-1] // count
    else:
        _require(len(shape) >= 2 and shape[-2] and shape[-2] > 0)
        branches, hidden = shape[-2:]
    value = g.fp32(x, dtype)
    if count:
        value = g.op("Reshape", value, g.ints(*([0] * (len(shape) - 1)), branches, hidden))
    norm = g.rms(value, hidden, a["epsilon"])
    if len(node.input) == 2 and node.input[1]:
        scale = node.input[1]
        dims = g.shape(scale)
        _require(dims in ((branches * hidden,), (branches, hidden), (hidden,)))
        weight = g.fp32(scale, _common(g.specs, (scale,)))
        if dims == (branches * hidden,):
            weight = g.op("Reshape", weight, g.ints(branches, hidden))
        norm = g.op("Mul", norm, weight)
    if count:
        norm = g.op("Reshape", norm, g.op("Shape", x))
    g.emit(norm, y, dtype)


def _scaled_silu(g, node):
    _require(len(node.input) in (1, 2) and node.input[0] and len(node.output) == 1)
    a = _attrs(node, alpha=1.0)
    x, y = node.input[0], node.output[0]
    dtype = _common(g.specs, (x, y))
    _match(g.shape(x), g.shape(y))
    if len(node.input) == 2 and node.input[1]:
        scale = node.input[1]
        _require(g.shape(scale) == ())
        factor = g.fp32(scale, _common(g.specs, (scale,)))
    else:
        _require(math.isfinite(a["alpha"]))
        factor = g.scalar(a["alpha"])
    z = g.rounded(g.op("Mul", g.fp32(x, dtype), factor), dtype)
    # CPU bert/scaled_silu.cc liczy e^z/(1+e^z) dla ujemnych z.
    # Użycie e^min(z,0) w liczniku pozwala zapisać obie gałęzie bez If.
    numer = g.op("Exp", g.op("Min", z, g.scalar(0.0)))
    denom = g.op("Add", g.scalar(1.0), g.op("Exp", g.op("Neg", g.op("Abs", z))))
    sigmoid = g.rounded(g.op("Div", numer, denom), dtype)
    g.emit(g.op("Mul", z, sigmoid), y, dtype)


def _gated_add(g, node):
    _require(len(node.input) in (3, 4) and all(node.input[:3]) and len(node.output) == 1)
    _attrs(node)
    x, y, gate = node.input[:3]
    dtype = _common(g.specs, (*node.input, *node.output))
    shape = g.declared(x)
    _require(g.declared(y) == shape)
    _match(g.shape(x), g.shape(node.output[0]))
    projected = len(node.input) == 4 and node.input[3]
    if projected:
        weight = node.input[3]
        dims = g.shape(weight)
        _require(dtype == T.BFLOAT16 and dims and len(dims) == 2)
        _require(dims[0] and dims[0] > 0 and dims[1] == 1)
        width = dims[0]
    else:
        width = 1
    _require(g.declared(gate) == (*shape[:-1], width))
    factor = g.fp32(gate, dtype)
    if projected:
        # Wariant CUDA BF16 zaokrągla także wynik projekcji i sigmoidy.
        score = g.op("MatMul", factor, g.fp32(weight, dtype))
        factor = g.rounded(g.op("Sigmoid", g.rounded(score, dtype)), dtype)
    delta = g.rounded(g.op("Mul", g.fp32(y, dtype), factor), dtype)
    g.emit(g.op("Add", g.fp32(x, dtype), delta), node.output[0], dtype)


_RULES = {"GatedRMSNorm": _gated_rms, "CausalConvWithState": _causal,
          "BranchwiseRMSNorm": _branch_rms, "ScaledSiLU": _scaled_silu,
          "GatedAdd": _gated_add}
SUPPORTED = frozenset(_RULES)


def lower_model(model: onnx.ModelProto, *, operators=None) -> onnx.ModelProto:
    """Zwróć kopię grafu. Nieznane warianty zachowaj do osobnej weryfikacji.

    Wymaga poprawnego grafu ONNX. Nie wczytuje zewnętrznych wag. Nie rozwija
    funkcji ani podgrafów. Nie zastępuje walidacji modelu ani porównania wyników.
    """
    selected = SUPPORTED if operators is None else frozenset(operators)
    if not selected <= SUPPORTED:
        raise ValueError("Nieznany operator do rozwinięcia.")
    if len(model.graph.node) > MAX_NODES:
        raise ValueError("Przekroczono limit węzłów grafu ONNX.")
    result = onnx.ModelProto()
    result.CopyFrom(model)
    standard = [v.version for v in model.opset_import if v.domain == ""]
    custom = [v.version for v in model.opset_import if v.domain == _MS]
    if (not selected or len(standard) != 1 or custom != [1] or standard[0] < 13
            or model.functions or model.training_info or model.graph.sparse_initializer
            or any(a.type in (A.GRAPH, A.GRAPHS) for n in model.graph.node for a in n.attribute)):
        return result
    g = _Graph(model)
    changed = False
    available = {v.name for v in (*model.graph.input, *model.graph.initializer)}
    for node in model.graph.node:
        ready = all(not name or name in available for name in node.input)
        available.update(node.output)
        if (node.domain == _MS and node.op_type in selected and not node.overload
                and ready and all(node.output) and len(set(node.output)) == len(node.output)):
            before = len(g.nodes)
            try:
                _RULES[node.op_type](g, node)
            except _Unsupported:
                del g.nodes[before:]
            else:
                changed = True
                continue
        if len(g.nodes) >= MAX_NODES:
            raise ValueError("Przekroczono limit węzłów po rozwinięciu ONNX.")
        g.nodes.append(node)
    if changed:
        result.graph.ClearField("node")
        result.graph.node.extend(g.nodes)
        if not any(n.domain == _MS for n in g.nodes):
            result.ClearField("opset_import")
            result.opset_import.extend(v for v in model.opset_import if v.domain != _MS)
    return result
