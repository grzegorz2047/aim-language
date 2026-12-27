"""Eksport rozpoznawania, rankingu i reguły do jednego grafu ONNX, opset 17."""

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from onnx.numpy_helper import from_array

from recognition_runtime import (AMBIGUOUS, BAD_INPUT, CLASSES, CORRECTED, LOW_SCORE, MATCH,
                                 MAX_SCORE, MIN_MASS, NO_MATCH, NUMERIC_ERROR, PIXELS, PORTS,
                                 PPM, PREFIX, UNIT)


class Graph:
    def __init__(self, tensors):
        self.nodes = []
        self.params = dict(tensors)
        self.fixed = {}

    def constant(self, value):
        if isinstance(value, str):
            return value
        array = np.asarray(value, np.float64 if isinstance(value, float) else np.int64)
        key = array.dtype, array.shape, array.tobytes()
        if key not in self.fixed:
            name = f"fixed.{len(self.fixed)}"
            self.params[name] = array
            self.fixed[key] = name
        return self.fixed[key]

    def op(self, kind, *args, count=1, **attrs):
        result = [f"v{len(self.nodes)}.{i}" for i in range(count)]
        self.nodes.append(h.make_node(kind, [self.constant(a) for a in args], result, **attrs))
        return result[0] if count == 1 else result

    def send(self, value, name):
        self.nodes.append(h.make_node("Identity", [value], [name]))

    def column(self, x, name):
        self.send(self.op("Squeeze", x, [1]), name)

    def sum(self, x, axis=1, keep=1):
        return self.op("ReduceSum", x, [axis], keepdims=keep)

    def shape(self, x, *dims):
        return self.op("Reshape", x, [-1, *dims])

    def top(self, value, k, largest=1):
        return self.op("TopK", value, [k], axis=1, largest=largest, sorted=1, count=2)[1]

    def choose(self, values, index):
        return self.op("GatherElements", values, index, axis=1)


def _classify(g, spec):
    op, n = g.op, spec.fields
    x = op("Cast", "input", to=T.INT64)
    high = op("Greater", op("ReduceMax", x, axes=[1]), 16)
    ink = op("ReduceMax", g.shape(x, n, PIXELS), axes=[2], keepdims=0)
    blank = op("Equal", op("ReduceMin", ink, axes=[1]), 0)
    bad = op("Or", high, blank)
    v = g.shape(op("Cast", "input", to=T.DOUBLE), PIXELS)
    for i in range(sum(key.startswith(PREFIX) for key in g.params) // 2):
        if i:
            v = op("Cast", op("Relu", v), to=T.DOUBLE)
        base = f"{PREFIX}layers.{i}."
        w, b = [op("Cast", base + part, to=T.DOUBLE) for part in ("weight", "bias")]
        v = op("Cast", op("Gemm", v, w, b, transB=1), to=T.FLOAT)
    scaled = op("Mul", op("Cast", v, to=T.DOUBLE), float(spec.scale))
    finite = op("LessOrEqual", op("Abs", scaled), float(MAX_SCORE))
    numeric = op("Equal", op("ReduceMin", g.shape(op("Cast", finite, to=T.INT64), n*CLASSES), axes=[1]), 0)
    q = op("Cast", op("Round", op("Where", finite, scaled, 0.0)), to=T.INT64)
    return q, bad, numeric


def _rank(g, spec):
    op, n, k, t = g.op, spec.fields, spec.limit, spec.top
    q, bad, numeric = _classify(g, spec)
    # W kluczu całkowitym remis rozstrzyga zawsze niższy indeks cyfry.
    key = op("Sub", op("Mul", q, CLASSES), np.arange(CLASSES))
    order = g.top(key, CLASSES)
    ordered = g.choose(q, order)
    best = op("Gather", ordered, [0], axis=1)
    equal = op("Equal", best, op("Gather", ordered, [1], axis=1))
    ties = op("Greater", g.sum(g.shape(op("Cast", equal, to=T.INT64), n)), 0)
    top_ids = g.shape(op("Slice", order, [0], [t], [1]), n, t)
    top_scores = g.shape(op("Slice", ordered, [0], [t], [1]), n, t)
    loss = op("Sub", best, ordered)
    numerator = op("Gather", "quality.exp", op("Min", loss, 22 * spec.scale), axis=0)
    denominator = g.sum(numerator)
    probability = op("Div", op("Add", op("Mul", numerator, UNIT), op("Div", denominator, 2)), denominator)

    # Zapisanie układów według sumy rang i leksykograficznie nadaje drugą część klucza.
    indices = op("Add", "rank.patterns", CLASSES * np.arange(n))
    count = len(g.params["rank.patterns"])
    costs = g.sum(op("Gather", g.shape(loss, n*CLASSES), indices, axis=1), 2, 0)
    key = op("Add", op("Mul", costs, count), np.arange(count))
    pick = g.top(key, k, largest=0)
    cost = g.choose(costs, pick)
    positions = g.shape(op("Gather", indices, pick, axis=0), n*k)

    def gather(rows):
        return g.shape(g.choose(g.shape(rows, n*CLASSES), positions), k, n)

    digits = gather(order)
    per_field = gather(probability)
    mass = op("Gather", per_field, 0, axis=2)
    for i in range(1, n):
        value = op("Gather", per_field, i, axis=2)
        mass = op("Div", op("Add", op("Mul", mass, value), UNIT // 2), UNIT)
    return top_ids, top_scores, digits, cost, mass, ties, bad, numeric


def _rule(g, digits, n):
    """Jedyna zmienna wejściowa reguły to cyfry kandydata."""
    op = g.op
    indices = op("Add", digits, CLASSES * np.arange(n))
    terms = op("Gather", "rule.table", indices, axis=0)
    return op("Equal", op("Mod", g.sum(terms, 2, 0), "rule.modulus"), "rule.remainder")


def export(spec, tensors, metadata):
    g = Graph(tensors)
    op, n, k = g.op, spec.fields, spec.limit
    ids, values, digits, cost, mass, ties, bad, numeric = _rank(g, spec)
    valid = _rule(g, digits, n)
    matches = op("Cast", valid, to=T.INT64)
    count = g.sum(matches)
    some = op("Greater", count, 0)
    first = op("ArgMax", matches, axis=1, keepdims=1, select_last_index=0)
    selected = g.choose(mass, first)
    supported = op("And", some, op("GreaterOrEqual", selected, MIN_MASS))
    agree = g.sum(op("Mul", mass, matches))
    rest = op("Max", op("Sub", UNIT, g.sum(mass)), 0)
    prior_mass = op("Div", op("Mul", rest, "rule.prior"), 10**n)
    confidence = op("Div", op("Mul", selected, PPM), op("Max", op("Add", agree, prior_mass), 1))
    quality = op("Where", supported, confidence, 0)
    later = op("And", valid, op("Greater", np.arange(k), first))
    second = op("ReduceMin", op("Where", later, cost, 2**40), axes=[1])
    gap = op("Where", op("Greater", count, 1), op("Sub", second, g.choose(cost, first)), -1)
    status = op("Where", op("Equal", first, 0), MATCH, CORRECTED)
    enough = op("And", supported, op("GreaterOrEqual", quality, "rule.threshold"))
    status = op("Where", enough, status, LOW_SCORE)
    status = op("Where", op("Or", ties, op("Equal", gap, 0)), AMBIGUOUS, status)
    status = op("Where", some, status, NO_MATCH)
    status = op("Where", numeric, NUMERIC_ERROR, status)
    status = op("Where", bad, BAD_INPUT, status)
    ok = op("Not", op("Or", bad, numeric))

    selected_index = op("Tile", op("Unsqueeze", first, [2]), [1, 1, n])
    chosen = op("Squeeze", g.choose(digits, selected_index), [1])
    success = op("Equal", status, MATCH)

    def text(data, flag, name):
        g.send(op("Cast", op("Where", flag, op("Add", data, 48), 0), to=T.UINT8), name)

    text(chosen, success, "output")
    text(chosen, op("Equal", status, CORRECTED), "suggestion")
    text(op("Gather", digits, 0, axis=1), ok, "original")
    g.column(op("Where", success, n, 0), "length")
    g.column(status, "status")
    g.column(op("Where", ok, quality, 0), "confidence")
    g.column(op("Where", ok, k, 0), "checked")
    g.column(op("Where", ok, count, 0), "valid")
    g.column(op("Where", ok, gap, -1), "margin")
    live = op("Unsqueeze", ok, [2])
    g.send(op("Cast", op("Where", live, ids, 0), to=T.UINT8), "top_ids")
    g.send(op("Where", live, values, 0), "top_scores")

    outputs = []
    for name in PORTS:
        shape, dtype = ["B"], T.INT64
        if name in ("output", "suggestion", "original"):
            shape, dtype = ["B", n], T.UINT8
        if name in ("top_ids", "top_scores"):
            shape = ["B", n, spec.top]
            dtype = T.UINT8 if name == "top_ids" else T.INT64
        outputs.append(h.make_tensor_value_info(name, dtype, shape))
    graph = h.make_graph(g.nodes, "AIM recognize", [h.make_tensor_value_info("input", T.UINT8,
                         ["B", spec.width])], outputs,
                         initializer=[from_array(g.params[key], key) for key in sorted(g.params)])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    h.set_model_props(model, metadata)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString(deterministic=True)
