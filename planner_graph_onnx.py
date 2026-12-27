"""Samodzielny graf planisty. Wszystkie węzły pochodzą ze standardowego opsetu 17."""

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx.helper import make_graph, make_model, make_node, make_opsetid, make_tensor_value_info as port
from onnx.numpy_helper import from_array

from planner_graph import (DEADLINE, EXACT, INFEASIBLE, MAX_JOBS, MODES, OPTIMAL, PROPOSER,
                           RECORD_BYTES, SLOTS)


class _Graph:
    """Nadaj oddzielne nazwy węzłom w podgrafach. Stałe współdzielą główną listę wag."""

    def __init__(self, scope="", parent=None):
        self.scope = scope
        self.nodes = []
        self.tensors = {} if parent is None else parent.tensors
        self.constants = {} if parent is None else parent.constants

    def constant(self, value):
        if isinstance(value, str):
            return value
        array = np.asarray(value, dtype=np.bool_ if isinstance(value, bool) else np.int64)
        key = array.dtype, array.shape, array.tobytes()
        if key not in self.constants:
            name = "fixed." + str(len(self.constants))
            self.tensors[name] = array
            self.constants[key] = name
        return self.constants[key]

    def op(self, kind, *args, count=1, **attrs):
        prefix = f"{self.scope}{kind}.{len(self.nodes)}"
        outputs = [prefix] if count == 1 else [f"{prefix}.{i}" for i in range(count)]
        self.nodes.append(make_node(kind, [self.constant(a) for a in args], outputs,
                                    name=prefix, **attrs))
        return outputs[0] if count == 1 else outputs

    def vector(self, *scalars):
        return self.op("Concat", *(self.op("Unsqueeze", x, [0]) for x in scalars), axis=0)

    def branch(self, output, path):
        # If musi zwracać wartości utworzone wewnątrz podgrafu, także dla stałych.
        out = self.op("Identity", output)
        route = self.op("Identity", path)
        return make_graph(self.nodes, self.scope, [],
                          [port(out, T.INT64, [5]), port(route, T.INT64, [])])


def _decode(g, mode):
    op = g.op
    values = op("Cast", "input", to=T.INT64)
    n = op("Gather", values, 0)
    jobs = op("Gather", values, "plan.jobs")
    deadline = op("Add", op("Gather", values, 25), op("Mul", 256, op("Gather", values, 26)))
    active = op("LessOrEqual", "plan.jobs", n)
    given = op("Greater", jobs, 0)
    same = op("Cast", op("Equal", active, given), to=T.INT64)
    valid = op("And", op("LessOrEqual", n, MAX_JOBS),
               op("Equal", op("ReduceMin", same, keepdims=0), 1))
    if mode is not None:
        valid = op("And", valid, op("Equal", "plan.mode", MODES.index(mode)))
    limit = op("ReduceSum", op("Where", active, "plan.bits", 0), keepdims=0)
    total = op("ReduceSum", jobs, keepdims=0)
    # Każda z 255 liczb jest sprawdzana jako wspólny dzielnik wszystkich czasów.
    residues = op("Mod", jobs, op("Unsqueeze", "plan.units", [1]))
    divides = op("Equal", op("ReduceMax", residues, axes=[1], keepdims=0), 0)
    unit = op("ReduceMax", op("Where", divides, "plan.units", 0), keepdims=0)
    rounded = op("Mul", unit, op("Div", op("Add", op("Div", total, unit), 1), 2))
    lower = op("Max", op("ReduceMax", jobs, keepdims=0), rounded)
    return dict(n=n, jobs=jobs, active=active, limit=limit, total=total,
                lower=lower, deadline=deadline, valid=valid)


def _loads(g, x, masks, *, verify=True):
    """Jedyne dane pochodzące z propozycji to numery masek."""
    op = g.op
    valid = op("And", op("GreaterOrEqual", masks, 0), op("LessOrEqual", masks, x["limit"]))
    cleaned = op("Where", valid, masks, 0)
    bits = op("Mod", op("Div", op("Unsqueeze", cleaned, [1]), "plan.bits"), 2)
    a = op("ReduceSum", op("Mul", bits, x["jobs"]), [1], keepdims=0)
    b = op("Sub", x["total"], a)
    minutes = op("Max", a, b)
    ok = op("And", valid, op("LessOrEqual", minutes, x["deadline"]))
    if verify:
        ok = op("And", ok, op("Equal", minutes, x["lower"]))
    return a, b, minutes, ok


def _result(g, masks, a, b, minutes, index):
    return g.vector(OPTIMAL, *(g.op("Gather", t, index) for t in (masks, a, b, minutes)))


def _dp(g, x):
    """W pętli przekazujemy jedną tablicę. Zera to brak osiągalności, reszta to maska + 1."""
    op = g.op
    slots = "plan.slots"
    start = op("Cast", op("Equal", slots, 0), to=T.INT64)
    half = op("Div", x["total"], 2)
    in_range = op("LessOrEqual", slots, half)
    body = _Graph("dp.step.", g)
    b = body.op
    distance = b("Sub", slots, b("Gather", x["jobs"], "dp.i"))
    # Gather zawsze dostaje legalny adres, także dla niedostępnego poprzednika.
    previous = b("Gather", "dp.old", b("Max", distance, 0))
    exists = b("And", b("GreaterOrEqual", distance, 0), b("Greater", previous, 0))
    write = b("And", exists, b("And", in_range, b("Equal", "dp.old", 0)))
    choose = b("Add", previous, b("Gather", "plan.bits", "dp.i"))
    updated = b("Where", write, choose, "dp.old")
    again = b("Identity", "dp.cont")
    loop = make_graph(body.nodes, "dp.step",
                      [port("dp.i", T.INT64, []), port("dp.cont", T.BOOL, []),
                       port("dp.old", T.INT64, [SLOTS])],
                      [port(again, T.BOOL, []), port(updated, T.INT64, [SLOTS])])
    table = op("Loop", x["n"], True, start, body=loop)
    target = op("ReduceMax", op("Where", op("Greater", table, 0), slots, 0), keepdims=0)
    mask = op("Sub", op("Gather", table, target), 1)
    masks = op("Unsqueeze", mask, [0])
    a, b, minutes, fits = _loads(g, x, masks, verify=False)
    plan = _result(g, masks, a, b, minutes, 0)
    return g.branch(op("Where", op("Gather", fits, 0), plan, [INFEASIBLE, 0, 0, 0, 0]), EXACT)


def _greedy(g, x, learned):
    """Jeden wiersz LPT i opcjonalnie osiem wierszy sieci. Remisy według pozycji."""
    op = g.op
    rows = 9 if learned else 1
    base = op("Cast", op("Unsqueeze", x["jobs"], [0]), to=T.FLOAT)
    scores = base
    if learned:
        scores = op("Concat", base, op("Relu", op("Add", base, PROPOSER)), axis=0)
    priority = op("Where", x["active"], op("Cast", scores, to=T.INT64), 0)
    ranked = op("Sub", op("Mul", priority, 32), "plan.jobs")
    _, order = op("TopK", op("Cast", ranked, to=T.FLOAT), [MAX_JOBS],
                  axis=1, largest=1, sorted=1, count=2)

    body = _Graph("lpt.step.", g)
    b = body.op
    index = b("Gather", order, "lpt.i", axis=1)
    left = b("LessOrEqual", "lpt.delta", 0)
    duration = b("Gather", x["jobs"], index)
    mask = b("Add", "lpt.mask", b("Where", left, b("Gather", "plan.bits", index), 0))
    delta = b("Add", "lpt.delta", b("Where", left, duration, b("Neg", duration)))
    again = b("Identity", "lpt.cont")
    loop = make_graph(body.nodes, "lpt.step",
                      [port("lpt.i", T.INT64, []), port("lpt.cont", T.BOOL, []),
                       port("lpt.mask", T.INT64, [rows]), port("lpt.delta", T.INT64, [rows])],
                      [port(again, T.BOOL, []), port(mask, T.INT64, [rows]),
                       port(delta, T.INT64, [rows])])
    init = [0] * rows
    return op("Loop", x["n"], True, init, init, body=loop, count=2)


def _repair(g, x, masks, delta, rows):
    """Oceń 24 × 25 pojedynczych ruchów na wiersz i wybierz pierwszy najlepszy."""
    op = g.op
    jobs = x["jobs"]
    heavy_a = op("Greater", delta, 0)
    on_a = op("Mod", op("Div", op("Unsqueeze", masks, [1]), "plan.bits"), 2)
    same_side = op("Equal", on_a, op("Cast", op("Unsqueeze", heavy_a, [1]), to=T.INT64))
    heavy = op("And", same_side, x["active"])
    light = op("And", op("Not", same_side), x["active"])
    move = op("Cast", [[1]] * rows, to=T.BOOL)
    options = op("Concat", move, light, axis=1)
    eligible = op("And", op("Unsqueeze", heavy, [2]), op("Unsqueeze", options, [1]))
    times = op("Concat", [0], jobs, axis=0)
    changes = op("Mul", op("Sub", op("Unsqueeze", jobs, [1]), times), 2)
    gap = op("Abs", delta)
    after = op("Abs", op("Sub", op("Unsqueeze", gap, [1, 2]), changes))
    flat = op("Reshape", op("Where", eligible, after, 65536), [rows, -1])
    choice = op("ArgMin", op("Cast", flat, to=T.FLOAT), axis=1, keepdims=0)
    best = op("ReduceMin", flat, axes=[1], keepdims=0)
    powers = op("Concat", [0], "plan.bits", axis=0)
    source = op("Gather", "plan.bits", op("Div", choice, MAX_JOBS + 1))
    target = op("Gather", powers, op("Mod", choice, MAX_JOBS + 1))
    flips = op("Sub", source, target)
    shift = op("Where", heavy_a, op("Neg", flips), flips)
    return op("Where", op("Less", best, gap), op("Add", masks, shift), masks)


def _solve(g, x, mode, learned):
    if mode == "reference":
        return _dp(g, x)
    op = g.op
    greedy, delta = _greedy(g, x, learned)
    repaired = _repair(g, x, greedy, delta, 9 if learned else 1)
    masks = op("Concat", op("Gather", greedy, [0]), repaired, axis=0)
    a, b, minutes, proved = _loads(g, x, masks)
    flags = op("Cast", proved, to=T.FLOAT)
    accepted = op("Cast", op("ReduceMax", flags, keepdims=0), to=T.BOOL)
    pick = op("ArgMax", flags, axis=0, keepdims=0)
    plan = _result(g, masks, a, b, minutes, pick)
    path = op("Gather", "plan.paths", pick)
    rejected = _Graph("fallback.", g)
    fallback = (_dp(rejected, x) if mode == "exact" else rejected.branch([0] * 5, 0))
    y, p = op("If", accepted, count=2, then_branch=_Graph("proof.", g).branch(plan, path),
              else_branch=fallback)
    return g.branch(y, p)


def export(tensors, mode, metadata):
    """Eksportuj planistę lub kontrolę dowolnej partii masek, bez zewnętrznych operatorów."""
    g = _Graph()
    verifier = mode is None
    g.tensors.update((k, v) for k, v in tensors.items()
                     if not verifier or k not in ("plan.mode", "plan.paths"))
    x = _decode(g, mode)
    op = g.op
    inputs = [port("input", T.UINT8, [RECORD_BYTES])]
    if verifier:
        inputs.append(port("masks", T.INT64, ["K"]))
        *_, proved = _loads(g, x, "masks")
        g.nodes.append(make_node("And", [proved, x["valid"]], ["verified"]))
        outputs = [port("verified", T.BOOL, ["K"])]
    else:
        invalid = op("Not", x["valid"])
        eligible = op("And", x["valid"], op("LessOrEqual", x["lower"], x["deadline"]))
        planning = _solve(_Graph("solve.", g), x, mode, PROPOSER in tensors)
        rejected = _Graph("skip.", g)
        empty = rejected.op("Where", invalid, [0] * 5, [INFEASIBLE, 0, 0, 0, 0])
        path = rejected.op("Where", invalid, 0, DEADLINE)
        g.nodes.extend([
            make_node("If", [eligible], ["output", "path"], then_branch=planning,
                      else_branch=rejected.branch(empty, path)),
            make_node("Cast", [invalid], ["status"], to=T.INT64),
        ])
        outputs = [port("output", T.INT64, [5]), port("path", T.INT64, []),
                   port("status", T.INT64, [])]
    graph = make_graph(g.nodes, "AIM plan", inputs, outputs,
                       initializer=[from_array(v, k) for k, v in g.tensors.items()])
    model = make_model(graph, opset_imports=[make_opsetid("", 17)], ir_version=8)
    for k, v in metadata.items():
        model.metadata_props.add(key=k, value=v)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
