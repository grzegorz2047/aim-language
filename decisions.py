"""AIM 6. Score a bounded domain or a shortlist using the same immutable verifier."""
import json

import numpy as np
from safetensors.numpy import load
from contracts import KEY, save_tensors as save, write_onnx_contract

from frame_ir import REDUCTIONS, decode_plan, execute, logits, require


CONFIG = "decision.policy"
VERDICTS = ("UNKNOWN", "FEASIBLE", "OPTIMAL", "INFEASIBLE")
POWERS = np.array([1, 256, 65536, 16777216], np.int64)


def _proposals(p):
    if p.accept("top"):
        p.expect("(")
        model = p.identifier()
        if set(p.sizes) != {model}:
            p.error("Podaj jeden model proponujący klasy.")
        p.expect("(")
        p.expect(p.row)
        p.expect(".")
        field = p.fields.get(p.identifier())
        if not field or field.element != "u8" or field.size != p.sizes[model][0]:
            p.error("Wymiary pola i modelu nie pasują.")
        p.expect(")")
        p.expect(",")
        count = p.bounded_literal("top", 1, min(8, p.sizes[model][-1]))
        p.expect(")")
        return {"source": "top", "count": count, "offset": field.offset, "model": model}
    if p.sizes:
        p.error("Model może wystąpić tylko jako źródło propozycji top.")
    if p.accept("0"):
        p.expect(".")
        p.expect(".")
        return {"source": "range", "count": p.bounded_literal("Koniec zakresu", 1, 256)}
    p.expect(p.row)
    p.expect(".")
    name = p.identifier()
    field = p.fields.get(name)
    if not field or field.element != "u8" or len(field.shape) != 1:
        p.error("Propozycje wymagają jednowymiarowej tablicy u8.")
    p.hidden.add(name)
    p.expect("limit")
    return {"source": "list", "offset": field.offset,
            "count": p.bounded_literal("limit", 1, min(field.size, 8))}


def compile_decision(p):
    p.expect("{")
    p.expect("propose")
    variable = p.local()
    p.expect("from")
    config = _proposals(p)
    p.accept(";")
    ready = p.true
    if p.accept("require"):
        ready = p.expression(p.true)
        p.boolean(ready)
        p.accept(";")
    p.locals[variable] = p.node("field", p.width)
    p.expect("check")
    passes = p.expression(ready)
    p.boolean(passes)
    p.accept(";")
    if p.token not in ("maximize", "minimize"):
        p.error("Podaj minimize lub maximize.")
    config["objective"] = p.token
    p.advance()
    value = p.expression(p.both(ready, passes))
    kind = p.plan.type(value)
    if kind.kind != "int" or kind.low < 0:
        p.error("Koszt musi być nieujemną liczbą całkowitą.")
    p.accept(";")
    p.expect("else")
    p.expect("infeasible" if config["source"] == "range" else "unknown")
    p.accept(";")
    p.expect("}")
    p.accept(";")
    if p.token:
        p.error("Nadmiarowy kod po decide.")
    flag = p.select(ready, p.select(passes, p.const(1), p.const(0)), p.const(2))
    octets = [p.node("%", p.node("/", value, p.const(int(base))), p.const(256)) for base in POWERS]
    p.plan.finish([(x, p.true) for x in [flag, *octets]], p.failure)
    p.plan.encode(p.tensors)
    p.tensors[CONFIG] = np.frombuffer(json.dumps(config, sort_keys=True).encode(), np.uint8)
    info = spec(p.plan, config)
    meta = {"aim.kind": "decide", "aim.format": "6", "aim.decide": json.dumps(info, sort_keys=True),
            "aim.layout": json.dumps(p.layout(), separators=(",", ":"))}
    return save(p.tensors, metadata=meta), export(p, config, meta)


def spec(plan, cfg):
    width = plan.width - 1
    require(1 <= width <= 4095 and plan.version == 2 and plan.output == 5)
    check_policy(cfg)
    require(len(plan.slots) == 5 and all(plan.ops[on][0] == "true" for _, on in plan.slots),
            "Reguła decyzji musi zawsze zwracać werdykt i cztery bajty kosztu.")
    k = cfg["count"]
    require(all(len(op) > 1 for op in plan.ops if op[0] in REDUCTIONS), "Reguła nie może czytać propozycji.")
    # Neither a direct model operation nor an alias of the proposal list is a fact.
    require(not any(op[0] in ("call", "label", "score") for op in plan.ops))
    if cfg["source"] == "top":
        name = cfg.get("model")
        require(isinstance(name, str) and set(plan.sizes) == {name} and k <= plan.sizes[name][-1] <= 256)
    else:
        require(not plan.sizes)
    if cfg["source"] != "range":
        start = cfg.get("offset")
        length = k if cfg["source"] == "list" else plan.sizes[cfg["model"]][0]
        require(type(start) is int and 0 <= start <= width-length)
        if cfg["source"] == "list":
            read = [(op[1], op[2] if op[0] == "vector" else op[1] + 1)
                    for op in plan.ops if op[0] in ("field", "vector")]
            require(all(b <= start or a >= start+k for a, b in read), "Reguła nie może czytać propozycji.")
    units = 8 * (plan.width + len(plan.ops) + 32)
    batch = min(4096, plan.max_batch() // k, 128 * 1024**2 // (k * units))
    if plan.sizes:
        batch = min(batch, 128 * 1024**2 // (8 * (sum(plan.sizes[cfg["model"]]) * 6)))
    require(batch > 0, "Przekroczony limit pamięci decyzji.")
    return {**cfg, "width": width, "max_batch": batch}


def check_policy(cfg):
    """Pola niezależne od reguły. Te same warunki dla tensorów i dla opisu w metadanych."""
    require(isinstance(cfg, dict) and cfg.get("source") in ("range", "top", "list")
            and cfg.get("objective") in ("maximize", "minimize"), "Niepoprawna polityka decyzji.")
    fields = {"range": set(), "list": {"offset"}, "top": {"offset", "model"}}[cfg["source"]]
    require(set(cfg) == {"source", "count", "objective"} | fields, "Niepoprawna polityka decyzji.")
    require(type(cfg["count"]) is int and 1 <= cfg["count"] <= (256 if cfg["source"] == "range" else 8),
            "Niepoprawna liczba propozycji.")


def decision_spec(meta):
    """Opis z metadanych, wspólny dla obu formatów."""
    require(meta.get("aim.kind") == "decide" and meta.get("aim.format") == "6",
            "Oczekiwano programu decide AIM 6.")
    info = json.loads(meta["aim.decide"])
    layout = json.loads(meta["aim.layout"])
    end = 0
    for field in layout.values():
        require(field["offset"] == end and type(field["size"]) is int and field["size"] > 0,
                "Niepoprawny układ pól rekordu.")
        end += field["size"]
    require(isinstance(info, dict) and info.get("width") == end, "Opis decyzji nie zgadza się z układem pól.")
    check_policy({key: value for key, value in info.items() if key not in ("width", "max_batch")})
    require(type(info.get("max_batch")) is int and 1 <= info["max_batch"] <= 4096, "Niepoprawny limit partii decyzji.")
    return info


def prepare_decision(raw):
    from frame_io import metadata

    declared = decision_spec(metadata(raw, ".safetensors"))
    tensors = load(raw)
    cfg = json.loads(tensors.pop(CONFIG).tobytes())
    plan, networks, _ = decode_plan(tensors)
    info = spec(plan, cfg)
    require(info == declared, "Opis decyzji nie zgadza się z regułą i polityką w tensorach.")
    k = info["count"]
    full = info["source"] == "range"
    start = info.get("offset", 0)

    def run(rows):
        require(isinstance(rows, np.ndarray) and rows.dtype == np.uint8 and rows.ndim == 2
                and rows.shape[1] == info["width"] and len(rows) <= info["max_batch"],
                "Zły wymiar wejścia decide.")
        if full:
            masks = np.broadcast_to(np.arange(k, dtype=np.uint8), (len(rows), k))
        elif info["source"] == "list":
            masks = rows[:, start:start+k]
        else:
            name = info["model"]
            scores = logits(networks[name], rows[:, start:start+plan.sizes[name][0]], "f64")
            masks = np.argsort(-scores, axis=1, kind="stable")[:, :k].astype(np.uint8)
        inputs = np.column_stack((np.repeat(rows, k, axis=0), masks.reshape(-1)))
        computed, _, errors = execute(plan, networks, inputs)
        data = computed.reshape(len(rows), k, 5)
        valid = data[:, :, 0] == 1
        status = np.where(errors.reshape(len(rows), k).any(1), 3,
                          (data[:, :, 0] == 2).any(1).astype(np.int64))
        cost = data[:, :, 1:].astype(np.int64) @ POWERS
        score = cost if info["objective"] == "maximize" else -cost
        keys = np.where(valid, score * 256 - masks, -(1 << 60))
        i = np.arange(len(rows)), keys.argmax(1)
        result = np.column_stack((np.where(valid.any(1), 2 if full else 1, 3 if full else 0),
                                  masks[i], cost[i])).astype(np.int64)
        result[~valid.any(1), 1:] = 0
        result[status != 0] = 0
        return result, status
    return run


def run_decision(raw, rows):
    return prepare_decision(raw)(rows)


def export(p, cfg, meta):
    import onnx
    from onnx import TensorProto as T
    from onnx.helper import make_graph, make_model, make_node, make_opsetid, make_tensor_value_info as port
    from onnx.numpy_helper import from_array
    from frame_onnx import Graph

    k = cfg["count"]
    full = cfg["source"] == "range"
    params = {name: v for name, v in p.tensors.items() if name != CONFIG}
    g = Graph(p.plan, params, {"models": p.models})
    op, c = g.op, g.const
    shape = op("Concat", g.shape, c([k]), axis=0)
    if full:
        ids = op("Expand", c(np.arange(k)), shape)
    else:
        start = cfg["offset"]
        length = k if cfg["source"] == "list" else p.sizes[cfg["model"]][0]
        subset = op("Slice", "input", c([start]), c([start+length]), c([1]))
        if cfg["source"] == "top":
            g.names.append(subset)
            scores = g.model(cfg["model"], [0])
            g.names.clear()
            g.nodes.append(make_node("TopK", [scores, c([k])], ["rank", "ids"], axis=1, sorted=1))
            ids = "ids"
        else:
            ids = g.cast(subset, T.INT64)
    expanded = op("Expand", op("Unsqueeze", "input", c([1])),
                  op("Concat", shape, c([p.width]), axis=0))
    extended = op("Concat", expanded, g.cast(op("Unsqueeze", ids, c([2])), T.UINT8), axis=2)
    flat = op("Reshape", extended, c([-1, p.width+1]))
    # The verifier sees a matrix of independent rows and one candidate byte per row.
    first = len(g.nodes)
    g.shape = op("Shape", flat, start=0, end=1)
    g.column = op("Concat", g.shape, c([1]), axis=0)
    for index, row in enumerate(p.plan.ops):
        g.names.append(g.expr(index, *row))
    for node in g.nodes[first:]:
        for i, name in enumerate(node.input):
            if name == "input":
                node.input[i] = flat

    def matrix(ref):
        return op("Reshape", g.names[ref], shape)

    def any_row(test):
        return op("Greater", op("ReduceMax", g.cast(test, T.INT64), axes=[1], keepdims=1), c(0))

    flag, *digits = [matrix(ref) for ref, _ in p.plan.slots]
    valid = op("Equal", flag, c(1))
    found = any_row(valid)
    bad = op("Where", any_row(matrix(p.plan.failure)), c(3),
             g.cast(any_row(op("Equal", flag, c(2))), T.INT64))
    op("Squeeze", bad, c([1]), name="status")
    cost = digits[0]
    for digit, scale in zip(digits[1:], POWERS[1:]):
        cost = op("Add", cost, op("Mul", digit, c(scale)))
    score = cost if cfg["objective"] == "maximize" else op("Neg", cost)
    key = op("Where", valid, op("Sub", op("Mul", score, c(256)), ids), c(-(1 << 60)))
    pick = op("ArgMax", key, axis=1, keepdims=1)
    verdict = op("Where", found, c(2 if full else 1), c(3 if full else 0))
    chosen = [op("Where", found, op("GatherElements", x, pick, axis=1), c(0)) for x in (ids, cost)]
    op("Where", op("Equal", bad, c(0)), g.concat([verdict, *chosen]), c(0), name="output")
    model = make_model(make_graph(g.nodes, "AIM decision", [port("input", T.UINT8, ["B", p.width])],
        [port("output", T.INT64, ["B", 3]), port("status", T.INT64, ["B"])],
        initializer=[from_array(v, name) for name, v in g.params.items()]),
        opset_imports=[make_opsetid("", 17)], ir_version=8)
    onnx.helper.set_model_props(model, meta)
    if KEY in params:
        write_onnx_contract(model, params[KEY])
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
