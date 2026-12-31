"""AIM 6. Score a bounded domain or a shortlist using the same immutable verifier."""
import json

import numpy as np
from safetensors.numpy import load
from aim_lang.core.contracts import KEY, save_tensors as save, write_onnx_contract

from .axes import CANDIDATE, NUMBER, ROW, check_grid, cost_source, dependencies, evaluate, schedule
from aim_lang.frames.ir import LIMIT, decode_plan, logits, require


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


def compile_decision(p, *, domains=None, safe_only=False):
    p.expect("{")
    p.expect("propose")
    variable = p.local()
    p.expect("from")
    config = _proposals(p)
    p.proposal = variable, config["source"], config["count"]
    p.accept(";")
    ready = p.true
    if domains is not None:
        from .resolve import domain_guard
        ready = domain_guard(p, config, domains)
    if p.accept("require"):
        condition = p.expression(ready)
        p.boolean(condition)
        ready = p.both(ready, condition)
        p.accept(";")
    p.locals[variable] = p.node("field", p.width)
    p.expect("check")
    # Keep source offsets for aim why. Identifiers may legally be named "check" or "maximize".
    start = p.pos
    passes = p.expression(ready)
    p.check_span = (start, p.pos)
    p.boolean(passes)
    p.accept(";")
    if p.token not in ("maximize", "minimize"):
        p.error("Podaj minimize lub maximize.")
    config["objective"] = p.token
    p.advance()
    start = p.pos
    value = p.expression(p.both(ready, passes))
    p.objective_span = (start, p.pos)
    kind = p.plan.type(value)
    if kind.kind != "int":
        p.error("Koszt musi być nieujemną liczbą całkowitą.", start)
    if kind.low < 0:
        objective = config["objective"]
        opposite = "minimize" if objective == "maximize" else "maximize"
        if kind.high - kind.low <= LIMIT:
            tip = (f"Dodanie stałej {-kind.low} do całego wyrażenia zachowa wybór "
                   "i przesunie zwracany koszt.")
        else:
            tip = f"Zawęź zakres wyrażenia. Samo przesunięcie przekroczy limit {LIMIT}."
        p.error(f"Koszt w {objective} musi być nieujemną liczbą całkowitą. "
                f"Wyznaczony zakres ma low={kind.low}, high={kind.high}. "
                f"{tip} Gdy odwracasz znak nieujemnej wartości x, "
                f"zamiast {objective} 0 - x użyj {opposite} x.", start)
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
    if domains is not None:
        meta["aim.resolve"] = json.dumps(domains, separators=(",", ":"))
    return save(p.tensors, metadata=meta), None if safe_only else export(p, config, meta)


def spec(plan, cfg):
    width = plan.width - 1
    require(1 <= width <= 4095 and plan.version == 2 and plan.output == 5)
    check_policy(cfg)
    require(len(plan.slots) == 5 and all(plan.ops[on][0] == "true" for _, on in plan.slots),
            "Reguła decyzji musi zawsze zwracać werdykt i cztery bajty kosztu.")
    k = cfg["count"]
    # Neither a direct model operation nor an alias of the proposal list is a fact.
    check_grid(plan, width)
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


class Grid:
    """Reguła zapisana dla B rekordów i K kandydatów zamiast B*K powielonych rekordów."""

    def __init__(self, plan, info):
        last = plan.width - 1
        # Lista i top dają każdemu rekordowi własnych kandydatów.
        own = CANDIDATE if info["source"] == "range" else ROW | CANDIDATE
        self.axes = dependencies(plan, lambda i: own if i == last else ROW)
        self.flag, self.digits = plan.slots[0][0], [ref for ref, _ in plan.slots[1:]]
        self.cost = cost_source(plan)
        costs = self.digits if self.cost is None else [self.cost]
        steps = schedule(plan, self.axes, [self.flag, plan.failure, *costs])
        self.all = steps
        self.fixed = [i for i in steps if not isinstance(i, tuple) and self.axes[i] in (0, own)
                      and own == CANDIDATE]
        known = set(self.fixed)
        self.steps = [i for i in steps if isinstance(i, tuple) or i not in known]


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
    from aim_lang.frames.program import metadata

    meta = metadata(raw, ".safetensors")
    declared = decision_spec(meta)
    tensors = load(raw)
    cfg = json.loads(tensors.pop(CONFIG).tobytes())
    plan, networks, _ = decode_plan(tensors)
    info = spec(plan, cfg)
    require(info == declared, "Opis decyzji nie zgadza się z regułą i polityką w tensorach.")
    k = info["count"]
    full = info["source"] == "range"
    start = info.get("offset", 0)
    grid = Grid(plan, info)
    # Reguły zależne wyłącznie od kandydata 0…K-1 liczymy raz, przy wczytaniu programu.
    fixed = {}
    if full:
        fixed = evaluate(plan, grid.fixed, {}, None, np.arange(k, dtype=NUMBER)[None], plan.width-1)

    def run(rows):
        require(isinstance(rows, np.ndarray) and rows.dtype == np.uint8 and rows.ndim == 2
                and rows.shape[1] == info["width"] and len(rows) <= info["max_batch"],
                "Zły wymiar wejścia decide.")
        if full:
            masks = np.arange(k, dtype=NUMBER)[None]
        elif info["source"] == "list":
            masks = rows[:, start:start+k]
        else:
            name = info["model"]
            scores = logits(networks[name], rows[:, start:start+plan.sizes[name][0]], "f64")
            masks = np.argsort(-scores, axis=1, kind="stable")[:, :k].astype(np.uint8)
        values = evaluate(plan, grid.steps, dict(fixed), rows, masks.astype(NUMBER, copy=False), plan.width-1)

        def matrix(ref):
            return np.broadcast_to(values[ref], (len(rows), k))

        flag, failure = matrix(grid.flag), matrix(plan.failure)
        cost = (matrix(grid.cost) if grid.cost is not None else
                sum(matrix(ref) * power for ref, power in zip(grid.digits, POWERS)))
        status = np.where(failure.any(1), 3, (flag == 2).any(1).astype(np.int64))
        # Klucz zawiera koszt i numer kandydata, więc największy wyznacza cały wynik.
        low, sign = -(1 << 60), 1 if info["objective"] == "maximize" else -1
        best = np.where(flag == 1, sign * cost.astype(np.int64) * 256 - masks, low).max(1)
        found = (best != low) & (status == 0)
        chosen = (best + 255) // 256 if sign > 0 else -best // 256
        result = np.column_stack((np.where(best != low, 2 if full else 1, 3 if full else 0),
                                  chosen * 256 * sign - best, chosen)).astype(np.int64)
        result[~found, 1:] = 0
        result[status != 0] = 0
        if "aim.resolve" in meta:
            ties = found[:, None] & (flag == 1) & (cost == result[:, 2:3])
            return result, status, ties.astype(np.uint8)
        return result, status
    return run


def run_decision(raw, rows):
    return prepare_decision(raw)(rows)


def export(p, cfg, meta):
    import onnx
    from onnx import TensorProto as T
    from onnx.helper import make_graph, make_model, make_node, make_opsetid, make_tensor_value_info as port
    from onnx.numpy_helper import from_array
    from .axes_onnx import GridGraph
    from aim_lang.core.onnx_safety import protect_division

    plan, k = p.plan, cfg["count"]
    full = cfg["source"] == "range"
    grid = Grid(plan, cfg)
    params = {name: v for name, v in p.tensors.items() if name.startswith("model.")}
    g = GridGraph(plan, params, {"models": p.models})
    op, c, number = g.op, g.const, g.number
    if full:
        ids = number(np.arange(k)[None])
    else:
        start = cfg["offset"]
        length = k if cfg["source"] == "list" else p.sizes[cfg["model"]][0]
        ids = op("Slice", "input", c([start]), c([start+length]), c([1]))
        if cfg["source"] == "top":
            g.names.append(ids)
            scores = g.model(cfg["model"], [0])
            g.names.clear()
            g.nodes.append(make_node("TopK", [scores, c([k])], ["rank", "ids"], axis=1, sorted=1))
            ids = "ids"
        ids = g.cast(ids, T.INT32)
    g.compute(grid.all, ids, p.width)
    shape = op("Concat", g.shape, c([k]), axis=0)

    def matrix(ref):
        return op("Expand", g.names[ref], shape)

    def any_row(test):
        return op("Greater", op("ReduceMax", g.cast(test, T.INT32), axes=[1], keepdims=1), number(0))

    flag = g.names[grid.flag]
    bad = op("Where", any_row(matrix(plan.failure)), c(3),
             g.cast(any_row(op("Expand", op("Equal", flag, number(2)), shape)), T.INT64))
    op("Squeeze", bad, c([1]), name="status")
    if grid.cost is not None:
        cost = g.cast(g.names[grid.cost], T.INT64)
    else:
        parts = [op("Mul", g.cast(g.names[ref], T.INT64), c(int(power)))
                 for ref, power in zip(grid.digits, POWERS)]
        cost = parts[0]
        for part in parts[1:]:
            cost = op("Add", cost, part)
    # Klucz zawiera koszt i numer kandydata, więc największy wyznacza cały wynik.
    low, best_is_max = c(-(1 << 60)), cfg["objective"] == "maximize"
    signed = op("Mul", cost, c(256 if best_is_max else -256))
    key = op("Where", op("Equal", flag, number(1)), op("Sub", signed, g.cast(ids, T.INT64)), low)
    # ORT 1.24.4 CPU potrafi zwrócić zły ReduceMax(INT64) dla dużych kluczy.
    # Zachowaj stary graf, gdy |±256*koszt-id| <= 256*(2^23-1)+255 = 2^31-1.
    # Nawet koszt z czterech bajtów daje |klucz| < 2^40. DOUBLE ma 53 bity
    # precyzji i reprezentuje też dokładnie -2^60 dla odrzuconych kandydatów.
    wide = grid.cost is None or plan.type(grid.cost).high > LIMIT // 256
    if wide:
        key = g.cast(key, T.DOUBLE)
    best = op("ReduceMax", op("Expand", key, shape), axes=[1], keepdims=1)
    if wide:
        best = g.cast(best, T.INT64)
    found = op("Greater", best, low)
    magnitude = op("Add", best, c(255)) if best_is_max else op("Neg", best)
    chosen = op("Div", magnitude, c(256))
    pick = op("Sub", op("Mul", chosen, c(256 if best_is_max else -256)), best)
    verdict = op("Where", found, c(2 if full else 1), c(3 if full else 0))
    values = [op("Where", found, x, c(0)) for x in (pick, chosen)]
    op("Where", op("Equal", bad, c(0)), g.concat([verdict, *values]), c(0), name="output")
    ports = [port("output", T.INT64, ["B", 3]), port("status", T.INT64, ["B"])]
    if "aim.resolve" in meta:
        valid = op("And", found, op("Equal", bad, c(0)))
        wins = op("And", op("Equal", flag, number(1)), op("Equal", cost, chosen))
        g.cast(op("Expand", op("And", valid, wins), shape), T.UINT8, name="ties")
        ports.append(port("ties", T.UINT8, ["B", k]))
    used = {name for node in g.nodes for name in node.input}
    model = make_model(make_graph(g.nodes, "AIM decision", [port("input", T.UINT8, ["B", p.width])],
        ports,
        initializer=[from_array(v, name) for name, v in g.params.items() if name in used]),
        opset_imports=[make_opsetid("", 17)], ir_version=8)
    onnx.helper.set_model_props(model, meta)
    if KEY in p.tensors:
        write_onnx_contract(model, p.tensors[KEY])
    protect_division(model)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
