"""AIM 7. Named, typed connections between bounded standalone models."""
import json
from pathlib import Path

import numpy as np

from .source import tokens
from aim_lang.core.contracts import load_tensors, save_tensors
from aim_lang.frames.program import metadata
from aim_lang.core.syntax import Tokens

PORTS = ("output", "length", "status", "path", "report", "image", "failed")
OPS = {"==": "Equal", "!=": "NotEqual", ">": "Greater", "<": "Less",
       "<=": "LessOrEqual", ">=": "GreaterOrEqual"}
NUMERIC = {"decide": 3, "plan": 5}
BYTES = {"record", "recognize", "generate"}
SINGLE = {"plan", "raster"}
FIELDS = {"plan": ("verdict", "mask", "load_a", "load_b", "finish"),
          "decide": ("verdict", "choice", "cost")}
VERDICTS = {"plan": ("UNKNOWN", "OPTIMAL", "INFEASIBLE"),
            "decide": ("UNKNOWN", "FEASIBLE", "OPTIMAL", "INFEASIBLE")}
ROUTES = {"continue": 0, "review": 7, "refuse": 6}


def compile_step(path, targets):
    from .extensions import compile_pair, source_kind
    source = path.read_text("utf-8-sig")
    if next(tokens(source), ("",))[0] == "plan":
        from aim_lang.planning.planner import parse_plan
        plan = parse_plan(source, path.parent)
        if plan.train:
            raise ValueError("Wytrenuj planistę przed użyciem w pipeline.")
        if plan.weights and any(p.resolve() == plan.weights.resolve() or
                                (p.exists() and p.samefile(plan.weights)) for p in targets):
            raise ValueError("Wynik zastąpiłby wagi planisty.")
        return plan.compile()
    if source_kind(source) in ("pipeline", "batch"):
        raise ValueError("Nie można zagnieżdżać pipeline ani batch.")
    return compile_pair(source, path.parent, targets=targets)


def dimensions(meta):
    kind = meta["aim.kind"]
    if kind == "plan":
        return 27, 5
    if kind == "generate":
        return int(meta["aim.width"]), int(meta["aim.output"])
    if kind == "raster":
        info = json.loads(meta["aim.raster"])
        return info["params"], [info["height"], info["width"]]
    if kind == "record":
        info = json.loads(meta["aim.frames"])
        return info["width"], info["output"]
    if kind == "decide":
        return json.loads(meta["aim.decide"])["width"], 3
    if kind == "recognize":
        from aim_lang.recognition.runtime import PIXELS
        n = json.loads(meta["aim.recognize"])["fields"]
        return n * PIXELS, n
    raise ValueError("Nieobsługiwany rodzaj kroku.")


class Parser(Tokens):
    def number(self, limit=65536):
        s = self.token
        if not (s.isascii() and s.isdecimal() and len(s) <= 10 and int(s) <= limit):
            self.error(f"Oczekiwano liczby 0…{limit}.")
        self.advance()
        return int(s)

    def member(self, source):
        name = self.identifier()
        labels = FIELDS.get(self.kinds.get(source), ())
        if name not in labels:
            self.error(f"Brak pola {source}.{name}.")
        return labels.index(name)

    def match(self, source, kind):
        self.expect(source)
        self.expect(".")
        self.expect("verdict")
        labels = VERDICTS.get(kind)
        if not labels:
            self.error("match wymaga wyniku plan lub decide.")
        self.expect("{")
        routes = {}
        while not self.accept("}"):
            label = self.identifier()
            if label not in labels or label in routes:
                self.error(f"Nieznany lub powtórzony werdykt {label}.")
            self.expect("=")
            self.expect(">")
            route = self.identifier()
            if route not in ROUTES:
                self.error("Wybierz continue, review albo refuse.")
            routes[label] = route
            self.accept(",") or self.accept(";")
        if routes.keys() != set(labels):
            self.error("Brakuje gałęzi " + ", ".join(sorted(set(labels) - routes.keys())))
        self.accept(";")
        return [routes[k] for k in labels]

    def wire(self):
        source = self.token
        self.advance()
        begin, end, cast = 0, None, ""
        if self.accept("."):
            if self.token in ("padded", "length"):
                prop = self.token
                self.advance()
                if prop == "padded":
                    return [source, 0, None, "padded"]
                self.expect("as")
                cast = self.identifier()
                if cast not in ("u8", "u16le"):
                    self.error("Długość wymaga as u8 albo as u16le.")
                return [source, 0, 1, "length_" + cast]
            begin = self.member(source)
            end = begin + 1
        elif self.accept("["):
            begin = self.number()
            end = self.number() if self.accept(":") else begin + 1
            self.expect("]")
        if self.accept("as"):
            cast = self.identifier()
            if cast not in ("u8", "u16le"):
                self.error("Oczekiwano as u8 albo as u16le.")
        return [source, begin, end, cast]

    def parse(self, root, targets):
        self.expect("pipeline")
        name = self.identifier()
        self.expect("input")
        width = self.number()
        self.expect("{")
        steps, models = [], []
        self.kinds = {}
        while self.accept("step"):
            if len(steps) >= 8:
                self.error("Limit 8 kroków pipeline.")
            alias = self.identifier()
            self.expect("from")
            if not self.token.startswith('"'):
                self.error("Oczekiwano nazwy pliku .aim w cudzysłowie.")
            filename = json.loads(self.token)
            self.advance()
            path = Path(root) / filename
            if path.suffix.lower() != ".aim":
                self.error("Krok wymaga źródła .aim.")
            self.expect("(")
            wires, guards = [], []
            if not self.accept(")"):
                while True:
                    wires.append(self.wire())
                    if self.accept(")"):
                        break
                    self.expect(",")
            self.accept(";")
            safe, graph = compile_step(path, targets)
            meta = metadata(safe, ".safetensors")
            self.kinds[alias] = meta["aim.kind"]
            extra = {}
            if self.accept("match"):
                extra["routes"] = self.match(alias, self.kinds[alias])
            while self.accept("require"):
                source = self.token
                self.advance()
                if self.accept("."):
                    index = self.member(source)
                else:
                    self.expect("[")
                    index = self.number()
                    self.expect("]")
                op = self.token
                if op not in OPS:
                    self.error("Podaj porównanie wyniku z liczbą.")
                self.advance()
                guards.append([source, index, op, self.number(2**31 - 1)])
                self.accept(";")
            steps.append(dict(name=alias, fields=wires, checks=guards, meta=meta, **extra))
            models.append((safe, graph))
        self.expect("return")
        out = self.identifier()
        image = self.identifier() if self.accept("image") else None
        report = self.identifier() if self.accept("report") else None
        self.accept(";")
        self.expect("}")
        if self.token:
            self.error("Nadmiarowy tekst po pipeline.")
        return dict(name=name, width=width, steps=steps, out=out, image=image, report=report), models


def validate(spec):
    """Same wire type checks for a source program and a copied weights file."""
    width, steps = spec["width"], spec["steps"]
    if type(width) is not int or not 1 <= width <= 65536 or not 1 <= len(steps) <= 8:
        raise ValueError("Pipeline wymaga 1…8 kroków i 1…65536 bajtów.")
    types = {"input": ("record", width)}
    for step in steps:
        name, meta = step["name"], step["meta"]
        if not name.isidentifier() or name in types:
            raise ValueError(f"Powtórzona lub błędna nazwa {name}.")
        needed, length = dimensions(meta)
        if not 0 <= needed <= 65536 or len(step["fields"]) > 256 or len(step["checks"]) > 64:
            raise ValueError("Limit 256 połączeń i 64 warunków na krok.")
        count = 0
        for source, start, stop, cast in step["fields"]:
            kind, size = types.get(source, (None, 0))
            stop = size if stop is None else stop
            if not kind or kind == "raster" or not 0 <= start < stop <= size:
                raise ValueError(f"{name}: błędny zakres lub źródło {source}.")
            if cast in ("length_u8", "length_u16le"):
                if kind not in BYTES or start != 0 or stop != 1:
                    raise ValueError("Długość wymaga danych bajtowych.")
                count += 1 if cast == "length_u8" else 2
            elif kind in NUMERIC:
                if stop != start + 1 or cast not in ("u8", "u16le"):
                    raise ValueError(f"{source}: dla liczby wybierz pojedyncze pole i as u8 albo as u16le.")
                count += 1 if cast == "u8" else 2
            else:
                if cast and not (cast == "padded" and start == 0 and stop == size):
                    raise ValueError(f"{source}: nie rzutuj bajtów.")
                count += stop - start
        if count != needed:
            raise ValueError(f"{name}: potrzeba {needed} bajtów, podano {count}.")
        types[name] = (meta["aim.kind"], length)
        if "routes" in step:
            labels = VERDICTS.get(meta["aim.kind"])
            routes = step["routes"]
            if (not labels or not isinstance(routes, list) or len(routes) != len(labels)
                    or any(v not in ROUTES for v in routes)
                    or any(v == "continue" and k not in ("OPTIMAL", "FEASIBLE")
                           for k, v in zip(labels, routes))):
                raise ValueError("Niepełny match lub próba potwierdzenia wyniku bez rozwiązania.")
        for source, index, op, number in step["checks"]:
            kind, size = types.get(source, (None, 0))
            if kind == "raster" or not 0 <= index < size or op not in OPS or not 0 <= number < 2**31:
                raise ValueError(f"{name}: błędny warunek require.")
    for key, allowed in [("out", BYTES), ("image", {"raster"}), ("report", NUMERIC)]:
        alias = spec[key]
        if key != "out" and alias is None:
            continue
        if alias == "input" or alias not in types or types[alias][0] not in allowed:
            raise ValueError(f"Zły typ wyjścia {key}.")
    return types


def pipeline_spec(meta):
    if meta.get("aim.format") != "7" or meta.get("aim.kind") != "pipeline":
        raise ValueError("Oczekiwano pipeline AIM 7.")
    spec = json.loads(meta["aim.pipeline"])
    validate(spec)
    return spec


class ArrayOps:
    """Small adapter for the operations used by both lowerings."""
    def __init__(self, models):
        self.models = models

    @staticmethod
    def op(name, *args, **attrs):
        if name == "Cast":
            return np.asarray(args[0], dtype=np.uint8 if attrs["to"] == 2 else np.int64)
        if name == "Unsqueeze":
            return np.expand_dims(args[0], tuple(args[1]))
        if name == "Concat":
            return np.concatenate(args)
        if name == "Gather":
            return np.take(*args)
        if name == "Slice":
            return args[0][args[1][0]:args[2][0]]
        return {"Equal": np.equal, "Greater": np.greater, "Less": np.less, "Div": np.floor_divide,
                "GreaterOrEqual": np.greater_equal, "LessOrEqual": np.less_equal,
                "Mod": np.mod, "Where": np.where, "And": np.logical_and, "Not": np.logical_not}[name](*args)

    def invoke(self, index, kind, value):
        single = kind in SINGLE
        ports = self.models[index](value if single else value[None])
        return ports if single else [p[0] for p in ports]


def prefix_graph(graph, prefix):
    """Include free variables captured from outer scopes of If and Loop."""
    from onnx import AttributeProto
    for collection in (graph.initializer, graph.input, graph.output, graph.value_info):
        for item in collection:
            item.name = prefix + item.name
    for node in graph.node:
        if node.name:
            node.name = prefix + node.name
        for collection in (node.input, node.output):
            for i, original in enumerate(collection):
                if original:
                    collection[i] = prefix + original
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                prefix_graph(attr.g, prefix)
            elif attr.type == AttributeProto.GRAPHS:
                for sub in attr.graphs:
                    prefix_graph(sub, prefix)


class GraphOps:
    def __init__(self, models):
        self.models, self.nodes, self.constants = models, [], []
        self.cache = {}

    def as_input(self, value):
        from onnx import numpy_helper
        if isinstance(value, str):
            return value
        data = np.asarray(value)
        key = (data.dtype.str, data.shape, data.tobytes())
        if key not in self.cache:
            name = "const" + str(len(self.constants))
            self.constants.append(numpy_helper.from_array(data, name))
            self.cache[key] = name
        return self.cache[key]

    def op(self, name, *args, **attrs):
        from onnx import helper
        out = "wire" + str(len(self.nodes))
        self.nodes.append(helper.make_node(name, [self.as_input(v) for v in args], [out], **attrs))
        return out

    def invoke(self, index, kind, value):
        import onnx
        from onnx import helper
        model = onnx.load_model_from_string(self.models[index])
        if [(i.domain, i.version) for i in model.opset_import] != [("", 17)]:
            raise ValueError("Krok wymaga ONNX opset 17.")
        graph = model.graph
        prefix_graph(graph, f"s{index}.")
        single = kind in SINGLE
        source = self.as_input(value) if single else self.op("Unsqueeze", value, [0])
        self.nodes.append(helper.make_node("Identity", [source], [graph.input[0].name]))
        self.constants.extend(graph.initializer)
        self.nodes.extend(graph.node)
        outputs = [p.name for p in graph.output]
        return outputs if single else [self.op("Squeeze", p, [0]) for p in outputs[:4]]


def connect(engine, spec, row):
    """Propagate first failure, including a rejected guard or a narrowing conversion."""
    op = engine.op
    width = spec["width"]
    data = {"input": row}
    lengths = {"input": width}
    sizes = dict(lengths)
    paths = {}
    code, failed = 0, 0
    report, image = np.zeros(1, np.int64), np.zeros((1, 1), np.uint8)

    def update(status):
        nonlocal code, failed
        first = op("And", op("Equal", code, 0), op("Not", op("Equal", status, 0)))
        failed = op("Where", first, index, failed)
        code = op("Where", first, status, code)

    for index, step in enumerate(spec["steps"], 1):
        alias = step["name"]
        meta = step["meta"]
        kind = meta["aim.kind"]
        _, sizes[alias] = dimensions(meta)
        parts = []
        for source, start, end, cast in step["fields"]:
            value = data[source]
            end = sizes[source] if end is None else end
            if cast == "padded":
                valid = op("Less", np.arange(end, dtype=np.int64), lengths[source])
                parts.append(op("Where", valid, value, np.uint8(0)))
            elif cast:
                if cast.startswith("length_"):
                    cast = cast[7:]
                    scalar = lengths[source]
                    v = op("Unsqueeze", scalar, [0])
                else:
                    v = op("Gather", value, [start])
                    scalar = op("Gather", value, start)
                fits = op("And", op("GreaterOrEqual", scalar, 0),
                          op("Less", scalar, 256 if cast == "u8" else 65536))
                update(op("Where", fits, 0, 5))
                parts.append(op("Cast", op("Mod", v, 256), to=2))
                if cast == "u16le":
                    parts.append(op("Cast", op("Div", v, 256), to=2))
            else:
                update(op("Where", op("GreaterOrEqual", lengths[source], end), 0, 5))
                parts.append(op("Slice", value, [start], [end]))
        raw = op("Concat", *parts, axis=0) if parts else np.zeros(0, np.uint8)
        ports = engine.invoke(index, kind, raw)
        data[alias] = ports[0]
        if kind in NUMERIC:
            if alias == spec["report"]:
                # Keep the verdict when require refuses it. An upstream failure voids the report.
                report = op("Where", op("Equal", code, 0), ports[0], 0)
            update(ports[2 if kind == "plan" else 1])
            if "routes" in step:
                verdict = op("Gather", ports[0], 0)
                status = 6
                for i, route in enumerate(step["routes"]):
                    status = op("Where", op("Equal", verdict, i), ROUTES[route], status)
                update(status)
        elif kind == "raster":
            if alias == spec["image"]:
                image = ports[0]
        else:
            lengths[alias] = ports[1]
            update(ports[2])
            if kind == "generate":
                paths[alias] = ports[3]
        for source, pos, cmp, number in step["checks"]:
            if source in lengths:
                update(op("Where", op("Greater", lengths[source], pos), 0, 5))
            v = op("Cast", op("Gather", data[source], pos), to=7)
            condition = op("Not", op("Equal", v, number)) if cmp == "!=" else op(OPS[cmp], v, number)
            update(op("Where", condition, 0, 6))

    name = spec["out"]
    ok = op("Equal", code, 0)
    return (op("Where", ok, data[name], np.uint8(0)), op("Where", ok, lengths[name], 0),
            code, op("Where", ok, paths.get(name, 0), 0), report,
            op("Where", ok, image, np.uint8(0)), failed)


def prepare_pipeline(safe):
    from .extensions import Artifact
    from aim_lang.planning.graph import run_plan
    spec = pipeline_spec(metadata(safe, ".safetensors"))
    tensors = load_tensors(safe)
    models = {}
    for index, step in enumerate(spec["steps"], 1):
        prefix = f"s{index}."
        parts = {k[len(prefix):]: tensors.pop(k) for k in list(tensors) if k.startswith(prefix)}
        meta = step["meta"]
        if meta["aim.kind"] == "plan":
            models[index] = lambda row, group=parts: run_plan(group, row)
        else:
            program = Artifact(save_tensors(parts, metadata=meta), ".safetensors")
            models[index] = program.run
    if tensors:
        raise ValueError("Obce wagi w pipeline.")
    engine = ArrayOps(models)

    def run(row):
        if not isinstance(row, np.ndarray) or row.dtype != np.uint8 or row.shape != (spec["width"],):
            raise ValueError(f"Oczekiwano rekordu uint8[{spec['width']}].")
        return tuple(np.asarray(x) for x in connect(engine, spec, row))

    return run


def compile_pipeline(source, root=".", *, targets=()):
    import onnx
    from onnx import helper
    from aim_lang.core.onnx_safety import protect_division
    spec, models = Parser(source, tokens(source)).parse(root, targets)
    types = validate(spec)
    meta = {"aim.kind": "pipeline", "aim.format": "7",
            "aim.pipeline": json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))}
    tensors, graphs = {}, {}
    for i, (safe, graph) in enumerate(models, 1):
        tensors.update({f"s{i}.{key}": arr for key, arr in load_tensors(safe).items()})
        graphs[i] = graph
    safe = save_tensors(tensors, metadata=meta)
    builder = GraphOps(graphs)
    ports = connect(builder, spec, "input")
    for port, value in zip(PORTS, ports, strict=True):
        builder.nodes.append(helper.make_node("Identity", [builder.as_input(value)], [port]))
    info = helper.make_tensor_value_info
    cap = types[spec["out"]][1]
    report = types[spec["report"]][1] if spec["report"] else 1
    image = types[spec["image"]][1] if spec["image"] else [1, 1]
    outputs = [info("output", 2, [cap]), info("length", 7, []), info("status", 7, []),
               info("path", 7, []), info("report", 7, [report]), info("image", 2, image), info("failed", 7, [])]
    graph = helper.make_graph(builder.nodes, spec["name"], [info("input", 2, [spec["width"]])],
                              outputs, builder.constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    helper.set_model_props(model, meta)
    # W potoku partia ma stały rozmiar, więc stałe rekordów są znane już przy wczytaniu.
    protect_division(model)
    onnx.checker.check_model(model)
    return safe, model.SerializeToString()
