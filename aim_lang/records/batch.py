"""AIM 7.3–7.4. One shared suffix or compact one-hot indices, map and aggregate."""
import json
from pathlib import Path

import numpy as np

from .pipeline import GraphOps, Parser, prefix_graph
from .source import tokens
from aim_lang.core.contracts import load_tensors, save_tensors
from aim_lang.frames.program import FrameProgram, frame_spec, metadata, ort_session

PORTS = ("output", "length", "status", "histogram", "top")


def validate(spec):
    frame = frame_spec(spec["record"])
    bins, k, limit, shared, radix = (spec[x] for x in ("bins", "top", "limit", "shared", "radix"))
    if (any(type(x) is not int for x in (bins, k, limit, shared, radix))
            or not 1 <= bins <= 256 or not 1 <= k <= bins or not 1 <= limit <= frame["max_batch"]
            or not 0 <= shared < frame["width"] or not 1 <= radix <= 256 or shared and radix != 1
            or frame["width"] % radix or frame["output"] != 1 or spec["record"]["aim.kind"] != "record"):
        raise ValueError("Sprawdź szerokość rekordu, shared, indeksy, histogram, top i limit partii.")
    if limit * (bins * 9 + frame["width"] * 9) > 128 * 1024**2:
        raise ValueError("Bufory rozwinięcia i histogramu przekraczają 128 MiB. Zmniejsz limit.")
    return (frame["width"] - shared) // radix


def count_ids(ids, bins, k):
    """Also usable after manual correction. Negative and out-of-palette IDs are absent."""
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or not 1 <= k <= bins <= 256:
        raise ValueError("Wymagana lista liczb całkowitych, 1 ≤ top ≤ bins ≤ 256.")
    valid = ids[(ids >= 0) & (ids < bins)].astype(np.int64)
    hist = np.bincount(valid, minlength=bins).astype(np.int64)
    return hist, np.argsort(-hist, kind="stable")[:k].astype(np.int64)


def compile_batch(source, root=".", *, targets=()):
    from .extensions import compile_pair, source_kind
    p = Parser(source, tokens(source))
    p.expect("batch")
    name = p.identifier()
    p.expect("limit")
    limit = p.number()
    p.expect("{")
    p.expect("map")
    if not p.token.startswith('"'):
        p.error("map wymaga pliku .aim z pojedynczym rekordem.")
    path = Path(root) / json.loads(p.token)
    p.advance()
    text = path.read_text("utf-8-sig")
    if path.suffix.lower() != ".aim" or source_kind(text) != "record":
        p.error("map wymaga rekordu AIM.")
    safe, raw = compile_pair(text, path.parent, targets=targets)
    record = metadata(safe, ".safetensors")
    frame = frame_spec(record)
    shared, radix = 0, 1
    if p.accept("shared"):
        field = json.loads(record["aim.layout"]).get(p.identifier())
        if not field or field["size"] + field["offset"] != frame["width"]:
            p.error("shared wymaga nazwy ostatniego pola.")
        shared = field["size"]
    elif p.accept("indices"):
        radix = p.number(256)
        if radix < 2:
            p.error("Alfabet musi mieć przynajmniej dwa symbole.")
    p.expect("histogram")
    bins = p.number(256)
    p.expect("top")
    k = p.number(256)
    p.expect("}")
    if p.token:
        p.error("Nadmiarowy tekst po batch.")
    spec = dict(name=name, limit=limit, shared=shared, radix=radix, bins=bins, top=k, record=record)
    width = validate(spec)
    meta = {"aim.kind": "batch", "aim.format": "8",
            "aim.batch": json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))}
    return save_tensors(load_tensors(safe), metadata=meta), export(raw, spec, width, meta)


def export(raw, spec, width, meta):
    import onnx
    from onnx import helper as h
    port = h.make_tensor_value_info
    g = GraphOps({})
    op = g.op
    shared, radix, bins, k = (spec[x] for x in ("shared", "radix", "bins", "top"))
    inputs = [port("input", 2, ["B", width])]
    data = "input"
    size = op("Shape", data, start=0, end=1)
    valid = op("LessOrEqual", size, [spec["limit"]])
    if shared:
        inputs.append(port("shared", 2, [shared]))
        shape = op("Concat", size, [shared], axis=0)
        data = op("Concat", data, op("Expand", "shared", shape), axis=1)
    elif radix > 1:
        x = op("Cast", data, to=7)
        valid = op("And", valid, op("Less", op("ReduceMax", x, axes=[1], keepdims=0), radix))
        hot = op("Equal", op("Unsqueeze", x, [2]), np.arange(radix, dtype=np.int64))
        data = op("Reshape", op("Cast", hot, to=2), [0, width * radix])
    model = onnx.load_model_from_string(raw)
    if [(i.domain, i.version) for i in model.opset_import] != [("", 17)]:
        raise ValueError("batch wymaga opset 17.")
    base = model.graph
    prefix_graph(base, "map.")
    g.nodes.append(h.make_node("Identity", [data], [base.input[0].name]))
    g.constants.extend(base.initializer)
    g.nodes.extend(base.node)
    out, length, status = (v.name for v in base.output)
    indices = op("Cast", op("Squeeze", out, [1]), to=7)
    present = op("And", op("Equal", length, 1), op("Less", indices, bins))
    refused = op("Where", op("Equal", status, 0), 8, status)
    status = op("Where", valid, op("Where", present, status, refused), 8)
    ok = op("Equal", status, 0)
    indices = op("Where", ok, indices, -1)
    flags = op("Equal", op("Unsqueeze", indices, [1]), np.arange(bins, dtype=np.int64))
    hist = op("ReduceSum", op("Cast", flags, to=7), [0], keepdims=0)
    values = (op("Where", op("Unsqueeze", ok, [1]), out, np.uint8(0)),
              op("Where", ok, length, 0), status, hist)
    for label, src in zip(PORTS[:4], values):
        g.nodes.append(h.make_node("Identity", [src], [label]))
    g.nodes.append(h.make_node("TopK", [hist, g.as_input([k])], ["counts", "top"], axis=0))
    outputs = [port("output", 2, ["B", 1]), port("length", 7, ["B"]), port("status", 7, ["B"]),
               port("histogram", 7, [bins]), port("top", 7, [k])]
    graph = h.make_graph(g.nodes, spec["name"], inputs, outputs, g.constants)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    h.set_model_props(model, meta)
    from aim_lang.core.onnx_safety import protect_division
    protect_division(model)
    onnx.checker.check_model(model)
    return model.SerializeToString()


class Batch:
    def __init__(self, raw, suffix):
        meta = metadata(raw, suffix)
        if meta["aim.format"] != "8" or meta["aim.kind"] != "batch":
            raise ValueError("Oczekiwano batch AIM 8.")
        self.spec = json.loads(meta["aim.batch"])
        self.width = validate(self.spec)
        self.limit, self.shared = self.spec["limit"], self.spec["shared"]
        self.session = None
        if suffix == ".onnx":
            self.session = ort_session(raw)
        else:
            self.program = FrameProgram(save_tensors(load_tensors(raw), metadata=self.spec["record"]), suffix)

    def run(self, rows, shared=None):
        if (not isinstance(rows, np.ndarray) or rows.dtype != np.uint8 or rows.ndim != 2 or
                rows.shape[1] != self.width or not 1 <= len(rows) <= self.limit):
            raise ValueError(f"Oczekiwano uint8[B,{self.width}], 1 ≤ B ≤ {self.limit}.")
        feeds = {"input": rows}
        if self.shared:
            if not isinstance(shared, np.ndarray) or shared.dtype != np.uint8 or shared.shape != (self.shared,):
                raise ValueError(f"Podaj shared uint8[{self.shared}].")
            feeds["shared"] = shared
        elif shared is not None:
            raise ValueError("Ten model nie ma parametru shared.")
        if self.session:
            return tuple(self.session.run(list(PORTS), feeds))
        radix, bins = self.spec["radix"], self.spec["bins"]
        valid = np.ones(len(rows), dtype=bool)
        if self.shared:
            rows = np.concatenate((rows, np.broadcast_to(shared, (len(rows), self.shared))), axis=1)
        elif radix > 1:
            valid = np.max(rows, axis=1) < radix
            rows = (rows[:, :, None] == np.arange(radix)).astype(np.uint8).reshape(len(rows), -1)
        out, length, status = self.program.run(rows)
        present = (length == 1) & (out[:, 0] < bins)
        status = np.where(valid & (present | (status != 0)), status, 8)
        valid &= status == 0
        summary = count_ids(out[valid, 0], bins, self.spec["top"])
        return np.where(valid[:, None], out, np.uint8(0)), np.where(valid, length, 0), status, *summary


def render_batch(programs, args, raw):
    from aim_lang.frames.program import csv_batches
    from aim_lang.core.streaming import write_all
    import sys
    p = programs[0]
    if args.rows:
        data = bytearray()
        for block in csv_batches(args.rows, p.width):
            if len(data) + len(block) > p.limit * p.width:
                raise ValueError(f"Limit {p.limit} rekordów na jedną partię.")
            data.extend(block)
        raw = data
    rows = np.frombuffer(raw, np.uint8).reshape(-1, p.width)
    common = np.array(args.shared, np.uint8) if args.shared else None
    ports = p.run(rows, common)
    for other in programs[1:]:
        if not all(a.dtype == b.dtype and np.array_equal(a, b)
                   for a, b in zip(ports, other.run(rows, common), strict=True)):
            raise ValueError("Rozbieżność batch.")
    failed = bool(ports[2].any())
    if args.json or args.rows_json:
        report = {key: value.tolist() for key, value in zip(PORTS, ports, strict=True)}
        write_all(sys.stdout.buffer, (json.dumps(report) + "\n").encode())
    elif failed:
        raise ValueError("Odrzucony rekord w partii. Dodaj --json.")
    else:
        write_all(sys.stdout.buffer, ports[0].tobytes())
    if failed:
        raise SystemExit(1)
