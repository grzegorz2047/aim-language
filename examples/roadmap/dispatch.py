"""Eksperyment AIM 5.0. Jeden graf ONNX układa plan i wypisuje polski komunikat."""

import argparse
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "planning"
SOURCES = {"exact": "shop", "reference": "direct", "fast": "fast"}
WIDTH = 144


def build(mode="exact"):
    """Build only from the known example sources, without changing either compiler."""
    import onnx
    from onnx import TensorProto as T, compose, helper as h
    from onnx.numpy_helper import from_array
    from frame_compiler import compile_frames
    from planner import parse_plan

    source = PROJECT / (SOURCES[mode] + ".aim")
    plan = parse_plan(source.read_text("utf8"), source.parent)
    _, blob = plan.compile()
    model = onnx.load_model_from_string(blob)
    sheet = (HERE / "dispatch.aim").read_text("utf8")
    _, renderer = compile_frames(sheet, HERE)
    text = compose.add_prefix(onnx.load_model_from_string(renderer), "ticket.")
    graph = model.graph
    graph.name = "AIM 5 dispatch pilot"

    def const(name, values, dtype=np.int64):
        key = "wire." + name
        graph.initializer.append(from_array(np.asarray(values, dtype=dtype), key))
        return key

    def op(kind, name, *args, **attrs):
        graph.node.append(h.make_node(kind, list(args), [name], name=name, **attrs))
        return name

    # "output" = verdict, assignment mask, minutes A, minutes B, finish time.
    # No plan selection, scheduling or sentence generation in the adapter.
    head = op("Gather", "wire.verdict", "output", const("first", [0]))
    count = op("Cast", "wire.count", op("Gather", "wire.n", "input", "wire.first"), to=T.INT64)
    loads = op("Gather", "wire.loads", "output", const("columns", [2, 3, 4]))
    divisor = const("base", 256)
    lo = op("Mod", "wire.low", loads, divisor)
    hi = op("Div", "wire.high", loads, divisor)
    halves = op("Concat", "wire.halves", lo, hi, axis=0)
    pairs = op("Gather", "wire.u16", halves, const("order", [0, 3, 1, 4, 2, 5]))
    end = op("Gather", "wire.deadline", "input", const("last", [25, 26]))
    row = op("Concat", "wire.record", head, count, pairs,
             op("Cast", "wire.end", end, to=T.INT64), axis=0)
    axis = const("axis", [0])
    op("Unsqueeze", "ticket.input", op("Cast", "wire.bytes", row, to=T.UINT8), axis)
    graph.initializer.extend(text.graph.initializer)
    graph.node.extend(text.graph.node)
    # An invalid record has no customer-facing text, including under UNKNOWN.
    inner = op("Squeeze", "wire.inner_status", "ticket.status", axis)
    zero = const("zero", 0)
    plan_ok = op("Equal", "wire.plan_ok", "status", zero)
    op("Where", "message_status", plan_ok, inner, "status")
    ok = op("Equal", "wire.ok", "message_status", zero)
    size = op("Squeeze", "wire.size", "ticket.length", axis)
    op("Where", "length", ok, size, zero)
    line = op("Squeeze", "wire.line", "ticket.output", axis)
    op("Where", "message", ok, line, const("pad", 0, np.uint8))
    port = h.make_tensor_value_info
    graph.output.extend([port("message", T.UINT8, [WIDTH]), port("length", T.INT64, []),
                         port("message_status", T.INT64, [])])
    # This experimental interface is neither a stock plan nor a stock frame.
    h.set_model_props(model, {"example": "dispatch", "mode": mode, "encoding": "utf-8"})
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def main():
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, nargs="*", required=True, help="0…24 czasy w minutach")
    parser.add_argument("--deadline", type=int)
    parser.add_argument("--mode", choices=tuple(SOURCES), default="exact")
    parser.add_argument("--export", type=Path, help="Zbuduj i zapisz nowy model ONNX")
    args = parser.parse_args()
    if len(args.jobs) > 24 or any(v < 1 or v > 255 for v in args.jobs):
        parser.error("Podaj do 24 zleceń o czasie 1…255 minut.")
    if args.deadline is not None and not 0 <= args.deadline < 65535:
        parser.error("Dopuszczalny termin to 0…65534 minut.")
    deadline = args.deadline if args.deadline is not None else 65535
    record = np.array([len(args.jobs), *args.jobs, *([0] * (24 - len(args.jobs))),
                       deadline % 256, deadline // 256], np.uint8)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    try:
        if args.export is not None or args.mode != "exact":
            sys.path.insert(0, str(HERE.parents[1]))
            raw = build(args.mode)
        else:
            raw = (HERE / "dispatch.onnx").read_bytes()
        session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
        message, length, status = session.run(["message", "length", "message_status"], {"input": record})
        if status.item():
            raise ValueError(f"Błąd danych lub komunikatu, kod {status.item()}.")
        if args.export:
            if args.export.suffix.lower() != ".onnx":
                raise ValueError("Podaj nowy plik .onnx.")
            with args.export.open("xb") as target:
                target.write(raw)
        sys.stdout.buffer.write(message[:length.item()].tobytes())
    except (OSError, ValueError) as error:
        parser.exit(1, f"dispatch: {error}\n")


if __name__ == "__main__":
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
