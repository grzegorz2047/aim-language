"""Dwa grafy z tego samego opisu kosztu czterech kolejnych próbek."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.records.source import compile_record
from aim_lang.tools.wasm import compile_plan
from aim_lang.frames.program import FrameProgram


def source(profile):
    row = "record Series { values: [u8; 96]" + (" }" if profile else ", lo: u8, hi: u8 }")
    lines = ["# Plik generowany przez build_windows.py. 255 oznacza wykluczony przedział.", row]
    if not profile:
        lines += [
            "immutable fn lower(a: u24, b: u24) -> u24 {",
            "    let first = (16777215 + b - a) / 16777216",
            "    return (a * first + b * (1 - first)) % 1048576",
            "}",
        ]
    lines.append("frame d: Series output " + ("186" if profile else "4") + " {")
    for i in range(96):
        lines.append(f"    let x{i} = d.values[{i}] + (d.values[{i}] / 255) * 1024")
    for i in range(95):
        lines.append(f"    let p{i} = x{i} + x{i+1}")
    keys = []
    for i in range(93):
        lines.append(f"    let w{i} = p{i} + p{i+2}")
        if profile:
            lines += [f"    emit w{i} % 256", f"    emit w{i} / 256"]
        else:
            # Odległość od granicy > 0 odpowiada karze 1024. Kodujemy indeks
            # w siedmiu najmłodszych bitach, aby wygrał najwcześniejszy remis.
            outside = f"((d.lo + {255-i}) / 256 + ({255+i} - d.hi) / 256)"
            lines.append(f"    let k{i} = (w{i} + {outside} * 1024) * 128 + {i}")
            keys.append(f"k{i}")
    step = 0
    while len(keys) > 1:
        layer = []
        for i in range(0, len(keys)-1, 2):
            name = f"r{step}_{i}"
            lines.append(f"    let {name} = lower({keys[i]}, {keys[i+1]})")
            layer.append(name)
        if len(keys) % 2:
            layer.append(keys[-1])
        keys = layer
        step += 1
    if not profile:
        lines += [
            "    let winner = " + keys[0],
            "    if winner >= 131072 { emit 255 emit 255 emit 255 emit 255 } else {",
            "        emit winner % 256 emit (winner / 256) % 256 emit (winner / 65536) % 256 emit 0",
            "    }",
        ]
    return "\n".join([*lines, "}", ""])


def build(profile):
    program = source(profile)
    safe, onnx = compile_record(program, HERE)
    graph = FrameProgram(safe, ".safetensors")
    wasm, meta = compile_plan(graph.plan, graph.networks)
    return {"aim": program.encode(), "safetensors": safe, "onnx": onnx, "wasm": wasm,
            "json": (json.dumps(meta, sort_keys=True) + "\n").encode()}


if __name__ == "__main__":
    for profile in (False, True):
        name = "profile" if profile else "direct"
        files = build(profile)
        for ext, raw in files.items():
            (HERE / f"{name}.{ext}").write_bytes(raw)
        print(name, {k: len(v) for k, v in files.items()})
