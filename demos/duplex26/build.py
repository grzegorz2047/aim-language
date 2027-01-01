"""Compile AIM full-duplex controllers and the aim.gguf SIMD128 transformer kernel into standalone HTML."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from aim_lang.core.program_tests import run_program
from aim_lang.frames.program import FrameProgram
from aim_lang.records.extensions import compile_pair
from aim_lang.tools.page import digest, fnv, samples
from aim_lang.tools.wasm import compile_plan
from aim_lang.tools.wasm_gguf import SUPPORTED_GGML_TYPES, compile_gguf_wasm
from aim_lang.weights.bind import (
    SUPPORTED_ARCHITECTURES,
    _ALLOWED_QWEN2_KEYS,
    _ALLOWED_TOKENIZER_KEYS,
)

PROBES = 64
FRAME_MODULES = ("audio", "turn")
ALL_SOURCES = ("audio", "echo", "turn")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _run_batched(prog: FrameProgram, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    outs, lens, stats = [], [], []
    for off in range(0, len(rows), prog.limit):
        o, l, s = prog.run(rows[off : off + prog.limit])
        outs.append(o)
        lens.append(l)
        stats.append(s)
    return np.concatenate(outs, axis=0), np.concatenate(lens, axis=0), np.concatenate(stats, axis=0)


def compile_frame_module(name: str) -> dict:
    aim_path = HERE / f"{name}.aim"
    test_path = HERE / f"{name}.test.csv"
    source = aim_path.read_text("utf-8")

    passed, total, errors = run_program(aim_path, test_path)
    require(not errors and passed == total and total > 0, f"Test failure in {name}.aim: {errors}")

    st_raw, ox_raw = compile_pair(source, HERE)
    st_prog = FrameProgram(st_raw, ".safetensors")
    ox_prog = FrameProgram(ox_raw, ".onnx")

    probe_rows = samples(st_prog.width, PROBES)
    st_out, st_len, st_stat = _run_batched(st_prog, probe_rows)
    ox_out, ox_len, ox_stat = _run_batched(ox_prog, probe_rows)
    require(
        np.array_equal(st_out, ox_out)
        and np.array_equal(st_len, ox_len)
        and np.array_equal(st_stat, ox_stat),
        f"SafeTensors and ONNX disagree on {name}.aim probes.",
    )

    wasm_bytes, spec = compile_plan(st_prog.plan, st_prog.networks)
    return dict(
        spec,
        name=name,
        ops=len(st_prog.plan.ops),
        wasm_bytes=len(wasm_bytes),
        safetensors_sha256=sha256(st_raw).hexdigest(),
        onnx_sha256=sha256(ox_raw).hexdigest(),
        checks=PROBES,
        want=digest(st_out, st_len, st_stat),
        sum=fnv(wasm_bytes),
        wasm=b64(wasm_bytes),
    )


def build(output_path: Path) -> dict:
    passed, total, errors = run_program(HERE / "echo.aim", HERE / "echo.test.csv")
    require(not errors and passed == total and total > 0, f"Test failure in echo.aim: {errors}")

    frames = {name: compile_frame_module(name) for name in FRAME_MODULES}
    gguf_wasm = compile_gguf_wasm()
    sources = {name: (HERE / f"{name}.aim").read_text("utf-8") for name in ALL_SOURCES}

    payload_obj = dict(
        probes=PROBES,
        frames=frames,
        gguf_kernel=dict(
            wasm_bytes=len(gguf_wasm),
            sum=fnv(gguf_wasm),
            sha256=sha256(gguf_wasm).hexdigest(),
            supported_architectures=list(SUPPORTED_ARCHITECTURES),
            allowed_qwen2_keys=sorted(_ALLOWED_QWEN2_KEYS),
            allowed_tokenizer_keys=sorted(_ALLOWED_TOKENIZER_KEYS),
            supported_types={
                str(tid): dict(name=tname, block_elems=elems, block_bytes=nbytes)
                for tid, (tname, elems, nbytes) in sorted(SUPPORTED_GGML_TYPES.items())
            },
            wasm=b64(gguf_wasm),
        ),
        sources=sources,
    )
    payload_json = (
        json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
    )
    template = (HERE / "template.html").read_text("utf-8")
    require("__AIM_DUPLEX_PAYLOAD__" in template, "Missing __AIM_DUPLEX_PAYLOAD__ in template.html.")
    html = template.replace("__AIM_DUPLEX_PAYLOAD__", payload_json)

    # Ensure zero accidental local developer paths (matches tools/check_pages.mjs checkPaths).
    require(
        re.search(r"/(?:home|Users)/|file:///", html, re.IGNORECASE) is None,
        "Local workspace path leaked into HTML output.",
    )

    raw_html = html.encode("utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw_html)
    total_wasm = len(gguf_wasm) + sum(m["wasm_bytes"] for m in frames.values())
    summary = dict(
        output=str(output_path),
        html_bytes=len(raw_html),
        total_wasm_bytes=total_wasm,
        startup_probes=PROBES * len(FRAME_MODULES),
        sha256=sha256(raw_html).hexdigest(),
    )
    print(
        f"{output_path} · {len(raw_html)} B HTML · {total_wasm} B Wasm "
        f"(frames + aim.gguf SIMD128) · {summary['startup_probes']} probes."
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output standalone HTML path")
    build(parser.parse_args().output)
