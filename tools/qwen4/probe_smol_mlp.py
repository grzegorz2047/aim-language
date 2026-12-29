"""Audit one SmolLM2 feed-forward block against its DirectML intermediates."""

import argparse
import ctypes as c
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4.smol_d3d11 import load_pinned_dll, _error
from tools.qwen4.smol_mapped import load


IDS = (19556, 28, 198, 57, 5248, 18948, 346, 2316, 11904, 260, 0, 1, 255, 256, 49150, 49151)
STAGES = ("gate", "up", "sigmoid", "silu", "product", "down")
MODES = ("reciprocal", "stable", "tanh")
D, H = 576, 1536
OUT = 5 * H + D


def compare(expected, actual):
    """Count bit differences, including signed zeros, separately from absolute error."""
    if (expected.ndim != 2 or not expected.size or expected.shape != actual.shape
            or any(t.dtype != np.float32 or not np.isfinite(t).all() for t in (expected, actual))):
        raise ValueError("Invalid MLP output")
    mask = expected.view("u4") != actual.view("u4")
    n = int(mask.sum())
    first = None
    if n:
        row, col = map(int, np.unravel_index(mask.argmax(), mask.shape))
        first = dict(row=row, col=col, dml_bits=int(expected.view("u4")[row, col]),
                     shader_bits=int(actual.view("u4")[row, col]))
    return dict(elements=mask.size, different=n, rows_different=int(mask.any(axis=1).sum()),
                max_abs=float(np.max(np.abs(expected.astype("f8") - actual))),
                first=first, shader_sha256=sha256(actual.tobytes()).hexdigest())


def stages(reference, output):
    if reference.shape != output.shape or reference.ndim != 2 or reference.shape[1] != OUT:
        raise ValueError("Expected gate, up, Sigmoid, SiLU, product and down")
    checks = {}
    for i, stage in enumerate(STAGES):
        cols = slice(i*H, (i+1)*H)
        checks[stage] = compare(reference[:, cols], output[:, cols])
    drift = next((name for name, result in checks.items() if result["different"]), None)
    return dict(stages=checks, first_drift=drift, same_bits=drift is None)


def run(dll, inputs, reference, weights, report):
    n = len(inputs)
    if (not n or inputs.shape != (n, D) or not inputs.flags.c_contiguous
            or reference.shape != (n, OUT) or not reference.flags.c_contiguous
            or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (inputs, reference))
            or len(weights) != 3 or any(w.shape != shape or w.dtype != np.uint16 or not w.flags.c_contiguous
                for w, shape in zip(weights, [(D, H), (D, H), (H, D)]))):
        raise ValueError("Unexpected MLP tensors")
    ptr = c.c_void_p
    for name, result, params in (("aim_run_mode", c.c_int, [ptr, ptr, ptr, c.c_int]),
                                 ("aim_down", c.c_int, [ptr, ptr, ptr]),
                                 ("aim_create", ptr, [ptr, ptr, ptr]),
                                 ("aim_adapter", c.c_char_p, [ptr]),
                                 ("aim_error", c.c_char_p, []),
                                 ("aim_destroy", None, [ptr])):
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = params, result
    handle = dll.aim_create(*(w.ctypes.data for w in weights))
    if not handle:
        raise _error(dll)
    try:
        report["adapter"] = dll.aim_adapter(handle).decode("utf8")
        report["packed_weight_bytes"] = sum(w.nbytes for w in weights)
        # Isolate the last matrix multiplication from any activation drift.
        replay = np.full((n, D), np.nan, "f4")
        for product, dest in zip(reference[:, 4*H:5*H], replay, strict=True):
            if dll.aim_down(handle, product.ctypes.data, dest.ctypes.data):
                raise _error(dll)
        report["down_from_reference"] = compare(reference[:, 5*H:], replay)
        variants = report["variants"] = {}
        for mode, name in enumerate(MODES):
            output = np.full_like(reference, np.nan)
            for x, dest in zip(inputs, output, strict=True):
                if dll.aim_run_mode(handle, x.ctypes.data, dest.ctypes.data, mode):
                    raise _error(dll)
            variants[name] = stages(reference, output)
        report["matching_modes"] = [name for name, result in variants.items() if result["same_bits"]]
    finally:
        dll.aim_destroy(handle)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapped", type=Path, required=True)
    p.add_argument("--mapped-sha256", required=True)
    p.add_argument("--dll", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        p.error("Choose a new report in an existing directory")
    report = dict(complete=False, optimization_accepted=False, ort=ort.__version__,
                  mapped_sha256=args.mapped_sha256, dll_sha256=args.sha256, token_ids=IDS,
                  scope="Layer 0, isolated single-token FP32 DirectML subgraphs and D3D11. No timing.")
    try:
        from tools.qwen4.smol_mlp import reference
        dll = load_pinned_dll(args.dll, args.sha256)
        blob, matrices, table, layout = load(args.mapped, args.mapped_sha256)
        report["source"] = layout["source"]
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            x, y, weights, report["control"] = reference(blob, matrices, table, list(IDS), Path(tmp))
        if len(x) != len(IDS):
            raise ValueError("Missing MLP input rows")
        run(dll, x, y, weights, report)
        report["complete"] = True
        code = int(not report["matching_modes"] or report["down_from_reference"]["different"] != 0)
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"MLP probe failed: {exc}", file=sys.stderr)
        code = 2
    try:
        write_report(args.output, report)
    except (OSError, ValueError) as exc:
        print(f"Cannot save report: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
