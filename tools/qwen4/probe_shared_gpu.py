"""DirectML control for the second routed expert recovered from an AIM group.

Synthetic inputs to one SwiGLU. Preparation is outside warm session timings.
After all comparisons the JSON report is written even for slower, inconclusive,
mismatched or unstable runs. These statuses all return 1, as in probe_bound_expert.
"""

import argparse
import ctypes
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import shared
from tools.qwen4.moe import projection
from aim_lang.weights.quant import _split
from tools.qwen4 import probe_bound_expert as bound, probe_expert_gpu as expert
from tools.qwen4.bench_experts import recorded_trace
from tools.qwen4.atomic import write_report


SLOT = 1  # Zero-based. For XOR this forces reconstruction from the first row and a correction.
DEFAULT_LAYERS = (0, 8, 15)


def _q6_pair(lib, raw, restored, part):
    """GGML on original Q6_K bytes, AIM on a separately recovered projection."""
    rows, cols = part["shape"]
    if (part["typ"] != 14 or type(rows) is not int or type(cols) is not int
            or min(rows, cols) <= 0 or cols % 256 or rows * cols > 4096 * 256
            or type(raw) is not bytes or type(restored) is not bytes
            or len(raw) != part["size"] or len(raw) != rows * cols // 256 * 210 or raw != restored):
        raise ValueError("Invalid Q6_K projection layout or bytes")
    blocks = rows * cols // 256
    meta, codes = _split(restored, 14, blocks)
    scales = meta[:16].T.view(np.int8)
    d = meta[16:].T.copy().view("<f2").astype(np.float32)
    if not np.isfinite(d).all():
        raise ValueError("Non-finite Q6_K scale")
    # Keep both multiplications in FP32, including the sign of a zero factor.
    candidate = np.empty((blocks, 16, 16), dtype=np.float32)
    np.subtract(codes.transpose(2, 0, 1), 32, dtype=np.float32, out=candidate)
    np.multiply((d * scales)[:, :, None], candidate, out=candidate)

    reference = np.empty((rows, cols), dtype=np.float32)
    decode = lib.dequantize_row_q6_K
    decode.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int64]
    decode.restype = None
    decode(raw, reference.ctypes.data, reference.size)
    if not np.isfinite(reference).all():
        raise ValueError("Non-finite GGML Q6_K weights")
    return reference, candidate.reshape(rows, cols)


def _group(trace, name, ids, stride, mode):
    tensor = trace.tensors[name]
    rows, digests = [], []
    for idx in ids:
        offset, size = projection(tensor, idx)
        if stride != size:
            raise ValueError(f"Wrong stride for {name}")
        raw = trace.read_range(offset, size)
        digest = trace.digests[name, idx]
        if len(raw) != size or sha256(raw).hexdigest() != digest:
            raise ValueError(f"Wrong source bytes for {name}[{idx}]")
        rows.append(raw)
        digests.append(digest)

    blob = shared.encode_group(rows, mode=mode)
    group = shared.inspect_group(blob)
    restored = shared.decode_group(blob)
    if mode != "auto" and group["mode"] != mode:
        raise ValueError("Unexpected group encoding")
    for idx, raw, data, digest in zip(ids, rows, restored, digests, strict=True):
        if data != raw or sha256(data).hexdigest() != digest:
            raise ValueError(f"Wrong restored bytes for {name}[{idx}]")
    part = dict(shape=list(tensor.shape[:2][::-1]), typ=tensor.typ, size=stride,
                sha256=digests[SLOT], row_sha256=digests, group=group)
    with BytesIO(blob) as f:
        selected = shared.read_row(f, SLOT, digests[SLOT])
    if selected != rows[SLOT]:
        raise ValueError("Individual projection differs from its verified source")
    return rows[SLOT], selected, part


def weights(trace, layer, lib, mode):
    """Round-trip all 24 projections, dequantize one expert from two independent sources."""
    if type(layer) is not int or not 0 <= layer < 40:
        raise ValueError("Expected a Qwen4 layer from 0 to 39")
    original, candidate, proof = {}, {}, {}
    selected = None
    route = trace.routes[0][3 * layer:3 * layer + 3]
    for role, (name, ids, stride) in zip(expert.ROLES, route, strict=True):
        if (name != f"blk.{layer}.ffn_{role}_exps.weight" or len(ids) != 8 or len(set(ids)) != 8
                or (selected is not None and selected != ids)):
            raise ValueError("Unexpected projection order or router choices")
        selected = ids
        raw, restored, part = _group(trace, name, ids, stride, mode)
        if part["typ"] == 14:
            original[role], candidate[role] = _q6_pair(lib, raw, restored, part)
        else:
            original[role] = expert.ggml_matrix(lib, raw, part)
            candidate[role] = expert.dequantize(restored, part)
        if not expert._equal(original[role], candidate[role]):
            raise ValueError(f"AIM and GGML decompression disagree for {name}")
        proof[role] = dict(**part, fp32_sha256=sha256(candidate[role]).hexdigest())
    return original, candidate, selected, proof


def probe(trace, lib, mode, device, directory, layers, runs, preparation):
    for layer in layers:
        start = perf_counter_ns()
        original, candidate, selected, proof = weights(trace, layer, lib, mode)
        ready = perf_counter_ns()
        embedded = expert.graph(original, True)
        external = bound.external_expert.external_graph(candidate)
        built = perf_counter_ns()
        preparation.append(dict(layer=layer, weights_ns=ready-start, graphs_ns=built-ready,
                                total_ns=built-start))
        for batch in (1, 16):
            ref, small = bound.columns(embedded, batch), bound.columns(external, batch)
            shape = (16, original["gate"].shape[1], batch)
            samples = np.random.default_rng(expert.SEED).uniform(-.25, .25, shape).astype("f4")
            result = bound.compare([(ref, None, device), (small, candidate, device)], samples, directory)
            runs.append(dict(layer=layer, selected=selected, expert=selected[SLOT], batch=batch,
                             proof=proof, inputs_sha256=sha256(samples).hexdigest(),
                             embedded_bytes=len(ref), template_bytes=len(small),
                             fp32_bytes=sum(w.nbytes for w in candidate.values()), **result))
            print(layer, selected[SLOT], batch, result["status"], result["different"], flush=True)
    return dict(ort=bound.ort.__version__, provider=bound.gpu.PROVIDER, device=device,
                step=0, router_slot=SLOT, mode=mode, layers=list(layers),
                synthetic_inputs=True, full_shard_verified=False,
                optimization_accepted=False, runs=runs, preparation=preparation,
                scope="One SwiGLU per run. Per layer, weights_ns includes reading, group round-trip, "
                      "verification and two FP32 decoders. graphs_ns covers base graph construction. "
                      "Warm timings include host I/O and exclude preparation and session setup.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=(*shared.MODES, "auto"), required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=DEFAULT_LAYERS, metavar="LAYER",
                        help="Distinct layers 0..39 in test order (default: 0 8 15)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    if len(set(args.layers)) != len(args.layers) or any(not 0 <= i < 40 for i in args.layers):
        parser.error("Use distinct layers from 0 to 39.")
    if (args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()
            or args.output.resolve().is_relative_to(args.directory.resolve())):
        parser.error("Use a new report outside the source directory.")
    runs, preparation = [], []
    try:
        trace = recorded_trace(args.directory)
        libdir = expert.build_engine.library_dir()
        expert.build_engine.verify_runtime(libdir)
        lib = ctypes.CDLL(str(libdir / "ggml-base.dll"))
        report = probe(trace, lib, args.mode, args.device, args.output.parent, args.layers, runs, preparation)
        report["complete"] = True
        code = int(any(run["status"] != "no_warm_regression" for run in runs))
    except Exception as exc:
        report = dict(complete=False, mode=args.mode, layers=args.layers, device=args.device,
                      optimization_accepted=False, runs=runs, preparation=preparation,
                      error=dict(type=type(exc).__name__, message=str(exc)))
        print(f"Expert probe failed: {exc}", file=sys.stderr)
        code = 2
    try:
        write_report(args.output, report)
    except Exception as exc:
        parser.error(str(exc))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
