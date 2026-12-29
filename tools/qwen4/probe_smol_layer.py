"""Audit one SmolLM2 block on DirectML and D3D11, then time residual-only calls."""

import argparse
from contextlib import contextmanager, suppress
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import smol_layer as layer
from tools.qwen4.atomic import write_report
from tools.qwen4.smol_layer_gpu import Layer
from tools.qwen4.smol_mapped import load


TOKENS = (19556, 28)
WARMUP = 4
PAIRS = 20


@contextmanager
def _session(model, matrices, context, directory=None, profiles=None, *, diagnostic=False, capture=False):
    if capture:
        from tools.qwen4.smol_layer_capture import CapturedDirectML as implementation
    else:
        implementation = layer.DirectML
    session = implementation(model, matrices, context, directory, diagnostic=diagnostic, fp32=diagnostic)
    try:
        yield session
    except BaseException:
        # A failed first run can leave an empty profile. Preserve its original error.
        with suppress(Exception):
            session.finish()
        raise
    result = session.finish()
    if profiles is not None:
        profiles["diagnostic" if diagnostic else "optimized"] = result


def _kv_check(triple, k, v):
    """Check that the prefix survives and only the final slot receives K_rot and V."""
    data, key, value = triple
    offset = 0
    for name, width in zip(layer.STAGES, layer.WIDTHS, strict=True):
        if name in ("k_rot", "v"):
            before, after = (k, key) if name == "k_rot" else (v, value)
            if (not np.array_equal(before[:, :-1].view("u4"), after[:, :-1].view("u4"))
                    or not np.array_equal(after[:, -1].reshape(-1).view("u4"),
                                          data[offset:offset+width].view("u4"))):
                return False
        offset += width
    return True


def _scan_attention(gpu, modes, x, expected):
    """Keep inputs and mode selection fixed in the timed path. Explore only here."""
    i = layer.STAGES.index("gqa")
    offset = sum(layer.WIDTHS[:i])
    stop = offset + layer.WIDTHS[i]
    target = expected.view("u4")
    errors = []
    try:
        for gqa in range(256):
            gpu.modes([*modes[:4], gqa])
            actual = gpu.run(x, diagnostic=True)[0].view("u4")
            if not np.array_equal(target[:offset], actual[:offset]):
                raise ValueError("An upstream stage changed during the GQA scan")
            errors.append(int(np.count_nonzero(target[offset:stop] != actual[offset:stop])))
    finally:
        gpu.modes(modes)
    return dict(different_per_mode=errors, minimum=min(errors),
                matching_modes=[i for i, count in enumerate(errors) if not count])


def _controls(model, matrices, context, directory, gpu, samples, *, capture=False, scan=None):
    rows, hidden, controls, profiles = [], [], [], {}
    with _session(model, matrices, context, directory, profiles, diagnostic=True) as diagnostic:
        for token, (x, k, v) in zip(TOKENS, samples, strict=True):
            diagnostic.reset(k, v)
            gpu.reset(k, v, context)
            a, b = diagnostic.run(x), gpu.run(x, diagnostic=True)
            checks = layer.compare(a, b)
            hidden.append((a[0][-layer.WIDTH:].copy(), b[0][-layer.WIDTH:].copy()))
            rows.append(dict(token=token, diagnostic=checks, dml_kv_valid=_kv_check(a, k, v),
                             shader_kv_valid=_kv_check(b, k, v)))
            if scan is not None and context and (checks["first_drift"] == "gqa" or checks["same_bits"]):
                rows[-1]["gqa_scan"] = _scan_attention(gpu, scan, x, a[0])
    with _session(model, matrices, context, directory, profiles, capture=capture) as optimized:
        for row, (x, k, v), (ref, shader) in zip(rows, samples, hidden, strict=True):
            optimized.reset(k, v)
            gpu.reset(k, v, context)
            if capture:
                # Check that replay observes changed contents at fixed addresses.
                plain = optimized.control(x).copy()
                for _ in range(2):
                    if optimized.run(x).tobytes() != plain.tobytes():
                        raise ValueError("Recording or replay changed the DirectML residual")
            a = layer._check(optimized.run(x), (layer.WIDTH,))
            if capture and a.tobytes() != plain.tobytes():
                raise ValueError("DirectML replay differs from the uncaptured control")
            b = layer._check(gpu.run(x), (layer.WIDTH,))
            controls.append((a.copy(), b.copy()))
            row.update(optimized=layer._difference(a, b), dml_stable=a.tobytes() == ref.tobytes(),
                       shader_stable=b.tobytes() == shader.tobytes())
            row["same_bits"] = (row["diagnostic"]["same_bits"] and row["dml_kv_valid"]
                                and row["shader_kv_valid"] and row["dml_stable"] and row["shader_stable"]
                                and not row["optimized"]["different"])
    if not all(p and p["heavy_on_gpu"] for p in profiles.values()):
        raise RuntimeError("Missing GPU placement for an isolated layer")
    return rows, controls, profiles


def _pilot(a, b, samples, controls, context):
    # Both inputs have the same seeded prefix. Recompute the final position
    # in place. All resets, profiling and comparisons stay outside the clock.
    _, k, v = samples[0]
    a.reset(k, v)
    b.reset(k, v, context)
    times = {"A": [], "B": []}
    calls = {"A": a.run, "B": b.run}
    stable = {"A": True, "B": True}
    order, tokens = [], []
    for i in range(WARMUP + PAIRS):
        j = i % len(samples)
        x = samples[j][0]
        pair = "AB" if (i // len(samples)) % 2 == 0 else "BA"
        out = {}
        for arm in pair:
            run = calls[arm]
            start = perf_counter_ns()
            y = run(x)
            elapsed = perf_counter_ns() - start
            if elapsed <= 0:
                raise ValueError("Invalid clock interval")
            out[arm] = y
            if i >= WARMUP:
                times[arm].append(elapsed)
        for arm, expected in zip("AB", controls[j], strict=True):
            y = layer._check(out[arm], (layer.WIDTH,))
            stable[arm] &= y.tobytes() == expected.tobytes()
        if i >= WARMUP:
            order.append(pair)
            tokens.append(TOKENS[j])

    def summary(ns):
        return dict(samples_ns=ns, p50_ns=median(ns), p95_ns=sorted(ns)[math.ceil(.95*len(ns))-1])

    left, right = summary(times["A"]), summary(times["B"])
    changes = {key: 100*(right[key] / left[key] - 1) for key in ("p50_ns", "p95_ns")}
    within = all(100*right[key] <= 101*left[key] for key in changes)
    return dict(A=left, B=right, order=order, tokens=tokens, warmup_pairs=WARMUP, pairs=PAIRS,
                stable=stable, change_percent=changes, within_margin=within)


def _case(args, model, matrices, weights, table, context, directory):
    samples = [layer.sample(table, token, context) for token in TOKENS]
    history = None
    if args.real_kv:
        k, v, history = layer.real_prefix(model, matrices, table, context, directory)
        samples = [(x, k, v) for x, _, _ in samples]
    gpu = Layer(args.dll, args.sha256, weights, context+1)
    try:
        gpu.modes(args.modes)
        rows, controls, profiles = _controls(model, matrices, context, directory, gpu, samples,
                                            capture=args.capture, scan=args.modes if args.scan_gqa else None)
        with _session(model, matrices, context, capture=args.capture) as unprofiled:
            timing = _pilot(unprofiled, gpu, samples, controls, context)
        same = all(r["same_bits"] for r in rows) and all(timing["stable"].values())
        return dict(context=context, adapter=gpu.device, history=history, inputs=rows, profiles=profiles,
                    timing=timing, same_bits=same)
    finally:
        gpu.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("dll", "mapped", "output"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--sha256", required=True, help="Local D3D11 layer library SHA-256")
    p.add_argument("--mapped-sha256", required=True)
    p.add_argument("--contexts", nargs="+", type=int, default=[0, 64, 512])
    p.add_argument("--capture", action="store_true", help="Use verified DML replay as the timed reference")
    p.add_argument("--real-kv", action="store_true", help="Build KV in a native one-pass DML prefill")
    p.add_argument("--scan-gqa", action="store_true", help="Diagnose 256 reduction modes outside timing")
    p.add_argument("--modes", nargs=5, type=int, default=[0, 0, 0, 1, 0],
                   metavar=("NORM", "POST", "NEXT", "ROPE", "GQA"))
    args = p.parse_args(argv)
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        p.error("Expected a new report in an existing directory")
    if (len(set(args.contexts)) != len(args.contexts) or any(not 0 <= n < layer.MAX_CAPACITY for n in args.contexts)
            or any(not 0 <= v <= hi for v, hi in zip(args.modes, (1023, 1023, 1023, 2, 255), strict=True))):
        p.error("Invalid contexts or shader modes")
    report = dict(complete=False, optimization_accepted=False, cases=[], modes=args.modes, capture=args.capture,
                  mapped_sha256=args.mapped_sha256, dll_sha256=args.sha256, ort=layer.ort.__version__,
                  provider=layer.smol.gpu.PROVIDER, device=0, seed=None if args.real_kv else 25,
                  real_kv=args.real_kv, scan_gqa=args.scan_gqa, margin_percent=1,
                  scope="Layer 0. A optimized DirectML, B D3D11. "
                        "Timing covers unprofiled one-token calls with one final residual read. "
                        "Pilot only. No end-to-end inference or release decision.")
    try:
        blob, matrices, table, layout = load(args.mapped, args.mapped_sha256)
        report["source"] = layout["source"]
        model, weights = layer.prepare(blob, matrices)
        with layer.smol.gpu._profile_directory(args.output.parent) as tmp:
            for n in args.contexts:
                report["cases"].append(_case(args, model, matrices, weights, table, n, tmp))
        report["same_bits"] = all(r["same_bits"] for r in report["cases"])
        report["within_margin"] = all(r["timing"]["within_margin"] for r in report["cases"])
        report["complete"] = True
        code = int(not (report["same_bits"] and report["within_margin"]))
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"Layer probe failed: {exc}", file=sys.stderr)
        code = 2
    try:
        write_report(args.output, report)
    except (OSError, ValueError) as exc:
        print(f"Cannot save report: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
