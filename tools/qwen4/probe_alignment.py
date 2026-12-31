"""Compare expert neurons without using the held-out coordinates to find the mapping.

Offline experiment on the first step of a pinned route. The storage test restores
the original GGUF layout before inference. No approximate replacement is allowed.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.align import align
from tools.qwen4.moe import projection
from tools.qwen4.rowdelta import encode_delta, decode_delta, inspect_delta
from tools.qwen4.shared import encode_group, decode_group, inspect_group
from tools.qwen4.atomic import write_report
from tools.qwen4.bench_experts import recorded_trace
from tools.qwen4 import probe_shared_gpu as shared, probe_expert_gpu as expert


def coordinates(weights, order):
    """Apply the same coordinate change to the input and output residual stream."""
    return dict(gate=weights["gate"][:, order].copy(), up=weights["up"][:, order].copy(),
                down=weights["down"][order, :].copy())


def split_order(width, chunk):
    """After reordering, alternating columns select alternating, disjoint chunks."""
    if type(chunk) is not int or chunk <= 0 or width % (2 * chunk):
        raise ValueError("Expected pairs of full channel chunks")
    return np.arange(width).reshape(-1, 2, chunk).transpose(0, 2, 1).ravel()


def compare_alignment(base, target, *, chunk, seed):
    width = base["gate"].shape[1]
    order = split_order(width, chunk)
    if chunk != 1:
        base, target = coordinates(base, order), coordinates(target, order)
    perm, signs, stats = align(base, target)
    # Negative control: same input permutation for gate/up, a separate output
    # permutation for down. Keep the held-out coordinates intact and refit.
    shuffled = np.arange(width)
    shuffled[::2] = np.random.default_rng(seed).permutation(shuffled[::2])
    control = {role: target[role][:, shuffled].copy() for role in ("gate", "up")}
    shuffled[::2] = np.random.default_rng(seed + 50000).permutation(shuffled[::2])
    control["down"] = target["down"][shuffled, :].copy()
    _, _, noise = align(base, control)
    stats.update(control_train=noise["train"], control_test=noise["test"],
                 control_top=noise["top"], control_strong_test=noise["strong_test"],
                 perm_sha256=sha256(perm.astype("<i4").tobytes()).hexdigest(),
                 signs_sha256=sha256(signs.astype("i1").tobytes()).hexdigest())
    return perm, signs, stats


def _neurons(weights, ids):
    return dict(gate=weights["gate"][ids], up=weights["up"][ids], down=weights["down"][:, ids])


def cross_checks(base, target, seed):
    """Same candidate count for within- and between-expert controls."""
    rng = np.random.default_rng(seed + 90000)
    hidden, width = base["gate"].shape
    left, right = np.split(rng.permutation(hidden), 2)
    left_base, right_base = _neurons(base, left), _neurons(base, right)
    left_target, right_target = _neurons(target, left), _neurons(target, right)
    def held(a, b):
        return align(a, b)[2]["test"]["mean"]
    def split(order):
        return held(coordinates(base, order), coordinates(target, order))
    return dict(within_base=held(left_base, right_base),
                within_target=held(left_target, right_target),
                across=held(left_base, right_target),
                contiguous=split(split_order(width, width // 2)),
                random=split(rng.permutation(width)))


def source(trace, layer):
    parts, rows, selected = {}, {}, None
    route = trace.routes[0][layer*3:layer*3+3]
    for role, (name, ids, stride) in zip(expert.ROLES, route, strict=True):
        if (name != f"blk.{layer}.ffn_{role}_exps.weight" or len(ids) != 8 or len(set(ids)) != 8
                or (selected is not None and selected != ids)):
            raise ValueError("Invalid layer, role or router choices")
        selected = ids
        tensor = trace.tensors[name]
        rows[role] = []
        for idx in ids:
            offset, length = projection(tensor, idx)
            if stride != length:
                raise ValueError("Unexpected projection size")
            raw = trace.read_range(offset, length)
            if len(raw) != length or sha256(raw).hexdigest() != trace.digests[name, idx]:
                raise ValueError(f"Original bytes differ for {name} [{idx}]")
            rows[role].append(raw)
        parts[role] = dict(typ=tensor.typ, size=stride, shape=list(tensor.shape[:2][::-1]))
    return rows, parts, selected


def decode(raw, parts, lib):
    """Independent reference from GGML and actual decoded AIM candidate."""
    original, candidate = {}, {}
    for role, (before, after) in raw.items():
        part = parts[role]
        if before != after:
            raise ValueError(f"Byte mismatch for {role}")
        if part["typ"] == 14:
            original[role], candidate[role] = shared._q6_pair(lib, before, after, part)
        else:
            original[role] = expert.ggml_matrix(lib, before, part)
            candidate[role] = expert.dequantize(after, part)
        if not expert._equal(original[role], candidate[role]):
            raise ValueError(f"FP32 mismatch for {role}")
    return original, candidate


def group(raw):
    packed = encode_group(raw)
    recovered = decode_group(packed)
    if recovered != raw:
        raise ValueError("Group restoration failed")
    return recovered, dict(bytes=len(packed), mode=inspect_group(packed)["mode"])


def correction(base, target, perm):
    """A sign on the analytical match never flips bits in a stored GGUF row."""
    blob = encode_delta(base, target, perm)
    restored = decode_delta(base, blob)
    if restored != target:
        raise ValueError("Correction failed to recover the original row order")
    info = inspect_delta(blob)
    return restored, {k: info[k] for k in ("mode", "total_bytes", "map_bytes", "changed_rows",
                                           "header_bytes", "payload_bytes", "mask_bytes")}


def neuron_report(trace, layer, lib, device, directory):
    """Choose one pair per layer by training scores alone, before running the GPU probe."""
    from tools.qwen4.probe_neuron_gpu import neuron_control
    rows, parts, ids = source(trace, layer)

    def verified(pos):
        return decode({k: (v[pos], v[pos]) for k, v in rows.items()}, parts, lib)[0]

    base = verified(0)
    best = None
    candidates = []
    for pos, idx in enumerate(ids[1:], 1):
        target = verified(pos)
        _, _, stats = align(base, target)
        top = stats["top"]
        candidates.append(dict(expert=idx, train=top["train"]))
        if best is None or top["train"] > best[0]["train"]:
            best = top, idx, target
    top, idx, target = best
    measurement = neuron_control(base, target, top, device, directory)
    return dict(layer=layer, base=ids[0], expert=idx, candidates=candidates, top=top,
                gpu=measurement)


def layer_report(trace, layer, lib, gpu=None):
    rows, parts, ids = source(trace, layer)
    control, bases, base_bytes = {}, {}, {}
    for role, matrices in rows.items():
        original, control[role] = group(matrices)
        if role == "down":
            # A hidden neuron is a column of down. A GGUF block shares quantization
            # metadata across columns. Never permute those packed bytes as whole rows.
            down = original
            base_bytes[role] = control[role]["bytes"]
            bases[role] = down[0]
        else:
            single, info = group(matrices[:1])
            base_bytes[role] = info["bytes"]
            bases[role] = single[0]

    base, _ = decode({k: (rows[k][0], v) for k, v in bases.items()}, parts, lib)
    pairs = []
    for pos, idx in enumerate(ids[1:], 1):
        target = {}
        for role, data in rows.items():
            raw = data[pos]
            part = parts[role]
            target[role] = (shared._q6_pair(lib, raw, raw, part)[0] if part["typ"] == 14
                            else expert.ggml_matrix(lib, raw, part))
        seed = 2506 + 8 * layer + pos
        perm, signs, primary = compare_alignment(base, target, chunk=1, seed=seed)
        _, _, blocked = compare_alignment(base, target, chunk=256, seed=seed)
        corrections = {}
        decoded = {"down": (rows["down"][pos], down[pos])}
        identity = np.arange(len(perm))
        random_order = np.random.default_rng(seed + 100000).permutation(identity)
        for role in ("gate", "up"):
            raw = rows[role][pos]
            restored, corrections[role] = correction(bases[role], raw, perm)
            for label, order in (("identity", identity), ("random", random_order)):
                _, reference = correction(bases[role], raw, order)
                corrections[role][label + "_bytes"] = reference["total_bytes"]
            decoded[role] = (raw, restored)
        original, restored = decode(decoded, parts, lib)
        if not all(expert._equal(target[k], original[k]) for k in target):
            raise ValueError("Reference changed during analysis")
        pairs.append(dict(expert=idx, seed=seed, primary=primary, blocked=blocked,
                          corrections=corrections))
        if pos == 1:
            pairs[-1]["cross_checks"] = cross_checks(base, target, seed)
        # Decide which pair to run before observing its similarity or compression.
        if pos == 1 and gpu is not None:
            pairs[-1]["gpu"] = gpu(original, restored, perm, signs)

    direct = sum(c["bytes"] for c in control.values())
    deltas = [c for pair in pairs for c in pair["corrections"].values()]
    cost = sum(base_bytes.values()) + sum(c["total_bytes"] for c in deltas)
    return dict(layer=layer, base=ids[0], roles=parts, pairs=pairs, control=control,
                base_and_down=base_bytes, group_bytes=direct, delta_bytes=cost,
                map_bytes=sum(c["map_bytes"] for c in deltas),
                gguf_bytes=sum(sum(map(len, v)) for v in rows.values()))


def summary(layers):
    if not layers:
        raise ValueError("Empty selection")
    pairs = [p for layer in layers for p in layer["pairs"]]
    result = dict(layers=len(layers), pairs=len(pairs),
                  correction_modes=dict(Counter(c["mode"] for p in pairs for c in p["corrections"].values())),
                  smaller_layers=sum(a["delta_bytes"] < a["group_bytes"] for a in layers),
                  **{k: sum(a[k] for a in layers)
                     for k in ("group_bytes", "delta_bytes", "map_bytes", "gguf_bytes")})
    for label in ("identity", "random"):
        result[label + "_bytes"] = sum(
            sum(a["base_and_down"].values()) + sum(c[label + "_bytes"]
                for p in a["pairs"] for c in p["corrections"].values()) for a in layers)
    for key in ("primary", "blocked"):
        values = [p[key] for p in pairs]
        scores = {metric: mean(r[metric]["mean"] for r in values)
                  for metric in ("train", "test", "baseline", "control_train", "control_test")}
        result[key] = dict(**scores,
            neurons=sum(v["hidden"] for v in values),
            exact={k: sum(v["exact"][k] for v in values) for k in ("all", *expert.ROLES)},
            test_roles={k: mean(v["test"][k] for v in values) for k in expert.ROLES},
            strong_test=sum(v["strong_test"] for v in values),
            control_strong_test=sum(v["control_strong_test"] for v in values),
            top_train=mean(v["top"]["train"] for v in values),
            top_test=mean(v["top"]["test"] for v in values),
            control_top_test=mean(v["control_top"]["test"] for v in values),
            layers_ahead=sum(sum(p[key]["test"]["mean"]-p[key]["control_test"]["mean"]
                                 for p in layer["pairs"]) > 0 for layer in layers))
    return result


def _inputs(directory):
    trace = recorded_trace(directory)
    libdir = expert.build_engine.library_dir()
    expert.build_engine.verify_runtime(libdir)
    return trace, ctypes.CDLL(str(libdir / "ggml-base.dll"))


def _layer_worker(args):
    directory, layer = args
    trace, lib = _inputs(directory)
    return layer_report(trace, layer, lib)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--layers", nargs="+", type=int, default=list(range(40)))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--gpu", action="store_true", help="Compare the first target of each layer on Arc")
    mode.add_argument("--neurons", action="store_true", help="Test the top training pair on held-out channels on Arc")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = p.parse_args(argv)
    if (args.gpu or args.neurons) and args.workers != 1:
        p.error("GPU measurement requires one worker")
    if len(set(args.layers)) != len(args.layers) or any(not 0 <= i < 40 for i in args.layers):
        p.error("Use distinct layers from 0 to 39")
    if (args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()
            or args.output.resolve().is_relative_to(args.directory.resolve())):
        p.error("Use a new report outside the source directory.")
    layers = []
    report = dict(complete=False, layers=layers, optimization_accepted=False, route_step=0,
                  device=args.device if args.gpu or args.neurons else None,
                  experiment="neuron" if args.neurons else "alignment",
                  workers=args.workers, requested_layers=args.layers,
                  scope="One GGUF router step, common external expert IDs. GPU inputs are synthetic.")
    gpu = None
    try:
        if args.gpu:
            from tools.qwen4.probe_order_gpu import compare_order
            from tools.qwen4.probe_down_order import down_control

            def gpu(original, restored, perm, signs):
                result = compare_order(original, restored, perm, signs, args.device, args.output.parent)
                result["down_control"] = down_control(original, perm, args.device, args.output.parent)
                return result
        if args.workers == 1:
            trace, lib = _inputs(args.directory)
            for layer in args.layers:
                if args.neurons:
                    data = neuron_report(trace, layer, lib, args.device, args.output.parent)
                else:
                    data = layer_report(trace, layer, lib, gpu)
                layers.append(data)
                print("Verified layer", layer, flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for data in pool.map(_layer_worker, [(args.directory, i) for i in args.layers]):
                    layers.append(data)
                    print(data["layer"], data["group_bytes"], data["delta_bytes"], flush=True)
        if not args.neurons:
            report.update(exact_bytes=True, summary=summary(layers))
        report["complete"] = True
        code = 0
        if args.gpu:
            for layer in layers:
                test = layer["pairs"][0]["gpu"]
                controls = test["down_control"]
                if (not test["reference_stable"] or not test["restored_exact"]
                        or not controls["reference_stable"] or not controls["integer_exact"]
                        or test["restored"]["status"] != "no_warm_regression"):
                    code = 1
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"Alignment failed: {exc}", file=sys.stderr)
        code = 2
    try:
        write_report(args.output, report)
    except Exception as exc:
        p.error(str(exc))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
