"""Audit one native / variant / variant / native block from probe_smol_ram."""

import argparse
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4.probe_smol_generation import MODEL, VOCAB, gpu
from tools.qwen4.smol_resident import MODES


_COMMON = ("ort", "provider", "device", "settings", "steps", "prompt_id", "repeats")
_ARM = ("mode", "archive", "post", "feed", "layout", "placement")
_BYTES = ("private_bytes", "peak_working_set_bytes", "peak_pagefile_bytes", "gpu_shared_bytes")


def _hex(value, n=64):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{n}}}", value)


def _positive(value):
    return type(value) is int and value > 0


def _check_bf16_head(q, steps):
    layout = q["layout"]
    api = "d3d11" if q["mode"] == "d3d11-head" else "opencl"
    shape, backend = layout.get("table_shape"), layout.get(api)
    if (q["post"] or q["feed"] or shape != [576, VOCAB] or not all(map(_positive, shape))
            or not _positive(layout.get("table_bytes")) or layout["table_bytes"] != 576 * VOCAB * 2
            or not _hex(layout.get("table_sha256"))
            or not _positive(layout.get("external_count")) or layout["external_count"] != 210):
        raise ValueError("Invalid BF16 table or graph options")
    fields = ("device", "driver", "platform") if api == "opencl" else ("device", "platform")
    digest = "kernel_sha256" if api == "opencl" else "dll_sha256"
    if (q["device"] != 0 or not isinstance(backend, dict) or backend.get("device_type") != "GPU"
            or not _hex(backend.get(digest))
            or any(not isinstance(backend.get(k), str) or not backend[k].strip() for k in fields)):
        raise ValueError("Missing GPU or projection identity")
    calls = q.get(api + "_calls")
    expected = (q["repeats"] + 2) * steps
    if (not isinstance(calls, dict) or set(calls) != {"lookup", "project"}
            or any(not _positive(n) or n != expected for n in calls.values())):
        raise ValueError("Incomplete GPU lookup or projection count")


def _check_mapped(layout):
    """Reconstruct AIMMAP v1 metadata for this pinned SmolLM2 export."""
    from tools.qwen4 import inline_pack, smol_body as body, smol_mapped as image

    mapped, source = layout["mapped"], layout["source"]
    if not isinstance(mapped, dict) or not _hex(mapped.get("sha256")):
        raise ValueError("Invalid mapped D3D11 digest")
    table = 2 * body._WIDTH * body._VOCAB
    payload = body._TOTAL - table
    count = body._PROJECTIONS + 1
    # These are the byte counts of the pinned ONNX before and after removing
    # its 211 matrices, then after rewriting the two ports and initializers.
    original, stripped, graph = 540345794, 2413217, 2433564
    proof = dict(sha256=MODEL)
    if source != proof:
        blocks, packed = source.get("blocks"), source.get("packed_bytes")
        if (not _hex(source.get("archive_sha256")) or not _positive(blocks)
                or blocks > 65536 or blocks * inline_pack._LIMIT < original or not _positive(packed)):
            raise ValueError("Invalid mapped archive proof")
        overhead = inline_pack._PREFIX.size + blocks * inline_pack._RECORD.size + 32
        if not overhead + blocks <= packed <= overhead + original + (original >> 8) + 128 * blocks:
            raise ValueError("Invalid mapped archive size")
        proof.update(archive_sha256=source["archive_sha256"], restored_sha256=MODEL, exact=True,
                     raw_bytes=original, packed_bytes=packed, blocks=blocks, matrices=count,
                     matrix_bytes=body._TOTAL, max_matrix_bytes=2*table, model_bytes=stripped)
    expected = dict(matrix_count=count, fp32_matrix_bytes=body._TOTAL, external_count=count-1,
                    external_bytes=payload-table, table_bytes=table, table_fp32_bytes=2*table,
                    table_shape=[body._WIDTH, body._VOCAB], table_sha256=layout["table_sha256"],
                    resident_bytes=payload, scale_bytes=0, compact_count=1,
                    graph_bytes=graph, graph_sha256=layout["graph_sha256"], source=proof)
    meta = image._json(expected)
    # For this export every matrix occupies a whole number of 4096-byte
    # pages. Only the gap between the graph and the first matrix is padded.
    prefix = image._HEADER.size + len(meta) + graph
    size = prefix + (-prefix % image._ALIGN) + payload
    image._report(expected, mapped["sha256"], size, prefix)
    actual = {k: v for k, v in layout.items() if k != "d3d11"}
    if image._json(actual) != image._json(expected):
        raise ValueError("Inconsistent mapped image layout or source proof")


def _check_d3d11(q, steps):
    layout, p = q["layout"], q["placement"]
    if "mapped" in layout:
        _check_mapped(layout)
    enabled = layout["d3d11"].get("prefetch", False)
    if type(enabled) is not bool or enabled != ("prefetch" in q):
        raise ValueError("Inconsistent D3D11 prefetch configuration")
    if enabled:
        runs = q["repeats"] + 2
        counters = q["prefetch"]
        expected = dict(combined=runs * steps, hits=runs * (steps - 1), misses=runs, mismatches=0)
        if counters != expected or any(type(n) is not int for n in counters.values()):
            raise ValueError("Expected one cold lookup and all remaining prefetch hits per run")

    # Placement totals alone can hide a missing projection in one step
    # compensated by an extra projection in another. Check each ORT step.
    dispatch = q.get("dispatch")
    if (not isinstance(dispatch, dict) or p["gpu_compute_or_fused_per_step"] != [240] * steps
            or p["gpu_ops"].get("MatMul") != 210 * steps
            or p["gpu_ops"].get("GroupQueryAttention") != 30 * steps):
        raise ValueError("Unexpected D3D11 body placement")
    for section, key, count in (("dml_ops", "MatMul", 210), ("dml_ops", "GroupQueryAttention", 30),
                                ("dml_groups", "head_matmul", 0)):
        group = dispatch.get(section)
        item = group.get(key) if isinstance(group, dict) else None
        if (not isinstance(item, dict) or item.get("first_calls") != count
                or item.get("calls") != count * (steps - 1) or item.get("calls_per_step") != [count] * (steps - 1)
                or any(type(n) is not int for n in (item["first_calls"], item["calls"], *item["calls_per_step"]))):
            raise ValueError(f"Unexpected DML dispatch count for {key}")


def _check_arm(q, steps):
    mode, layout, p = q["mode"], q["layout"], q["placement"]
    if any(type(q[k]) is not bool for k in ("archive", "feed", "post")):
        raise ValueError("Invalid graph options")
    if ("mapped" in layout and (q["archive"] or mode != "d3d11-head")
            or "reference_file_checked" in q and (
                "mapped" not in layout or type(q["reference_file_checked"]) is not bool)):
        raise ValueError("Invalid mapped D3D11 options")
    if mode in ("native", "shared"):
        if (q["archive"] or q["post"] or q["feed"] or not _hex(layout["sha256"])
                or (mode == "native") != (layout["sha256"] == MODEL)):
            raise ValueError("Invalid original or shared-table graph")
    else:
        source = layout.get("source")
        if (mode not in (*MODES, "bf16-head", "d3d11-head") or not _hex(layout.get("graph_sha256"))
                or not isinstance(source, dict) or source.get("sha256") != MODEL or (q["archive"] and (
                    source.get("exact") is not True or source.get("restored_sha256") != MODEL
                    or not _hex(source.get("archive_sha256"))))):
            raise ValueError("Invalid resident graph or source digest")
        if mode in ("bf16-head", "d3d11-head"):
            _check_bf16_head(q, steps)
    for key in ("gpu_ops", "cpu_shape", "cpu_copies", "cpu_compute", "cpu_heavy"):
        if not isinstance(p[key], dict) or not all(_positive(n) for n in p[key].values()):
            raise ValueError(f"Invalid operator counts for {key}")
    kernels, compute = p["gpu_kernels_per_step"], p["gpu_compute_or_fused_per_step"]
    heavy = sum(n for op, n in p["gpu_ops"].items()
                if any(k in op for k in ("MatMul", "Gemm", "Attention", "DmlFusedNode")))
    if (p["heavy_on_gpu"] is not True or p["gpu_every_step"] is not True
            or p["cpu_compute"] or p["cpu_heavy"] or len(kernels) != steps or len(compute) != steps
            or any(not _positive(c) or not _positive(k) or c > k for c, k in zip(compute, kernels))
            or sum(kernels) != sum(p["gpu_ops"].values()) or sum(compute) != heavy):
        raise ValueError("Incomplete or inconsistent GPU placement")
    if mode == "d3d11-head":
        _check_d3d11(q, steps)


def _metrics(pair, steps):
    runs = [r["step_ns"] for q in pair for r in q["runs"]]
    metrics = dict(prepare_ns=median(q["prepare_ns"] for q in pair),
                   session_ns=median(q["session_ns"] for q in pair),
                   tokens_s=median(steps * 1e9 / sum(t) for t in runs),
                   decode_tokens_s=median((steps - 1) * 1e9 / sum(t[1:]) for t in runs))
    for k in _BYTES:
        values = [q["memory"]["final"][k] for q in pair]
        if any(n is not None and (type(n) is not int or n < 0) for n in values):
            raise ValueError(f"Invalid memory gauge {k}")
        metrics[k] = None if None in values else median(values)
    return metrics


def compare(block):
    if len(block) != 4 or block[0]["mode"] != "native" or block[1]["mode"] == "native":
        raise ValueError("Expected native, variant, variant, native")
    ids, starts = [q.get("run_id") for q in block], [q.get("started_ns") for q in block]
    if (not all(_hex(i, 32) for i in ids) or len(set(ids)) != 4 or not all(map(_positive, starts))
            or any(t >= u for t, u in zip(starts, starts[1:]))):
        raise ValueError("Expected four distinct runs in strict chronological order")
    ends = [q.get("finished_ns") for q in block]
    if (not all(map(_positive, ends)) or any(s >= e for s, e in zip(starts, ends))
            or any(e >= s for e, s in zip(ends, starts[1:]))):
        raise ValueError("Missing end time or overlapping measurements")
    ref = block[0]
    common = {k: ref[k] for k in _COMMON}
    steps, repeats = ref["steps"], ref["repeats"]
    first = ref["profiled"]
    if (ref["provider"] != gpu.PROVIDER or not isinstance(ref["ort"], str) or not ref["ort"]
            or not isinstance(ref["settings"], dict) or not _positive(steps) or not 2 <= steps <= 64
            or not _positive(repeats) or repeats > 10):
        raise ValueError("Invalid settings or measurement bounds")
    for q, peer in zip(block, (ref, block[1], block[1], ref)):
        if (type(q["device"]) is not int or q["device"] < 0 or type(q["prompt_id"]) is not int
                or not 0 <= q["prompt_id"] < VOCAB or type(q["steps"]) is not int
                or type(q["repeats"]) is not int or any(q[k] != ref[k] for k in _COMMON)
                or any(q[k] != peer[k] for k in _ARM)
                or "error" in q or any(q[k] is not True for k in ("complete", "same_tokens", "same_logits"))
                or not _positive(q["prepare_ns"]) or not _positive(q["session_ns"])
                or not isinstance(q["runs"], list) or len(q["runs"]) != repeats):
            raise ValueError("Mismatched variants, settings or incomplete reports")
        _check_arm(q, steps)
        measured = q["prepare_ns"] + q["session_ns"]
        for r in (q["profiled"], q["warmup"], *q["runs"]):
            if (any(not isinstance(r[k], list) or len(r[k]) != steps
                    for k in ("tokens", "logits_sha256", "step_ns"))
                    or not all(map(_positive, r["step_ns"]))
                    or not all(map(_hex, r["logits_sha256"]))
                    or any(type(t) is not int or not 0 <= t < VOCAB for t in r["tokens"])
                    or r["tokens"] != first["tokens"] or r["logits_sha256"] != first["logits_sha256"]):
                raise ValueError("Invalid timings, token drift or different logit bits")
            measured += sum(r["step_ns"])
        if measured > q["finished_ns"] - q["started_ns"]:
            raise ValueError("Measured intervals exceed process duration")
    a, b = _metrics((block[0], block[3]), steps), _metrics(block[1:3], steps)
    delta = {k: b[k] - a[k] if None not in (a[k], b[k]) else None for k in a}
    percent = {k: 100 * d / a[k] if d is not None and a[k] else None for k, d in delta.items()}
    variant = {k: block[1][k] for k in _ARM}
    if variant["mode"] in ("bf16-head", "d3d11-head"):
        api = "opencl" if variant["mode"] == "bf16-head" else "d3d11"
        variant[api + "_calls_per_report"] = block[1][api + "_calls"]
        if api == "d3d11" and "prefetch" in block[1]:
            variant["prefetch_per_report"] = block[1]["prefetch"]
        variant["device_note"] = "Matching physical adapters across APIs requires independent evidence."
    return dict(**common, run_ids=ids, started_ns=starts, finished_ns=ends, tokens=first["tokens"],
                logits_sha256=first["logits_sha256"], checked_runs=4 * (2 + repeats),
                same_tokens=True, same_logits=True, optimization_accepted=False,
                A={**{k: ref[k] for k in _ARM}, **a}, B={**variant, **b},
                delta_b_minus_a=delta, change_percent=percent,
                scope="One ABBA block. Speed medians pool timed runs only. Setup and final process "
                      "gauges use two samples per arm. Memory counters overlap. Missing gauges stay "
                      "null. Matching hashes on this prompt do not guarantee performance parity.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        result = compare([json.loads(f.read_text("utf8")) for f in args.reports])
        write_report(args.output, result)
    except (ValueError, KeyError, TypeError, OSError, AttributeError, OverflowError, RecursionError) as exc:
        print(f"Invalid comparison: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
