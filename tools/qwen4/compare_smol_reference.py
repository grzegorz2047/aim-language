"""Screen four original SmolLM2 GPU modes. Rank warm medians per workload."""

import argparse
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4 import probe_smol_reference as probe
from tools.qwen4.probe_smol_generation import MODEL, TOKENIZER, VOCAB, _settings, gpu


def _placement(p, capture, steps, legacy):
    flags = [disabled or (i == 0 and n > 1) for n in probe.LENGTHS
             for disabled in ((True, False) if capture else (True,)) for i in range(steps)]
    recorded = sum(flags) + int(capture)
    if (p["heavy_on_gpu"] is not True or p["gpu_every_step"] is not True
            or p["cpu_compute"] != {} or p["cpu_heavy"] != {}):
        raise ValueError("Missing GPU computation or CPU fallback")
    kernels, compute = p["gpu_kernels_per_step"], p["gpu_compute_or_fused_per_step"]
    ops = p["gpu_ops"]
    if (len(kernels) != recorded or len(compute) != recorded
            or any(type(c) is not int or type(k) is not int or not 0 < c <= k for c, k in zip(compute, kernels))
            or any(type(n) is not int or n <= 0 for key in ("gpu_ops", "cpu_shape", "cpu_copies")
                   for n in p[key].values())
            or sum(ops.values()) != sum(kernels)
            or sum(v for k, v in ops.items() if any(t in k for t in ("MatMul", "Gemm", "Attention", "DmlFusedNode")))
               != sum(compute)):
        raise ValueError("Inconsistent GPU profile")
    if legacy and not {"controls", "node_counts", "runs_without_nodes"}.intersection(p):
        return
    counts = p["node_counts"]
    traced = [n for n in counts if n]
    cpu = sum(sum(p[k].values()) for k in ("cpu_shape", "cpu_copies"))
    if (p["controls"] != flags or any(type(f) is not bool for f in p["controls"])
            or len(counts) != len(flags) or any(type(n) is not int or n < 0 for n in counts)
            or len(traced) != recorded or any(n < k for n, k in zip(traced, kernels))
            or sum(counts) != sum(kernels) + cpu or type(p["runs_without_nodes"]) is not int
            or p["runs_without_nodes"] != len(flags) - recorded
            or capture and not probe.replay_observed(p)):
        raise ValueError("Invalid control or replay signature")


def _run(r, length, steps, seen):
    uid, t = r["run_id"], r["step_ns"]
    if (not re.fullmatch("[0-9a-f]{32}", uid) or uid in seen
            or not isinstance(t, list) or len(t) != steps or any(type(v) is not int or v <= 0 for v in t)):
        raise ValueError("Reused run or malformed step timings")
    seen.add(uid)
    ids, tokens, hashes = probe.identity(r)
    if (not all(isinstance(v, list) for v in (ids, tokens, hashes))
            or len(ids) != length or len(tokens) != steps or len(hashes) != steps
            or any(type(v) is not int or not 0 <= v < VOCAB for v in ids+tokens)
            or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes)):
        raise ValueError("Missing prompt, tokens or full logit digests")
    metrics = dict(ttft_ns=t[0], elapsed_ns=sum(t), decode_tokens_s=(steps-1)*1e9/sum(t[1:]),
                   p50_step_ns=median(t[1:]), p95_step_ns=probe.percentile(t[1:], .95))
    if r["metrics"] != metrics or any(type(v) not in (int, float) for v in r["metrics"].values()):
        raise ValueError("Run metrics disagree with step times")
    return metrics


def _screen(q, base, seen, original, *, external_sha256=None):
    mode, steps, repeats = q["mode"], q["steps"], q["repeats"]
    capture = mode.endswith("capture")
    settings = _settings(0, False)
    if capture:
        settings["session_config"]["ep.dml.enable_graph_capture"] = "1"
    if external_sha256 is not None:
        if (original or not capture or q.get("source_kind") != "external"
                or q["layout"]["sha256"] != external_sha256):
            raise ValueError("Wrong external control")
    elif q.get("source_kind", "native") != "native" or "layout" in q:
        raise ValueError("Expected the original ONNX model")
    if (q["complete"] is not True or "error" in q or "memory_stages" in q or q["optimization_accepted"] is not False
            or q.get("no_replay", False) is not False
            or q["model_sha256"] != MODEL or q["tokenizer_sha256"] != TOKENIZER
            or q["provider"] != gpu.PROVIDER or type(q["device"]) is not int or q["device"] != 0
            or not isinstance(q["ort"], str) or not q["ort"] or q["ort"] != base["ort"]
            or q["settings"] != settings or q["capacity"] != probe.CAPACITY
            or q["fixed_kv"] != (probe.CAPACITY if mode.startswith("fixed") else None)
            or q["capture_requested"] is not capture or q["capture_verified"] is not capture
            or type(steps) is not int or not 2 <= steps <= 56 or type(repeats) is not int or not 1 <= repeats <= 10
            or type(q["first"]) is not int or q["first"] not in probe.LENGTHS
            or original and (mode != "default" or steps < base["steps"] or q.get("stable_io", False) is not False)
            or not original and (q.get("stable_io") is not True
                                 or (steps, repeats, q["first"]) != (base["steps"], base["repeats"], base["first"]))):
        raise ValueError("Inconsistent or incomplete reference configuration")
    _placement(q["placement"], capture, steps, original and "stable_io" not in q)
    if tuple(case["length"] for case in q["cases"]) != probe.LENGTHS:
        raise ValueError("Expected the complete prompt suite")
    cold = _run(q["first_request"], q["first"], steps, seen)
    outcomes, scores = {}, {}
    prefix = [19556]
    for case in q["cases"]:
        n, warm, runs = case["length"], case["warmup"], case["runs"]
        keys = _run(warm, n, steps, seen)
        if (type(n) is not int or len(runs) != repeats or warm["prompt_ids"][:len(prefix)] != prefix
                or n == q["first"] and probe.identity(q["first_request"]) != probe.identity(warm)
                or any(probe.identity(r) != probe.identity(warm) for r in runs)):
            raise ValueError("Prompt, token or full logit drift within a mode")
        prefix = warm["prompt_ids"]
        measures = [_run(r, n, steps, seen) for r in runs]
        scores[n] = {k: median(m[k] for m in measures) for k in keys}
        if case["medians"] != scores[n]:
            raise ValueError("Reported medians disagree with timed runs")
        outcomes[n] = (prefix, warm["tokens"][:base["steps"]], warm["logits_sha256"][:base["steps"]])
    return outcomes, scores, cold


def compare(reports, *, original=None):
    modes = {q["mode"]: q for q in reports}
    if len(reports) != len(probe.MODES) or set(modes) != set(probe.MODES):
        raise ValueError("Expected each of the four stable I/O modes once")
    base = modes["default"]
    seen, reference, scores, first = set(), None, {}, {}
    for name in probe.MODES:
        outcomes, scores[name], first[name] = _screen(modes[name], base, seen, False)
        if reference is not None and outcomes != reference:
            raise ValueError(f"Different prompt, tokens or logit bits in {name}")
        reference = outcomes
    if original is not None and _screen(original, base, seen, True)[0] != reference:
        raise ValueError("Different prompt, tokens or logit bits against original")
    rows = []
    for length in probe.LENGTHS:
        measured = {name: scores[name][length] for name in probe.MODES}
        best, fastest = {}, {}
        for key in measured["default"]:
            choose = max if key == "decode_tokens_s" else min
            best[key] = choose(r[key] for r in measured.values())
            fastest[key] = [m for m, r in measured.items() if r[key] == best[key]]
        rows.append(dict(length=length, medians=measured, fastest=fastest,
                         decode_tokens_s_reference=best["decode_tokens_s"]))
    return dict(complete=True, optimization_accepted=False, same_bits=True, original_checked=original is not None,
                checked_runs=len(seen), ort=base["ort"], device=0, provider=gpu.PROVIDER, model_sha256=MODEL,
                steps=base["steps"], repeats=base["repeats"], first=base["first"], first_request=first, rows=rows,
                scope="Warm pilot medians per metric and prompt. First requests separate. Optional original "
                      "checks prompt IDs, predictions and full logit hashes through the screened step count only. "
                      "Replay evidence comes from separate profiled sessions. No statistical acceptance.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs=4)
    p.add_argument("--original", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        reports = [json.loads(path.read_text("utf8")) for path in args.reports]
        original = json.loads(args.original.read_text("utf8")) if args.original else None
        if args.original and not isinstance(original, dict):
            raise ValueError("Expected a complete original report")
        write_report(args.output, compare(reports, original=original))
    except (ValueError, KeyError, TypeError, OSError, AttributeError, OverflowError, RecursionError) as exc:
        print(f"Invalid reference comparison: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
