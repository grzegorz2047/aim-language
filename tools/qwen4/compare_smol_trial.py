"""Screen one preplanned series of independent A, A2, C triplets.

The caller supplies a single fixed prompt, generation length, model, GPU and
startup policy. Do not mix strata or use token positions as independent runs.
A and A2 are independent original ONNX runs. C is the candidate. A pass at
the 1% margin is not a proof of equality or permission to enable a backend.
"""

import argparse
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report


MIN_BLOCKS = 30
RESAMPLES = 10_000
METRICS = ("ttft_ns", "elapsed_ns", "decode_tokens_s", "p50_step_ns", "p95_step_ns",
           "private_bytes", "peak_pagefile_bytes", "working_set_bytes", "peak_working_set_bytes",
           "gpu_shared_bytes", "peak_gpu_shared_bytes")
_ARMS = ("A", "A2", "C")
_PAIRS = (("A2", "A"), ("A", "A2"), ("C", "A"), ("C", "A2"))
_SPEED = np.array([k == "decode_tokens_s" for k in METRICS])
_HEX = re.compile("[0-9a-f]{64}")


def _outcomes(blocks):
    """Inspect all available evidence before checking sample size or noise."""
    reference = {}
    incomplete = False
    for i, block in enumerate(blocks):
        if not isinstance(block, dict):
            incomplete = True
            continue
        for arm in _ARMS:
            row = block.get(arm)
            if not isinstance(row, dict):
                incomplete = True
                continue
            tokens, hashes = row.get("tokens"), row.get("logits_sha256")
            for name, values in (("tokens", tokens), ("logits_sha256", hashes)):
                if not isinstance(values, list) or not values:
                    incomplete = True
                    continue
                if len(values) < 2:
                    incomplete = True
                for j, v in enumerate(values):
                    valid = (type(v) is int and 0 <= v < 49152 if name == "tokens"
                             else isinstance(v, str) and _HEX.fullmatch(v))
                    if not valid:
                        incomplete = True
                    elif reference.setdefault((name, j), v) != v:
                        return False, f"{name} mismatch at block {i}, arm {arm}, position {j}"
                if reference.setdefault("length", len(values)) != len(values):
                    incomplete = True
    if not reference or incomplete:
        return None, "Missing or malformed predictions, hashes or control"
    return True, None


def _check_times(times, steps, metrics):
    """Reconstruct the native probe's timings whenever a trace is provided."""
    if (not isinstance(times, list) or len(times) != steps
            or any(type(t) is not int or t <= 0 for t in times)):
        raise ValueError("Invalid step_ns trace")
    later = sorted(times[1:])
    if (metrics["ttft_ns"] != times[0] or metrics["elapsed_ns"] != sum(times)
            or metrics["p50_step_ns"] != median(later)
            or metrics["p95_step_ns"] != later[math.ceil(0.95 * len(later)) - 1]
            or metrics["decode_tokens_s"] != len(later)*1e9/sum(later)):
        raise ValueError("Metrics disagree with the step_ns trace")


def _measurements(blocks):
    seen = set()
    initial = blocks[0]["A"]
    optional = {"prompt_ids", "step_ns"}
    fields = optional.intersection(initial)
    if "prompt_ids" in fields:
        ids = initial["prompt_ids"]
        if (not isinstance(ids, list) or not ids or len(ids) + len(initial["tokens"]) - 1 > 256
                or any(type(i) is not int or not 0 <= i < 49152 for i in ids)):
            raise ValueError("Unexpected prompt or KV capacity")
    data = np.empty((len(blocks), len(_ARMS), len(METRICS)), dtype="f8")
    for i, block in enumerate(blocks):
        if set(block) != set(_ARMS):
            raise ValueError(f"Unexpected arms in block {i}")
        for j, arm in enumerate(_ARMS):
            row = block[arm]
            if row.get("complete", True) is not True or "error" in row:
                raise ValueError(f"Failed observation at block {i}, arm {arm}")
            if fields != optional.intersection(row):
                raise ValueError("Missing or inconsistent raw measurement fields")
            if "prompt_ids" in fields and (row["prompt_ids"] != ids
                                          or any(type(t) is not int for t in row["prompt_ids"])):
                raise ValueError("Prompt inputs changed within the series")
            run = row.get("run_id")
            if not isinstance(run, str) or not run.strip() or run in seen:
                raise ValueError(f"Missing or reused run ID at block {i}, arm {arm}")
            seen.add(run)
            m = row.get("metrics")
            if not isinstance(m, dict) or set(m) != set(METRICS):
                raise ValueError(f"Unexpected or missing metrics at block {i}, arm {arm}")
            for k, key in enumerate(METRICS):
                v = m[key]
                if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                    raise ValueError(f"Invalid {key} at block {i}, arm {arm}")
                data[i, j, k] = v
            for low, high in (("ttft_ns", "elapsed_ns"), ("p50_step_ns", "p95_step_ns"),
                              ("private_bytes", "peak_pagefile_bytes"),
                              ("working_set_bytes", "peak_working_set_bytes"),
                              ("gpu_shared_bytes", "peak_gpu_shared_bytes")):
                if m[low] > m[high]:
                    raise ValueError(f"{low} exceeds {high} at block {i}, arm {arm}")
            if "step_ns" in fields:
                _check_times(row["step_ns"], len(row["tokens"]), m)
    return data


def _bounds(data, seed):
    # Positive excess means worse than the permitted cost or throughput.
    # Center at the threshold before averaging to keep an exact 1% tie.
    ratios = np.stack([data[:, _ARMS.index(x)] / data[:, _ARMS.index(y)] for x, y in _PAIRS], axis=1)
    limit = np.log(np.where(_SPEED, 0.99, 1.01))
    sign = np.where(_SPEED, -1, 1)
    excess = (np.log(ratios) - limit) * sign
    rng = np.random.default_rng(seed)
    draws = np.empty((RESAMPLES, len(_PAIRS), len(METRICS)))
    # Resample the same whole triplets for every endpoint and both controls.
    batch = max(1, min(256, 16384 // len(data)))
    for start in range(0, RESAMPLES, batch):
        chunk = draws[start:start+batch]
        ix = rng.integers(len(data), size=(len(chunk), len(data)))
        chunk[:] = excess[ix].mean(axis=1)
    draws.sort(axis=0)
    # Outward rounding for two separate one-sided 95% percentile bounds.
    lower, upper = draws[int(0.05 * (RESAMPLES - 1))], draws[math.ceil(0.95 * (RESAMPLES - 1))]
    points = np.stack((lower, excess.mean(axis=0), upper))
    loss_pct = sign * 100 * np.expm1(limit + sign * points)
    summary = {}
    for j, (x, y) in enumerate(_PAIRS):
        metrics = summary[f"{x}_vs_{y}"] = {}
        for k, key in enumerate(METRICS):
            lo, estimate, hi = map(float, loss_pct[:, j, k])
            decision = "pass" if upper[j, k] <= 0 else "fail" if lower[j, k] > 0 else "inconclusive"
            metrics[key] = dict(loss_percent=estimate, lower95_percent=lo, upper95_percent=hi,
                                decision=decision)
    return summary


def _estimate(blocks, *, planned_blocks, seed):
    """Numerical test only. Assumes caller has checked provenance and independence."""
    report = dict(decision="inconclusive", optimization_accepted=False, same_bits=None,
                  blocks=len(blocks) if isinstance(blocks, list) else 0,
                  planned_blocks=planned_blocks if type(planned_blocks) is int else None,
                  seed=seed if type(seed) is int else None, margin_percent=1, resamples=RESAMPLES,
                  scope="One fixed workload. Positive loss means higher cost or lower decode speed. "
                        "Geometric mean ratios, one-sided 95% bootstrap bounds over complete blocks. "
                        "No automatic activation.")
    if not isinstance(blocks, list):
        return dict(report, reason="Expected a list of triplets")
    report["same_bits"], issue = _outcomes(blocks)
    if issue:
        return dict(report, decision="fail" if report["same_bits"] is False else "inconclusive", reason=issue)
    if type(planned_blocks) is not int or planned_blocks < MIN_BLOCKS or len(blocks) != planned_blocks:
        return dict(report, reason=f"Need all and only the planned triplets, at least {MIN_BLOCKS}")
    if type(seed) is not int or seed < 0:
        return dict(report, reason="Expected a preselected nonnegative integer seed")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            comparisons = report["comparisons"] = _bounds(_measurements(blocks), seed)
    except (ValueError, FloatingPointError, OverflowError) as exc:
        return dict(report, reason=str(exc))
    if any(v["decision"] != "pass" for name in ("A2_vs_A", "A_vs_A2") for v in comparisons[name].values()):
        return dict(report, reason="Original ONNX controls do not establish repeatability within the margin")
    verdicts = {v["decision"] for name in ("C_vs_A", "C_vs_A2") for v in comparisons[name].values()}
    if "fail" in verdicts:
        return dict(report, decision="fail", reason="A candidate endpoint exceeds the margin")
    if verdicts != {"pass"}:
        return dict(report, reason="At least one candidate bound crosses the margin")
    return dict(report, decision="pass", reason="Every endpoint passed for this workload only")


def evaluate(blocks, *, planned_blocks, seed):
    """Raw triples alone cannot establish source identity, order or independence."""
    result = _estimate(blocks, planned_blocks=planned_blocks, seed=seed)
    if result["decision"] == "pass":
        result.update(decision="inconclusive",
                      reason="Raw triplets lack a verified plan, process and GPU evidence")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path, help="JSON with blocks, planned_blocks and seed")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        data = json.loads(args.trial.read_text("utf8"))
        if not isinstance(data, dict):
            raise ValueError("Expected a trial object")
        result = evaluate(data.get("blocks"), planned_blocks=data.get("planned_blocks"), seed=data.get("seed"))
        write_report(args.output, result)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        print(f"Invalid trial or output: {exc}", file=sys.stderr)
        return 2
    return {"pass": 0, "fail": 1, "inconclusive": 2}[result["decision"]]


if __name__ == "__main__":
    sys.exit(main())
