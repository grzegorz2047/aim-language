"""Compare separate and combined SmolLM2 head calls on one D3D11 device."""

import argparse
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4.smol_d3d11 import Head, PrefetchHead
from tools.qwen4.smol_mapped import load


_STAGES = ("project", "host_argmax_and_id", "lookup", "total")
_CYCLES = 4


def _step(head, arm, x):
    a = perf_counter_ns()
    scores = Head.project(head, x) if arm == "A" else head.project(x)
    b = perf_counter_ns()
    token = int(scores.argmax())
    ids = np.array([[token]], dtype=np.int64)
    c = perf_counter_ns()
    vector = Head.lookup(head, ids) if arm == "A" else head.lookup(ids)
    d = perf_counter_ns()
    return (b-a, c-b, d-c, d-a), scores, token, vector


def _column(table, token):
    return (table[:, token].astype("u4") << 16).view("f4").reshape(1, 1, -1)


def measure(head, table):
    # Each pass sees the same sequence, independent of previous predictions.
    ids = np.linspace(0, table.shape[1]-1, 16, dtype=np.int64).tolist()
    inputs = [_column(table, i) for i in ids]
    reference = []
    samples = {"A": [], "B": []}
    checks = dict(same_logits=True, same_tokens=True, same_embeddings=True)
    for k, arm in enumerate("AB" + "ABBA" * _CYCLES):
        head.reset_sequence()
        batch = [_step(head, arm, x) for x in inputs]
        # Check every result outside all four timed intervals.
        for i, (times, scores, token, vector) in enumerate(batch):
            if (scores.shape != (1, 1, table.shape[1]) or scores.dtype != np.float32
                    or not np.isfinite(scores).all() or scores.min() == scores.max()
                    or vector.shape != inputs[i].shape or vector.dtype != np.float32
                    or not np.isfinite(vector).all() or times[-1] <= 0):
                raise ValueError(f"Invalid {arm} head result at input {i}")
            if k == 0:
                reference.append((scores.copy(), token, _column(table, token)))
            logits, winner, embedding = reference[i]
            checks["same_logits"] &= np.array_equal(scores.view("u4"), logits.view("u4"))
            checks["same_tokens"] &= token == winner
            checks["same_embeddings"] &= np.array_equal(vector.view("u4"), embedding.view("u4"))
            if k >= 2:
                samples[arm].append(times)
        if k == 1:
            warmup = head.stats.copy()

    n = len(samples["A"])
    calls = 2 * (n + len(inputs))
    if head.calls != dict(project=calls, lookup=calls):
        raise ValueError("Incomplete head call counts")
    stats = {key: value - warmup[key] for key, value in head.stats.items()}
    checks["all_hits"] = all(s == dict(combined=count, hits=count, misses=0, mismatches=0)
                             for s, count in ((warmup, len(ids)), (stats, n)))
    timings = {}
    for j, stage in enumerate(_STAGES):
        a, b = (median(row[j] for row in samples[arm]) for arm in "AB")
        timings[stage] = dict(A_ns=a, B_ns=b, B_minus_A_ns=b-a, change_pct=100*(b-a)/a if a else None)
    return dict(order="ABBA", cycles=_CYCLES, input_ids=ids, warmup_per_arm=len(ids),
                samples_per_arm=n, warmup_prefetch=warmup, prefetch=stats, checks=checks,
                medians=timings, sample_columns=_STAGES, samples_ns=samples)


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
    report = dict(complete=False, optimization_accepted=False, mapped_sha256=args.mapped_sha256,
                  scope="Head only, warm synchronous calls on fixed table columns. A separate, "
                        "B prefetched. Both include host selection. No ORT body or model speed claim.")
    try:
        _, _, table, layout = load(args.mapped, args.mapped_sha256)
        head = PrefetchHead(table, 0, args.dll, args.sha256)
        report.update(head=head.info, table_sha256=layout["table_sha256"])
        report.update(measure(head, table), complete=True)
        code = int(not all(report["checks"].values()))
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"Head probe failed: {exc}", file=sys.stderr)
        code = 2
    try:
        write_report(args.output, report)
    except (OSError, ValueError) as exc:
        print(f"Cannot save head report: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
