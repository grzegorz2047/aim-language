"""Describe paired changes over successive independent SmolLM2 ABBA blocks."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4 import compare_smol_ram as single


_SPEED = ("tokens_s", "decode_tokens_s")
_MEMORY = ("gpu_shared_bytes", "gpu_local_bytes", "gpu_nonlocal_bytes", "private_bytes",
           "peak_pagefile_bytes", "peak_working_set_bytes", "working_set_bytes")


def _range(values):
    observed = [v for v in values if v is not None]
    return dict(n=len(observed), median=median(observed) if observed else None,
                min=min(observed, default=None), max=max(observed, default=None))


def _process_medians(processes):
    prepare = [q["prepare_ns"] for q in processes]
    session = [q["session_ns"] for q in processes]
    first = [q["profiled"]["step_ns"][0] for q in processes]
    result = dict(prepare_ns=median(prepare), session_ns=median(session), first_step_ns=median(first),
                  measured_start_ns=median(a + b + c for a, b, c in zip(prepare, session, first)))
    for key in _MEMORY:
        values = [q["memory"]["final"].get(key) for q in processes]
        if any(v is not None and (type(v) is not int or v < 0) for v in values):
            raise ValueError(f"Invalid memory gauge {key}")
        result[key] = None if None in values else median(values)
    return result


def compare(reports):
    if len(reports) < 8 or len(reports) % 4:
        raise ValueError("Expected at least two complete ABBA blocks")
    seen, rows, reference = set(), [], None
    checked = 0
    for i in range(0, len(reports), 4):
        block = single.compare(reports[i:i+4])
        if seen.intersection(block["run_ids"]) or (rows and block["started_ns"][0] <= rows[-1]["finished_ns"][-1]):
            raise ValueError("Reused run ID, overlapping blocks or blocks out of chronological order")
        seen.update(block["run_ids"])
        checked += block["checked_runs"]
        keys = block["change_percent"].keys()
        identity = {k: block[k] for k in (*single._COMMON, "tokens", "logits_sha256")}
        row = {k: block[k] for k in ("run_ids", "started_ns", "finished_ns", "delta_b_minus_a", "change_percent")}
        for arm in ("A", "B"):
            identity[arm] = {k: v for k, v in block[arm].items() if k not in keys}
            row[arm] = {k: block[arm][k] for k in keys}
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError("Settings, variants, hardware, placement, tokens or logits changed across blocks")
        rows.append(row)

    summary = {}
    for key in keys:
        stats = {group: _range(r[group][key] for r in rows)
                 for group in ("A", "B", "delta_b_minus_a", "change_percent")}
        deltas = (r["delta_b_minus_a"][key] for r in rows)
        stats["non_regressing_blocks"] = sum(d >= 0 if key in _SPEED else d <= 0
                                              for d in deltas if d is not None)
        summary[key] = stats
    per_process = {arm: _process_medians([q for i, q in enumerate(reports) if "ABBA"[i % 4] == arm])
                   for arm in "AB"}
    return dict(**reference, blocks=len(rows), checked_runs=checked, same_tokens=True, same_logits=True,
                blocks_without_slowdown=sum(all(r["delta_b_minus_a"][k] >= 0 for k in _SPEED) for r in rows),
                summary=summary, per_block=rows, per_process_medians=per_process, optimization_accepted=False,
                scope="Descriptive ABBA results. Each block has equal weight. Percent changes use "
                      "that block's native baseline. Block summaries count available samples. "
                      "Process medians require every sample. Measured start sums preparation, "
                      "session creation and the first profiled step within each process. "
                      "Higher speed and lower time or memory count as improvements. Both speeds must "
                      "match or improve to count a block without slowdown. No performance guarantee.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = compare([json.loads(p.read_text("utf8")) for p in args.reports])
        write_report(args.output, result)
    except (ValueError, KeyError, TypeError, OSError, AttributeError, OverflowError, RecursionError) as exc:
        print(f"Invalid comparison: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
