"""Descriptive timing from a completed, sampled memory series. No new GPU runs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import geometric_mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import bench_smol_series as series
from tools.qwen4.atomic import write_report


def _clocks(runs):
    first = runs[0]["metrics"]
    values = {k: median(r["metrics"][k] for r in runs[2:]) for k in ("p50_step_ns", "p95_step_ns")}
    values.update(startup_ns=first["ttft_ns"], startup_elapsed_ns=first["elapsed_ns"])
    return series.stats.warm_metrics(values, runs)


def _describe(blocks):
    keys = tuple(k for k in series.inference.TIMING_ENDPOINTS if not k.endswith("_bytes"))
    series.stats._check_data(blocks, keys, series.inference.PEAK_TOTAL)
    out = {}
    for key in keys:
        averages = {a: geometric_mean(b[a][key] for b in blocks) for a in series.pilot.ARMS}
        pairs = {}
        for x, y in series.stats.PAIRS:
            ratios = [b[x][key]/b[y][key] for b in blocks]
            size = series.stats.SIZE
            pairs[f"{x}_vs_{y}"] = dict(
                change_percent=100*(geometric_mean(ratios)-1),
                triplets_worse_by_over_one_percent=sum(
                    r < 0.99 if key == series.stats.SPEED else r > 1.01 for r in ratios),
                pack_changes_percent=[100*(geometric_mean(ratios[j:j+size])-1)
                                      for j in range(0, len(ratios), size)])
        out[key] = dict(geometric_means=averages, comparisons=pairs)
    return out


def summarize(directory, result_digest):
    raw = (directory/"result.json").read_bytes()
    if sha256(raw).hexdigest() != result_digest:
        raise ValueError("Unexpected result digest")
    saved = json.loads(raw)
    digest = saved["plan_sha256"]
    result = series.review(directory, digest)
    if not (series._same(saved, result) and result["complete"] and result["same_bits"]
            and not result["smoke"] and result["phase"] == "memory"):
        raise ValueError("Need a reproduced, complete memory measurement")
    plan = series._read_plan(directory, digest)
    records = series.pilot._records(directory, plan, digest, {})
    if [v[2] for v in records] != result["record_sha256"]:
        raise ValueError("Changed receipts")
    blocks = []
    for i, (row, receipt, _) in enumerate(records):
        if i % 3 == 0:
            blocks.append({})
        blocks[-1][receipt["arm"]] = _clocks(row["runs"])
    return dict(schema="smol-sampled-times-1", diagnostic_only=True, optimization_accepted=False,
                decision="inconclusive", sampled_during_inference=True, length=result["length"],
                source_result_sha256=result_digest, plan_sha256=digest, triplets=len(blocks),
                scope="Secondary timing with PDH active. Positive changes mean higher values, "
                      "including faster decoding for tokens/s. No confidence limits or release decision.",
                metrics=_describe(blocks))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--result-sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        if args.output.parent.resolve() == args.directory.resolve():
            raise ValueError("Store the summary outside the source directory")
        result = summarize(args.directory, args.result_sha256)
        write_report(args.output, result)
        print(json.dumps(result["metrics"]["decode_tokens_s"]["geometric_means"]))
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError, IndexError) as exc:
        print(f"Cannot summarize series: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
