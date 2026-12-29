"""Audit Dev6.6 aggregation on a completed pilot and stress the new rules off-line.

A pilot is not a decision series. Synthetic data only exercise the estimator.
No pilot observation is repeated or promoted to meet the 330-triplet design.
"""

import argparse
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import random
from statistics import geometric_mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import bench_smol_pilot as pilot, smol_statistics as stats
from tools.qwen4.atomic import write_report
from tools.qwen4.smol_tail import audit


def schedule(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("A nonnegative order seed is required")
    rng = random.Random(seed)
    packs = []
    for _ in range(stats.PACKS):
        pack = [list(order) for order in permutations(stats.ARMS)]
        rng.shuffle(pack)
        packs.append(pack)
    return packs


def _receipt(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Receipt changed since verification")
    return json.loads(raw)


def regroup(directory, digest, archived_result=None):
    """Reuse the original pilot validator before inspecting the five warm runs."""
    checked = (pilot.review(directory, digest) if archived_result is None else
               pilot.review(directory, digest, archived_result=archived_result))
    if not checked["complete"] or not checked["same_bits"] or checked["process_count"] != 36:
        raise ValueError(checked.get("reason", "Need the full 12-triplet pilot"))
    plan = _receipt(directory / "plan.json", digest)
    if plan["protocol"]["purpose"] != "pilot":
        raise ValueError("Not a pilot")
    original, changed = checked["metrics"], []
    for index, expected in enumerate(checked["record_sha256"]):
        entry = _receipt(directory / f"{index:03d}.record.json", expected)
        worker = _receipt(directory / f"{index:03d}.json", entry["report_sha256"])
        block, pos = divmod(index, 3)
        arm = plan["protocol"]["order"][block][pos]
        if not pos:
            changed.append({})
        changed[block][arm] = stats.warm_metrics(original[block][arm], worker["runs"])
    return original, changed


def _describe(blocks):
    out = {}
    for a, b in (("A2", "A"), ("C", "A"), ("C", "A2")):
        row = out[f"{a}_vs_{b}"] = {}
        for key in stats.ENDPOINTS:
            ratios = [r[a][key]/r[b][key] for r in blocks]
            log_ratios = list(map(math.log, ratios))
            cost = [1/r for r in ratios] if key == stats.SPEED else ratios
            row[key] = dict(change_percent=100*(geometric_mean(ratios)-1),
                            log_ratio_sd_percent=100*stdev(log_ratios),
                            worst_cost_ratio=max(cost), over_115_percent=sum(r > stats.CAP for r in cost))
    return out


def _example(ratios):
    d = stats.endpoint(ratios, "elapsed_ns")
    return {k: d[k] for k in ("mean_loss_percent", "state", "events", "independent_processes",
                              "independent_packs", "conditional_iid", "conditional_packs")}


def stress():
    rows = {}
    for name, ordinary, event, indices in (
            ("steady_faster", .98, 1, ()), ("steady_equal", 1, 1, ()),
            ("steady_slower", 1.02, 1, ()), ("unseen_rare_stall", 1.009, 2.1, ()),
            ("two_sub_double", 1, 1.9, (5, 12)), ("cluster_inside", .95, 1.2, (0, 5)),
            ("cluster_across", .95, 1.2, (5, 7)), ("isolated", .95, 1.2, (0, 15)),
            ("one_double", .95, 2, (18,)), ("above_bound", .95, 3.1, (18,)),
            ("many_stalls", .98, 1.2, range(41))):
        values = [ordinary]*stats.TOTAL
        for i in indices:
            values[i] = event
        rows[name] = _example(values)
    return rows


def exercise(packs):
    """Run all comparisons on artificial, normalized values in acquisition order."""
    series = []
    for pack in packs:
        for order in pack:
            row = {}
            for arm in order:
                # C has 5% lower time costs except at two nearby cold starts.
                cost = .95 if arm == "C" else 1.
                row[arm] = {k: (1/cost if k == stats.SPEED else cost) for k in stats.ENDPOINTS}
            if len(series) in (5, 7):
                row["C"]["startup_ns"] = 1.2
            series.append(row)
    result = stats.analyse(series)
    cells = result.pop("comparisons")
    return dict(**result, triplets=len(series), comparison_count=sum(map(len, cells.values())),
                example=cells["C_vs_A"]["startup_ns"])


def build(directory, digest, seed, archived_result=None):
    packs = schedule(seed)
    original, changed = regroup(directory, digest, archived_result)
    return dict(schema="smol-method-audit-1", plan_sha256=digest, optimization_accepted=False,
                decision="inconclusive", observed_triplets=len(original),
                observed=dict(pilot=_describe(original), revised=_describe(changed)),
                proposed_order=dict(seed=seed, packs=packs), archived_result_sha256=archived_result,
                synthetic=stress(), synthetic_series=exercise(packs), counterexamples=audit(),
                scope="Only the observed section uses pilot measurements. Other sections are "
                      "a candidate schedule, synthetic stress tests and analytic examples. "
                      "No 330-triplet series or deployment decision.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--archived-result-sha256", help="Require exact reproduction of an archived v2 result")
    cli.add_argument("--seed", type=int, default=250608)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        if args.output.name.lower().endswith(".record.json"):
            raise ValueError("Output must be outside the pilot record namespace")
        write_report(args.output, build(args.directory, args.plan_sha256, args.seed, args.archived_result_sha256))
    except (OSError, ValueError, TypeError, ArithmeticError, KeyError, ImportError) as exc:
        print(f"Method audit failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
