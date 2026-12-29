"""Describe the association between GPU session position and warm decode speed.

This is a post-hoc check, not a new experiment or a corrected acceptance rule.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import geometric_mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import bench_smol_quick as quick
from tools.qwen4.atomic import write_report


def _describe(rows):
    """Use only the 12 measured rounds after validating all 14 rounds."""
    if len(rows) != quick.stats.PROCESSES:
        raise ValueError("Six processes required")
    processes = []
    by_arm = {arm: [[], [], []] for arm in quick.stats.ARMS}
    for row in rows:
        creation = row["creation"]
        measured = row["runs"][6:]
        if sorted(creation) != sorted(by_arm) or len(measured) != 3*quick.stats.ROUNDS:
            raise ValueError("Incomplete process")
        slots, turns = [[], [], []], [[], [], []]
        for j, run in enumerate(measured):
            # Recompute from the 55 decode steps, excluding prefill.
            speed = 55e9/sum(run["step_ns"][1:])
            slot = creation.index(run["arm"])
            slots[slot].append(speed)
            turns[j % 3].append(speed)
        per_slot = list(map(geometric_mean, slots))
        for i, arm in enumerate(creation):
            by_arm[arm][i].append(per_slot[i])
        processes.append(dict(creation=creation, by_creation=per_slot,
                              by_execution=list(map(geometric_mean, turns))))
    if any(len(v) != 2 for groups in by_arm.values() for v in groups):
        raise ValueError("Unbalanced session creation")
    creation, execution = ([geometric_mean(p[k][i] for p in processes) for i in range(3)]
                           for k in ("by_creation", "by_execution"))
    return dict(processes=processes, by_creation=creation, by_execution=execution,
                by_arm_and_creation={a: list(map(geometric_mean, groups)) for a, groups in by_arm.items()},
                decreasing_by_creation=sum(a > b > c for a, b, c in (p["by_creation"] for p in processes)),
                third_vs_first_percent=100*(creation[2]/creation[0]-1))


def audit(directory, result_digest):
    raw = (directory/"result.json").read_bytes()
    if sha256(raw).hexdigest() != result_digest:
        raise ValueError("Unexpected result digest")
    result = json.loads(raw)
    digest = result["plan_sha256"]
    if not (result["complete"] and not result["smoke"] and result["same_bits"]
            and quick._same(result, quick.review(directory, digest))):
        raise ValueError("Need a replayed complete quick series")
    plan = quick._plan(directory, digest)
    reference = quick._baseline(directory, plan)
    rows = []
    for i, expected in enumerate(result["record_sha256"]):
        row, _, actual = quick._record(directory, i, digest, plan, reference)
        if expected != actual:
            raise ValueError("Changed receipt")
        rows.append(row)
    return dict(schema="smol-quick-position-1", diagnostic_only=True, optimization_accepted=False,
                source_result_sha256=result_digest, plan_sha256=digest, units="decode tokens/s",
                scope="Geometric means. Creation order equals first warmup order. This descriptive "
                      "association does not distinguish allocation, warmup or any other mechanism.",
                **_describe(rows))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--result-sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        if args.output.parent.resolve() == args.directory.resolve():
            raise ValueError("Save the audit outside the input directory")
        result = audit(args.directory, args.result_sha256)
        write_report(args.output, result)
        print(json.dumps({k: result[k] for k in ("by_creation", "by_execution", "decreasing_by_creation",
                                                 "third_vs_first_percent", "by_arm_and_creation")}))
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError, IndexError) as exc:
        print(f"Cannot audit quick series: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
