"""Offline sensitivity of a verified pilot's observed PDH peaks to sample selection.

Run with the same Python environment and sources as bench_smol_pilot --review.
Offsets count from the first recorded observation, including missing readings
and both boundary reads. Thinning by index does not simulate a new PDH clock.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import bench_smol_pilot as pilot
from tools.qwen4.atomic import write_report


_PHASES = tuple((stride, offset) for stride in (2, 3) for offset in range(stride))


def _checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Digest changed after pilot review: {path.name}")
    return json.loads(raw)


def _peaks(samples):
    values = [sample["bytes"] for sample in samples]
    measured = [v for v in values if v is not None]
    peak = max(measured, default=None)
    if not peak:
        raise ValueError("Missing positive shared GPU peak")
    subsamples = []
    for stride, offset in _PHASES:
        # Slice before filtering. A missing leading PID must not shift the phases.
        part = [v for v in values[offset::stride] if v is not None]
        high = max(part, default=None)
        drop = None if high is None else peak - high
        subsamples.append(dict(stride=stride, offset=offset, valid_samples=len(part),
                               peak_bytes=high, drop_bytes=drop,
                               drop_percent=None if drop is None else 100 * drop / peak))
    first = values.index(peak)
    previous = values[first-1] if first else None
    following = values[first+1] if first+1 < len(values) else None
    return dict(sample_count=len(values), valid_samples=len(measured), peak_gpu_shared_bytes=peak,
                first_peak_index=first,
                rise_to_first_peak_bytes=None if previous is None else peak-previous,
                drop_after_first_peak_bytes=None if following is None else peak-following,
                peak_samples=measured.count(peak),
                near_peak_samples=sum(100 * v >= 99 * peak for v in measured),
                subsamples=subsamples)


def _arm(rows):
    phases = []
    for j, (stride, offset) in enumerate(_PHASES):
        readings = [r["subsamples"][j] for r in rows]
        observed = [s for s in readings if s["peak_bytes"] is not None]
        complete = len(observed) == len(rows)
        phases.append(dict(
            stride=stride, offset=offset, missing_processes=len(rows)-len(observed),
            lower_peaks=sum(s["drop_bytes"] > 0 for s in observed),
            below_99_percent=sum(100*s["drop_bytes"] > s["drop_bytes"] + s["peak_bytes"]
                                 for s in observed),
            median_peak_bytes=median(s["peak_bytes"] for s in readings) if complete else None,
            median_drop_percent=median(s["drop_percent"] for s in readings) if complete else None,
            max_observed_drop_bytes=max((s["drop_bytes"] for s in observed), default=None),
            max_observed_drop_percent=max((s["drop_percent"] for s in observed), default=None)))
    return dict(process_count=len(rows), single_sample_peaks=sum(r["peak_samples"] == 1 for r in rows),
                single_sample_near_peaks=sum(r["near_peak_samples"] == 1 for r in rows),
                median_peak_bytes=median(r["peak_gpu_shared_bytes"] for r in rows),
                peak_samples=sum(r["peak_samples"] for r in rows),
                near_peak_samples=sum(r["near_peak_samples"] for r in rows),
                median_near_peak_samples=median(r["near_peak_samples"] for r in rows),
                subsamples=phases)


def audit(directory, plan_sha256, archived_result=None):
    """Rebuild the pilot and verify its raw records again before slicing samples."""
    directory = Path(directory)
    review = (pilot.review(directory, plan_sha256) if archived_result is None else
              pilot.review(directory, plan_sha256, archived_result=archived_result))
    if review.get("complete") is not True or review.get("same_bits") is not True:
        raise ValueError(f"Pilot review failed: {review.get('reason')}")
    plan = _checked(directory / "plan.json", plan_sha256)
    protocol = plan["protocol"]
    order = [arm for block in protocol["order"] for arm in block]
    hashes = review["record_sha256"]
    if (review["plan_sha256"] != plan_sha256 or len(hashes) != len(order)
            or review["process_count"] != len(order) or not order):
        raise ValueError("Pilot record count or plan mismatch")
    rows, used = [], set()
    for i, (arm, digest) in enumerate(zip(order, hashes, strict=True)):
        entry = _checked(directory / f"{i:03d}.record.json", digest)
        if entry["index"] != i or entry["arm"] != arm:
            raise ValueError(f"Wrong pilot arm or index at slot {i}")
        worker = _checked(directory / f"{i:03d}.json", entry["report_sha256"])
        metrics, _, _ = pilot._metrics(worker, entry, plan, plan_sha256, used)
        if not pilot._same(metrics, review["metrics"][i // len(pilot.ARMS)][arm]):
            raise ValueError(f"Pilot metrics changed at slot {i}")
        peaks = _peaks(entry["gpu"]["samples"])
        rows.append(dict(index=i, arm=arm, pid=entry["pid"], record_sha256=digest, **peaks))
    return dict(schema="smol-pdh-audit-v1", complete=True, optimization_accepted=False,
                plan_sha256=plan_sha256, archived_result_sha256=archived_result,
                purpose=protocol["purpose"], interval_ms=protocol["interval_ms"],
                scope="Offline sensitivity only. Original sampled peaks remain the pilot metrics. "
                      "Offsets count all raw observations from zero, including boundary reads. "
                      "Near peak means at least 99% of that process's original observed maximum. "
                      "Missing observations retain their positions. No continuous peak is inferred.",
                process_count=len(rows), single_sample_peaks=sum(r["peak_samples"] == 1 for r in rows),
                arms={a: _arm([r for r in rows if r["arm"] == a]) for a in pilot.ARMS},
                processes=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--archived-result-sha256", help="Require exact reproduction of an archived v2 result")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        if (args.output.exists() or args.output.is_symlink()
                or args.output.name.lower().endswith(".record.json")):
            raise ValueError("Expected a new output file outside the pilot record namespace")
        write_report(args.output, audit(args.directory, args.plan_sha256, args.archived_result_sha256))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            ArithmeticError, ImportError, RecursionError) as exc:
        print(f"Sampling audit failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
