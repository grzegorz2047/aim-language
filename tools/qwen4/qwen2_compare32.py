"""Compare independent CPU runners, using consecutive, alternating AB/BA pairs.

A = REF(GGUF), B = AIM(plan). Each process receives the same prompt, thread
count and number of decode steps. The first logit vector is from prefill.
The output directory must be new. It retains stdout, stderr and raw FP32
logits for every invocation, including warmups, plus report.json.
An interrupted run stops the series. A timeout or Ctrl+C produces an error
report. If report.json was taken, the error goes to measurement-error.json.

Exit 0 = identical results and both 95% lower speed bounds >= 0.99.
Exit 1 = disagreement, regression or inconclusive evidence. Exit 2 = error.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import geometric_mean, mean, median, stdev
import subprocess
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.qwen4.atomic import write_report


THRESHOLD = 0.99
ARMS = ("ref", "aim")
DEFAULT_TIMEOUT = 15 * 60


def _t975(df):
    """Two-sided 95% Student critical value for integer df, without SciPy.

    With t = sqrt(df) tan(x), the probability inside [-t,t] is the integral
    of cos(x) ** (df-1) from 0 to x divided by its integral up to pi/2.
    Integration by parts reduces either integral by two powers at a time.
    """
    lo, hi = 0., math.pi / 2
    for _ in range(55):
        x = (lo + hi) / 2
        s, c = math.sin(x), math.cos(x)
        power = (df - 1) % 2
        area, total = (s, 1.) if power else (x, math.pi / 2)
        term = s * c ** (power + 1)
        for n in range(power + 2, df, 2):
            area = ((n - 1) * area + term) / n
            total *= (n - 1) / n
            term *= c * c
        if area < .95 * total:
            lo = x
        else:
            hi = x
    return math.sqrt(df) * math.tan((lo + hi) / 2)


def speed(pairs, clock, count):
    """Log paired AIM/REF speed ratios. The token counts are matched."""
    ratios = [p["ref"][clock] / p["aim"][clock] for p in pairs]
    logs = [math.log(r) for r in ratios]
    center = mean(logs)
    rates = {arm: geometric_mean(p[arm][count] / p[arm][clock] for p in pairs)
             for arm in ARMS}
    ci, decision = None, "inconclusive"
    if len(logs) >= 2:
        margin = _t975(len(logs) - 1) * stdev(logs) / math.sqrt(len(logs))
        ci = [math.exp(center - margin), math.exp(center + margin)]
        if ci[0] >= THRESHOLD:
            decision = "pass"
        elif ci[1] < THRESHOLD:
            decision = "fail"
    return dict(tokens_s=rates, paired_ratios=ratios, ratio=math.exp(center),
                ci95=ci, decision=decision)


def _peak(pairs):
    peaks = {arm: [p[arm]["peak_kib"] for p in pairs] for arm in ARMS}
    highest = {arm: max(v) for arm, v in peaks.items()}
    return dict(max_kib=highest, median_kib={arm: median(v) for arm, v in peaks.items()},
                max_saved_kib=highest["ref"] - highest["aim"],
                max_saved_percent=100 * (1 - highest["aim"] / highest["ref"]))


def _unique(items):
    row = {}
    for k, v in items:
        if k in row:
            raise ValueError(f"Duplicate child field {k!r}")
        row[k] = v
    return row


def _metrics(stdout, steps):
    row = json.loads(stdout.read_text("utf-8"), object_pairs_hook=_unique)
    if not isinstance(row, dict):
        raise ValueError("Expected one JSON object on stdout")
    # Keep even optional fields serializable in a partial series report.
    json.dumps(row, allow_nan=False)
    for key in ("peak_kib", "vocab", "steps", "n_prompt"):
        if type(row.get(key)) is not int or row[key] <= 0:
            raise ValueError(f"Invalid {key} in {stdout.name}")
    for key in ("load_s", "prefill_s", "decode_s"):
        t = row.get(key)
        if (type(t) not in (int, float) or not math.isfinite(t)
                or t < 0 or (t == 0 and key != "load_s")):
            raise ValueError(f"Invalid {key} in {stdout.name}")
    ids = row.get("ids")
    if (row["steps"] != steps or not isinstance(ids, list)
            or len(ids) != steps + 1
            or any(type(i) is not int or not 0 <= i < row["vocab"] for i in ids)):
        raise ValueError(f"Invalid steps or IDs in {stdout.name}")
    return row


def _logits(path, row, reference):
    """Compare raw bytes directly, including floating-point signed zeros."""
    nbytes = 4 * (row["steps"] + 1) * row["vocab"]
    if not path.is_file() or path.stat().st_size != nbytes:
        raise ValueError(f"Expected {nbytes} bytes in {path.name}")
    digest, same, greedy = hashlib.sha256(), True, True
    with path.open("rb") as f, reference.open("rb") as baseline:
        for token in row["ids"]:
            chunk = f.read(4 * row["vocab"])
            if len(chunk) != 4 * row["vocab"]:
                raise ValueError(f"Short logit vector in {path.name}")
            values = memoryview(chunk).cast("f")
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Non-finite logit in {path.name}")
            if max(range(len(values)), key=values.__getitem__) != token:
                greedy = False
            if chunk != baseline.read(len(chunk)):
                same = False
            digest.update(chunk)
        if baseline.read(1):
            same = False
    return digest.hexdigest(), same, greedy


def _run(args, report, arm, pair, warmup):
    stem = f"{'warmup' if warmup else 'pair'}-{pair:03d}-{arm}"
    stdout, stderr, logits = (args.out / (stem + ext) for ext in (".json", ".log", ".f32"))
    binary, model = (args.ref, args.gguf) if arm == "ref" else (args.aim, args.plan)
    cmd = [str(x) for x in (binary, model, args.prompt, args.threads, args.steps, logits)]
    entry = dict(pair=pair, warmup=warmup, arm=arm, argv=cmd, stdout=stdout.name,
                 stderr=stderr.name, logits=logits.name, start_ns=time.time_ns())
    report["runs"].append(entry)
    if logits.exists() or logits.is_symlink():
        raise FileExistsError(f"Expected a new logits file: {logits.name}")
    with stdout.open("xb") as out, stderr.open("xb") as err:
        start = time.perf_counter()
        try:
            # run() kills and waits for the child on timeout or interruption.
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                  timeout=args.timeout)
            entry["returncode"] = proc.returncode
        finally:
            entry["elapsed_s"] = time.perf_counter() - start
    if proc.returncode:
        raise ValueError(f"{stem} exited with {proc.returncode}, see {stderr.name}")
    row = _metrics(stdout, args.steps)
    entry["metrics"] = row
    first = report["runs"][0]
    if any(row[k] != first["metrics"][k] for k in ("vocab", "n_prompt")):
        raise ValueError(f"Changed vocabulary or prompt length in {stem}")
    sha, same, greedy = _logits(logits, row, args.out / first["logits"])
    entry.update(logits_sha256=sha, same_logits=same, greedy_ids=greedy,
                 same_ids=row["ids"] == first["metrics"]["ids"])
    # Avoid accumulating hundreds of MiB of test output in the file cache.
    # This never touches model mappings. Keep the first vector set for cmp.
    if logits.name != first["logits"] and hasattr(os, "posix_fadvise"):
        try:
            with logits.open("rb") as artifact:
                os.fsync(artifact.fileno())
                os.posix_fadvise(artifact.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
    return row


def _benchmark(args, report):
    if args.ref.samefile(args.aim):
        raise ValueError("Expected two independent executables")
    measured = []
    for warmup, n in ((True, args.warmup), (False, args.pairs)):
        for i in range(n):
            order = ARMS if i % 2 == 0 else ARMS[::-1]
            pair = {arm: _run(args, report, arm, i + 1, warmup) for arm in order}
            if not warmup:
                measured.append(pair)
    prefill = speed(measured, "prefill_s", "n_prompt")
    decode = speed(measured, "decode_s", "steps")
    same_logits = all(r["same_logits"] for r in report["runs"])
    same_ids = all(r["same_ids"] for r in report["runs"])
    greedy_ids = all(r["greedy_ids"] for r in report["runs"])
    decisions = {prefill["decision"], decode["decision"]}
    if not (same_logits and same_ids and greedy_ids) or "fail" in decisions:
        decision = "fail"
    elif decisions == {"pass"}:
        decision = "pass"
    else:
        decision = "inconclusive"
    report.update(decision=decision, same_logits=same_logits, same_ids=same_ids, greedy_ids=greedy_ids,
                  prefill=prefill, decode=decode, peak_rss=_peak(measured))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ref", "aim", "gguf", "plan", "prompt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True,
                        help="decode calls after the prompt. The run predicts one more token than this")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1, help="Warmup pairs excluded from statistics")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, metavar="SECONDS",
                        help="Timeout per process, including warmups (default 900 seconds / 15 minutes)")
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("--timeout requires a finite positive number of seconds")
        if min(args.threads, args.steps, args.pairs) <= 0 or args.warmup < 0:
            raise ValueError("Positive threads, steps and pairs required, warmup must be >= 0")
        for name in ("ref", "aim", "gguf", "plan", "prompt"):
            setattr(args, name, getattr(args, name).resolve(strict=True))
        if args.out.is_symlink():
            raise ValueError("Expected a new output directory")
        args.out = args.out.resolve()
        settings = dict(threads=args.threads, steps=args.steps, pairs=args.pairs, warmup=args.warmup,
                        threshold=THRESHOLD, timeout_s=args.timeout,
                        method="Two-sided 95% Student t intervals for mean paired log speed "
                               "ratios (AIM/REF), exponentiated. Assumes independent pairs "
                               "and approximately normal log ratios. Peak RSS is child-reported.")
        report = dict(settings, decision="error", runs=[])
        path = args.out / "report.json"
        args.out.mkdir(parents=True)
        try:
            _benchmark(args, report)
            write_report(path, report)
        except (Exception, KeyboardInterrupt) as exc:
            if isinstance(exc, subprocess.TimeoutExpired):
                kind, error = "timeout", f"Process timed out after {args.timeout:g} seconds"
            elif isinstance(exc, KeyboardInterrupt):
                kind, error = "interrupted", "Measurement interrupted (Ctrl+C)"
            else:
                kind, error = "measurement", f"{type(exc).__name__}: {exc}"
            # Keep raw observations. Never publish partial statistics as a verdict.
            failed = dict(settings, runs=report["runs"], decision="error", accepted=False,
                          error_kind=kind, error=error)
            try:
                write_report(path, failed)
            except FileExistsError:
                path = args.out / "measurement-error.json"
                write_report(path, failed)
            print(f"Invalid comparison: {error}. See {path}", file=sys.stderr)
            return 2
        print(f"{report['decision']}: {path}")
        return 0 if report["decision"] == "pass" else 1
    except (OSError, ValueError, KeyboardInterrupt) as exc:
        print(f"Invalid comparison: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
