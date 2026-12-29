"""Separate diagnostic for SmolLM2 cold starts, outside the qualification data.

Default: each of the six possible orders occurs once. The optional control
experiment uses 36 new balanced ONNX pairs. The clock marks host boundaries.
GPU work can finish during readback. No attempt is made to time GPU kernels.
"""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import permutations
import json
import math
import os
from pathlib import Path
import random
from statistics import mean, median, stdev
import sys
from time import perf_counter_ns as clock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import bench_smol_pilot as pilot, probe_smol_reference as ref
from tools.qwen4 import smol_external_dml as external, smol_worker as workers
from tools.qwen4.atomic import publish, write_report
from tools.qwen4.compare_smol_reference import _run


SEED = 250607
PAIR_SEED = 250609
T35 = 2.0301079282503425
FIELDS = ("verify", "tokenizer", "session", "encode", "reset_kv", "prepare", "bind",
          "submit", "readback", "select_text")
DECODE = ("prepare", "bind", "submit", "readback", "select_text")


class _Session:
    """Track only CPU timestamps. No extra reads, barriers or memory counters."""

    def __init__(self, session):
        self._session = session
        self.edges = []

    def io_binding(self):
        return self._session.io_binding()

    def run_with_iobinding(self, binding, options):
        self.edges.append(clock())
        self._session.run_with_iobinding(binding, options)
        self.edges.append(clock())


class _IO(ref.StableIO):
    def reset(self):
        self.session.edges.append(clock())
        super().reset()
        self.session.edges.append(clock())

    def step(self, feed):
        self.session.edges.append(clock())
        result = super().step(feed)
        self.session.edges.append(clock())
        return result


def _split(times, fields):
    if (len(times) != len(fields)+1 or any(type(t) is not int for t in times)
            or any(t > u for t, u in zip(times, times[1:]))):
        raise ValueError("Invalid host clock boundaries")
    return {k: b-a for k, a, b in zip(fields, times[:-1], times[1:], strict=True)}


def _phases(row):
    t = row["edges_ns"]
    first, second = row["run"]["step_ns"]
    boundary = row["start_ns"] + first
    return dict(first=_split([row["start_ns"], *t[:9], boundary], FIELDS),
                second=_split([boundary, *t[9:], boundary+second], DECODE))


def _worker(args):
    from tokenizers import Tokenizer
    length = args.length
    data, prompt, _ = pilot._prompt(args.tokenizer, length)
    print(json.dumps(dict(pid=os.getpid(), ppid=os.getppid(), created=workers.process_created(os.getpid()))),
          flush=True)
    pilot._require(input() == "start", "Parent unavailable")
    with ExitStack() as stack:
        start = clock()
        if args.model:
            ref.pin(args.model)
            path, checked = str(args.model), pilot.NATIVE
        else:
            path, layout = stack.enter_context(external.verified(args.external, pilot.CANDIDATE))
            checked = layout["sha256"]
        verified = clock()
        tokenizer = Tokenizer.from_str(data.decode("utf8"))
        parsed = clock()
        session = _Session(ref.smol._session(path, 0, capture=True))
        session.edges.extend((verified, parsed, clock()))
        io = _IO(session, ref.CAPACITY)
        run = ref.generate(session, tokenizer, prompt, length, 2, start=start, io=io)
        end = clock()
        print(json.dumps(dict(pid=os.getpid(), source_sha256=checked, start_ns=start, end_ns=end,
                              edges_ns=session.edges, run=run)), flush=True)


def _cpu_percent(before, after):
    pilot._require(all(isinstance(x, list) and len(x) == 3
                       and all(type(t) is int and t >= 0 for t in x)
                       for x in (before, after)), "Invalid CPU counters")
    try:
        return pilot._load(before, after)
    except ValueError:
        # A discontinuity is neither evidence of an idle host nor zero load.
        return None


def _ready(counts):
    pilot._require(2 <= len(counts) <= pilot.WAIT_LIMIT+1, "Invalid preflight sample count")
    loads = [_cpu_percent(a, b) for a, b in zip(counts, counts[1:])]
    quiet = [x is not None and x < pilot.QUIET_BELOW for x in loads]
    pilot._require(not any(quiet[:-1]), "Skipped a quiet interval")
    return quiet[-1]


def _observe(args, slot, arm):
    location = ["--external", args.external] if arm == "C" else ["--model", args.model]
    cmd = [sys.executable, "-B", __file__, "--worker", "--length", str(args.length),
           "--tokenizer", args.tokenizer, *location]
    counts = [pilot._cpu()]
    for _ in range(pilot.WAIT_LIMIT):
        pilot.sleep(1)
        counts.append(pilot._cpu())
        if _ready(counts):
            break
    else:
        write_report(args.directory / "cpu-stop.json", dict(slot=slot, arm=arm, preflight_cpu=counts))
        raise ValueError("No quiet interval before this process")
    boundary = clock()
    power = pilot._power()
    begin = clock()
    with (args.directory / f"{slot:02d}.stderr").open("xb") as err, workers.supervised(cmd, err) as proc:
        ready = json.loads(proc.stdout.readline())
        created = workers.verify_worker(proc, ready["pid"], ready["ppid"], ready["created"])
        proc.stdin.write("start\n")
        proc.stdin.flush()
        row = json.loads(proc.stdout.readline())
        pilot._require(proc.wait(timeout=30) == 0 and ready["pid"] == row["pid"], "Failed worker")
    elapsed = clock()
    row.update(slot=slot, arm=arm, launched_ns=begin, exited_ns=elapsed, created=created,
               cpu_before=counts[-1], cpu_after=pilot._cpu(), preflight_end_ns=boundary,
               power_before=power, power_after=pilot._power(),
               preflight_cpu=counts)
    return row


def _order(controls=False):
    if controls:
        orders = [("A", "A2"), ("A2", "A")]*18
        random.Random(PAIR_SEED).shuffle(orders)
        return [arm for order in orders for arm in order]
    orders = list(permutations(pilot.ARMS))
    random.Random(SEED).shuffle(orders)
    return [arm for order in orders for arm in order]


def _paired(results):
    # Each arm occurs exactly once in every successive pair.
    logs = [math.log(b["ttft_ns"]/a["ttft_ns"])
            for a, b in zip(results["A"], results["A2"], strict=True)]
    pilot._require(len(logs) == 36, "Expected 36 separate ONNX pairs")
    delta, sd = mean(logs), stdev(logs)
    lo, hi = delta - T35*sd/6, delta + T35*sd/6
    return dict(pairs=len(logs), change_percent=100*math.expm1(delta), log_sd_percent=100*sd,
                lower_percent=100*math.expm1(lo), upper_percent=100*math.expm1(hi),
                difference_detected=not lo <= 0 <= hi,
                within_one_percent_both_directions=max(-lo, hi) <= math.log(1.01))


def _check(rows, expected, length, power, controls=False):
    prior, runs, workers_seen = 0, set(), set()
    order = _order(controls)
    pilot._require(len(rows) == len(order), "Incomplete order")
    results = {arm: [] for arm in dict.fromkeys(order)}
    for i, (row, arm) in enumerate(zip(rows, order, strict=True)):
        stamp = row["pid"], row["created"]
        pilot._require(row["arm"] == arm and type(row["slot"]) is int and row["slot"] == i
                       and row["source_sha256"] == pilot.ARMS[arm] and stamp not in workers_seen
                       and all(type(n) is int and 0 < n < 1 << bits for n, bits in zip(stamp, (32, 64)))
                       and all(type(row[k]) is int for k in ("launched_ns", "start_ns", "end_ns", "exited_ns"))
                       and prior < row["launched_ns"] <= row["start_ns"] < row["end_ns"] <= row["exited_ns"]
                       and row["power_before"] == power == row["power_after"] and _ready(row["preflight_cpu"])
                       and type(row["preflight_end_ns"]) is int
                       and prior < row["preflight_end_ns"] <= row["launched_ns"]
                       and pilot._same(row["preflight_cpu"][-1], row["cpu_before"]),
                       f"Invalid worker or state at slot {i}")
        workers_seen.add(stamp)
        prior = row["exited_ns"]
        m = _run(row["run"], length, 2, runs)
        if ref.identity(row["run"]) != expected:
            raise ValueError(f"Different prompt, predictions or output bits at slot {i}")
        pilot._require(m["elapsed_ns"] <= row["end_ns"]-row["start_ns"], "Impossible duration")
        phases = _phases(row)
        results[arm].append(dict(**phases, ttft_ns=m["ttft_ns"],
                                 cpu_percent=_cpu_percent(row["cpu_before"], row["cpu_after"])))
    medians = {}
    for arm, values in results.items():
        medians[arm] = {stage: {f: median(v[stage][f] for v in values) for f in values[0][stage]}
                        for stage in ("first", "second")}
        medians[arm]["ttft_ns"] = median(v["ttft_ns"] for v in values)
    result = dict(medians=medians, processes=results, same_bits=True)
    if controls:
        result["paired"] = _paired(results)
    return result


def run(args):
    power, controller = pilot._power(), pilot._controller()
    pilot._require(power["ac"] == 1, "Connect AC before the diagnostic")
    ref.pin(args.model)
    if not args.controls:
        with external.verified(args.external, pilot.CANDIDATE):
            pass
    _, _, prompt = pilot._prompt(args.tokenizer, args.length)
    plan = dict(runtime=pilot._runtime(), controller=controller, power=power, order=_order(args.controls),
                seed=PAIR_SEED if args.controls else SEED,
                prompt_ids=prompt, arm_sha256=pilot.ARMS, token_sha256=ref.smol.TOKENIZER,
                diagnostic_sha256=pilot._hash(Path(__file__)), worker_sha256=pilot._hash(Path(workers.__file__)),
                protocol=dict(mode="capture", steps=56, length=args.length, purpose="startup_diagnostic"),
                observed_steps=2, profiles={})
    plan["protocol"].update(cpu_before_percent_below=pilot.QUIET_BELOW, cpu_checks_max=pilot.WAIT_LIMIT,
                            cpu_check_seconds=1, invalid_interval="counts as a failed check")
    if args.controls:
        plan["protocol"].update(purpose="native_startup_pairs", pairs=36, per_order=18,
            statistic="mean log(A2/A) of first token time including verification",
            interval="two-sided Student 95%, df=35, independent pair differences", t=T35,
            interpretation="Zero in the interval means no difference detected. It does not imply equality.",
            margin="Entire log interval inside +/-log(1.01) for both directions",
            restart="New directory and all 36 pairs after any interruption. Never pool attempts.")
    for arm, path in (("A", args.native_profile), ("C", args.external_profile)):
        raw = path.read_bytes()
        publish(args.directory / f"profile-{arm}.json", raw)
        plan["profiles"][arm] = sha256(raw).hexdigest()
    ids, tokens, hashes = pilot._profiles(args.directory, plan)
    pilot._require(ids == prompt, "Different profile prompt")
    write_report(args.directory / "plan.json", plan)
    digest = pilot._hash(args.directory / "plan.json")
    print(f"plan {digest}", flush=True)
    rows, receipts = [], []
    for i, arm in enumerate(plan["order"]):
        row = _observe(args, i, arm)
        path = args.directory / f"{i:02d}.json"
        write_report(path, row)
        receipts.append(pilot._hash(path))
        rows.append(row)
        print(f"{i+1} {arm}", flush=True)
    pilot._require(controller == pilot._controller(), "Controller changed")
    pilot._require(plan["runtime"] == pilot._runtime() and digest == pilot._hash(args.directory / "plan.json")
                   and plan["diagnostic_sha256"] == pilot._hash(Path(__file__)),
                   "Plan or runtime changed")
    result = _check(rows, (ids, tokens[:2], hashes[:2]), args.length, power, args.controls)
    return dict(**result, plan_sha256=digest, reports=receipts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_argument_group("inputs")
    for option in ("model", "external", "tokenizer", "native-profile", "external-profile", "directory"):
        source.add_argument("--"+option, type=Path)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--length", type=int, choices=ref.LENGTHS, default=32)
    p.add_argument("--controls", action="store_true", help="Only 36 new A/A2 pairs at length 32")
    args = p.parse_args(argv)
    if args.worker:
        if bool(args.model) == bool(args.external) or not args.tokenizer:
            p.error("Worker requires one model and a tokenizer")
        _worker(args)
        return 0
    if args.controls and args.length != 32:
        p.error("Control pairs use a fixed prompt length of 32")
    if not all((args.directory, args.model, args.controls or args.external, args.tokenizer,
                args.native_profile, args.external_profile)):
        p.error("Supply all input paths and a new directory")
    args.directory.mkdir()
    report = dict(complete=False, optimization_accepted=False,
                  scope="Startup diagnostic only. Host clocks include overhead and deferred GPU work.")
    try:
        report.update(run(args))
        report["complete"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(report["error"], file=sys.stderr)
    write_report(args.directory / "result.json", report)
    print("result", pilot._hash(args.directory / "result.json"), flush=True)
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
