"""Separate verified timing and sampled GPU memory experiments for SmolLM2 on Arc.

One process per arm, never retry a measured process or splice partial attempts.
A successful invocation means the acquisition completed, not a deployment pass.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import random
import re
from statistics import median
from subprocess import SubprocessError
import sys
from time import perf_counter_ns as clock, sleep
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import bench_smol_pilot as pilot, smol_statistics as stats
from tools.qwen4 import smol_worker as workers, smol_series_gpu as gpu, smol_series_stats as inference
from tools.qwen4.atomic import publish, write_report
from tools.qwen4.bench_smol_pilot import _hash, _require, _same, ref, external
from tools.qwen4.compare_smol_reference import _run
from tools.qwen4.ram_windows import _process


SEEDS = {"timing": 250608, "memory": 250610}
WAIT = 300
EXTRA = ("bench_smol_series.py", "smol_series_gpu.py", "smol_series_stats.py",
         "smol_statistics.py", "smol_bounds.py")


def _runtime():
    data = pilot._runtime()
    data["files"].update({name: _hash(Path(__file__).with_name(name)) for name in EXTRA})
    return data


def protocol(mode, length, smoke, include_gls):
    _require(mode in SEEDS and type(smoke) is bool and type(include_gls) is bool
             and type(length) is int and length in ref.LENGTHS, "Unknown design")
    rng = random.Random(SEEDS[mode])
    size = inference.TIMING_TOTAL if mode == "timing" else inference.PEAK_TOTAL
    orders = []
    for _ in range(size//6):
        group = [list(order) for order in permutations(pilot.ARMS)]
        rng.shuffle(group)
        orders.extend(group)
    return dict(schema="smol-series-1", purpose="check" if smoke else "measurement",
                phase=mode, smoke=smoke, mode="capture", steps=56, length=length, warmups=1, repeats=5,
                capacity=ref.CAPACITY, seed=SEEDS[mode], order=orders[:1] if smoke else orders,
                arm_sha256=pilot.ARMS, tokenizer_sha256=ref.smol.TOKENIZER,
                endpoints=list(inference.TIMING_ENDPOINTS if mode == "timing" else inference.PEAK_ENDPOINTS),
                clocks="Geometric mean of five warm TTFT, elapsed, decode. Median of step p50, p95.",
                start="First token and full first request include model verification, once.",
                cpu_checks_max=WAIT, cpu_check_seconds=1, cpu_before_percent_below=pilot.QUIET_BELOW,
                sampling="First consecutive positive PID pair after requests" if mode == "timing" else "Sampled PID maximum",
                post_reads_limit=gpu.FINAL_LIMIT if mode == "timing" else 0, controller_end_limit=3,
                interval_ms=25, margin_percent=1, include_gls=include_gls, tail_max=3, cap=1.15,
                invalid="No replacement workers. Keep all records and stop on technical failure.",
                optimization_accepted=False)


def _worker(args):
    from tokenizers import Tokenizer
    raw = (args.directory / "plan.json").read_bytes()
    _require(sha256(raw).hexdigest() == args.worker, "Worker plan changed")
    plan = json.loads(raw)
    p = plan["protocol"]
    data, prompt, ids = pilot._prompt(args.tokenizer, p["length"])
    runtime = _runtime()
    _require(ids == plan["prompt_ids"] and _same(runtime, plan["runtime"]), "Runtime or prompt changed")
    pid = os.getpid()
    created = workers.process_created(pid)
    print(json.dumps(dict(pid=pid, ppid=os.getppid(), created=created)), flush=True)
    _require(input() == "start", "Parent unavailable")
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
        setup = clock()
        session = ref.smol._session(path, 0, capture=True)
        built = clock()
        io = ref.StableIO(session, p["capacity"])
        runs = [ref.generate(session, tokenizer, prompt, p["length"], p["steps"], start=start, io=io)]
        for _ in range(p["warmups"] + p["repeats"]):
            runs.append(ref.generate(session, tokenizer, prompt, p["length"], p["steps"], io=io))
        memory = _process()
        end = clock()
        # The sampler's last read must happen before the model is released.
        print("sample", flush=True)
        _require(input() == "finish", "Missing sampling acknowledgement")
        row = dict(complete=True, pid=pid, created=created, plan_sha256=args.worker, index=args.index,
                   source="native" if args.model else "external", source_sha256=checked, start_ns=start,
                   session_start_ns=setup, session_end_ns=built, end_ns=end, ttft_ns=runs[0]["step_ns"][0],
                   verification_ns=verified-start, runs=runs, memory=memory, runtime=runtime)
        write_report(args.directory / f"{args.index:03d}.json", row)
        if args.model:
            ref.pin(args.model)


def _load(a, b):
    _require(all(isinstance(x, list) and len(x) == 3 and all(type(v) is int and v >= 0 for v in x)
                 for x in (a, b)), "Invalid counters")
    try:
        return pilot._load(a, b)
    except ValueError:
        return None  # Discontinuous counters are never evidence of a quiet host.


def _quiet(observations):
    _require(2 <= len(observations) <= WAIT+1, "Missing CPU preflight")
    ok = [v is not None and v < pilot.QUIET_BELOW
          for v in (_load(a, b) for a, b in zip(observations, observations[1:]))]
    _require(not any(ok[:-1]), "Skipped a quiet interval")
    return ok[-1]


def _acquire(args, plan, index, arm, digest):
    directory = args.directory
    source = ["--external", args.external] if arm == "C" else ["--model", args.model]
    cmd = [sys.executable, "-B", __file__, "--worker", digest, "--index", str(index),
           "--directory", directory, "--tokenizer", args.tokenizer, *source]
    entry = dict(arm=arm, index=index, preflight_cpu=[pilot._cpu()], preflight_start_ns=clock())
    obs = entry["preflight_cpu"]
    for _ in range(WAIT):
        sleep(1)
        obs.append(pilot._cpu())
        if _quiet(obs):
            break
    else:
        write_report(directory / "cpu-stop.json", entry)
        raise ValueError(f"No quiet interval before slot {index}")
    entry.update(preflight_end_ns=clock(), power_before=pilot._power())
    _require(_same(entry["power_before"], plan["power"]), "Power state changed before launch")
    entry["launched_ns"] = clock()
    child = None
    try:
        with (directory / f"{index:03d}.stderr").open("xb") as err, workers.supervised(cmd, err) as child:
            ready = json.loads(child.stdout.readline())
            pid = ready["pid"]
            created = workers.verify_worker(child, pid, ready["ppid"], ready["created"])
            entry.update(pid=pid, launcher_pid=child.pid, worker_ppid=ready["ppid"], worker_created=created)
            with gpu.Sampler(pid, plan["protocol"]["phase"]) as sampler:
                child.stdin.write("start\n")
                child.stdin.flush()
                _require(child.stdout.readline().strip() == "sample", "Worker failed during inference")
            # Let the worker publish its predictions even when reading the counter failed.
            child.stdin.write("finish\n")
            child.stdin.flush()
            entry["gpu"] = sampler.result()
            _require(child.wait(timeout=45) == 0, "Worker exited abnormally")
    finally:
        entry.update(exited_ns=clock(), returncode=child.poll() if child is not None else None)
        path = directory / f"{index:03d}.json"
        if path.exists():
            entry["report_sha256"] = _hash(path)
        try:
            entry.update(cpu_after=pilot._cpu(), power_after=pilot._power())
        finally:
            write_report(directory / f"{index:03d}.record.json", entry)
    return entry

def _validate(row, entry, plan, index, seen, traces, stamps, prior):
    p = plan["protocol"]
    stamp = row["pid"], row["created"]
    _require(type(row["created"]) is int and type(entry["worker_created"]) is int
             and 0 < row["created"] == entry["worker_created"] < 1 << 64 and stamp not in stamps
             and type(entry["returncode"]) is int and entry["returncode"] == 0,
             f"Failed or repeated process at {index}")
    stamps.add(stamp)
    obs = entry["preflight_cpu"]
    t, u = entry["preflight_start_ns"], entry["preflight_end_ns"]
    _require(type(t) is int and type(u) is int and prior < t < u <= entry["launched_ns"]
             and _quiet(obs) and u-t >= (len(obs)-1)*999_000_000, "Invalid CPU preflight")
    for field in ("power_before", "power_after"):
        _require(_same(entry[field], plan["power"]), "Power state changed")
    runs = row["runs"]
    _require(len(runs) == 7, "Expected exactly seven generations")
    times = [_run(r, p["length"], p["steps"], seen) for r in runs]
    _require(all(r["prompt_ids"] == plan["prompt_ids"] for r in runs), "Wrong prompt")
    _require(type(row["verification_ns"]) is int
             and 0 < row["verification_ns"] < row["session_start_ns"]-row["start_ns"]
             and times[0]["ttft_ns"] == row["ttft_ns"]
             and sum(t["elapsed_ns"] for t in times) <= row["end_ns"]-row["start_ns"],
             "Inconsistent verification or generation clocks")
    trace = tuple(tuple(r["step_ns"]) for r in runs)
    _require(trace not in traces, "Repeated timing trace")
    traces.add(trace)
    sampled = gpu.validate(entry["gpu"], row["pid"], p["phase"], row,
                           launched_ns=entry["launched_ns"], exited_ns=entry["exited_ns"])
    memory = row["memory"]
    _require(set(memory) == set(pilot.MEMORY) and all(type(v) is int and v > 0 for v in memory.values())
             and memory["private_bytes"] <= memory["peak_pagefile_bytes"]
             and memory["working_set_bytes"] <= memory["peak_working_set_bytes"], "Invalid process memory")
    details = dict(index=index, arm=entry["arm"], cpu_percent=_load(obs[-1], entry["cpu_after"]),
                   waited_seconds=(u-t)/1e9, session_ns=row["session_end_ns"]-row["session_start_ns"],
                   verification_ns=row["verification_ns"])
    if p["phase"] == "memory":
        details.update(coverage=sampled["coverage"], max_gap_ns=sampled["max_gap_ns"])
        return dict(peak_gpu_shared_bytes=sampled["peak_gpu_shared_bytes"]), details
    metrics = {k: median(m[k] for m in times[2:]) for k in ("p50_step_ns", "p95_step_ns")}
    metrics.update(memory, gpu_shared_bytes=sampled["gpu_shared_bytes"],
                   startup_ns=row["ttft_ns"], startup_elapsed_ns=times[0]["elapsed_ns"])
    return stats.warm_metrics(metrics, runs), details


def _read_plan(directory, digest):
    raw = (directory / "plan.json").read_bytes()
    _require(sha256(raw).hexdigest() == digest, "Unexpected plan digest")
    plan = json.loads(raw)
    p = plan["protocol"]
    _require(_same(p, protocol(p["phase"], p["length"], p["smoke"], p["include_gls"])),
             "Unexpected protocol or schedule")
    _require(re.fullmatch("[0-9a-f]{32}", plan["trial_id"]), "Invalid trial identifier")
    return plan


def review(directory, digest):
    result = dict(complete=False, decision="inconclusive", optimization_accepted=False,
                  plan_sha256=digest, process_count=0)
    try:
        plan = _read_plan(directory, digest)
        p = plan["protocol"]
        result.update(phase=p["phase"], length=p["length"], smoke=p["smoke"])
        # Compare predictions on all authenticated receipts first. Later system
        # or sampling errors must not overwrite an established mismatch.
        records = pilot._records(directory, plan, digest, result)
        _require(_same(plan["runtime"], _runtime()), "Changed runtime")
        controller = plan["controller"]
        _require("Arc" in controller["Name"] and controller["DriverVersion"] and controller["PNPDeviceID"]
                 and _same(controller, json.loads((directory / "controller-end.json").read_bytes())),
                 "Changed controller")
        _require(type(plan["power"]["ac"]) is int and plan["power"]["ac"] == 1
                 and plan["power"]["scheme"], "AC required")
        _require(len(records) == 3*len(p["order"]) == len(list(directory.glob("*.record.json")))
                 == len(list(directory.glob("[0-9][0-9][0-9].json"))), "Unexpected number of records")
        seen, traces, stamps = set(), set(), set()
        prior = 0
        blocks, diagnostics = [], []
        for i, (row, entry, _) in enumerate(records):
            metrics, details = _validate(row, entry, plan, i, seen, traces, stamps, prior)
            prior = entry["exited_ns"]
            if not i % 3:
                blocks.append({})
            blocks[-1][entry["arm"]] = metrics
            diagnostics.append(details)
        if p["phase"] == "memory":
            result["largest_sample_bytes"] = {
                arm: max(block[arm]["peak_gpu_shared_bytes"] for block in blocks) for arm in pilot.ARMS}
        if not p["smoke"]:
            analysis = (inference.analyse_timing(blocks, include_gls=p["include_gls"])
                        if p["phase"] == "timing" else inference.analyse_peak(blocks))
            result.update(analysis=analysis, decision=analysis["decision"])
        return dict(result, complete=True, same_bits=True, generation_count=len(seen),
                    record_sha256=[r[2] for r in records], metrics=blocks, diagnostics=diagnostics)
    except pilot.Drift as exc:
        result.update(same_bits=False, decision="fail", reason=str(exc))
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
    return result


def _prepare(args):
    p = protocol(args.phase, args.length, args.smoke, args.gls == "gate")
    controller, power = pilot._controller(), pilot._power()
    _require(power["ac"] == 1, "Connect AC power before acquisition")
    ref.pin(args.model)
    with external.verified(args.external, pilot.CANDIDATE):
        pass
    _, _, prompt = pilot._prompt(args.tokenizer, args.length)
    plan = dict(trial_id=uuid4().hex, protocol=p, controller=controller, power=power, runtime=_runtime(),
                prompt_ids=prompt, profiles={})
    for arm, path in (("A", args.native_profile), ("C", args.external_profile)):
        raw = path.read_bytes()
        publish(args.directory / f"profile-{arm}.json", raw)
        plan["profiles"][arm] = sha256(raw).hexdigest()
    outputs = pilot._profiles(args.directory, plan)
    _require(outputs[0] == prompt, "Mismatched reference prompt")
    write_report(args.directory / "plan.json", plan)
    digest = _hash(args.directory / "plan.json")
    print(f"plan {digest}", flush=True)
    return plan, digest, outputs


def _finish_controller(directory):
    # Retry a missing response only. Never retry a reported change of device.
    for attempt in range(1, 4):
        try:
            device = pilot._controller()
        except (OSError, SubprocessError, json.JSONDecodeError) as exc:
            write_report(directory / f"controller-error-{attempt}.json",
                         dict(attempt=attempt, reason=f"{type(exc).__name__}: {exc}"))
            if attempt == 3:
                raise
            sleep(1)
        else:
            write_report(directory / "controller-end.json", device)
            return


def run(args):
    plan, digest, baseline = _prepare(args)
    p = plan["protocol"]
    seen, traces, stamps = set(), set(), set()
    prior = 0
    index = -1
    try:
        for index, arm in enumerate(a for order in p["order"] for a in order):
            entry = _acquire(args, plan, index, arm, digest)
            raw = (args.directory / f"{index:03d}.json").read_bytes()
            _require(sha256(raw).hexdigest() == entry["report_sha256"], "Worker data changed")
            row = json.loads(raw)
            pilot._provenance(row, entry, plan, digest)
            _require(all(ref.identity(r) == baseline for r in row["runs"]), "Output or prompt changed")
            _validate(row, entry, plan, index, seen, traces, stamps, prior)
            prior = entry["exited_ns"]
            if p["smoke"] or (index+1) % 18 == 0:
                print(f"{index+1}/{3*len(p['order'])} processes", flush=True)
        _finish_controller(args.directory)
    except (Exception, KeyboardInterrupt) as exc:
        write_report(args.directory / "worker-stop.json",
                     dict(index=index, reason=f"Stopped at {index}: {type(exc).__name__}: {exc}"))
    return review(args.directory, digest)


def combine(timing, peak):
    """Require both raw directories and both independently retained result hashes."""
    checked = {}
    plans = []
    for mode, (directory, result_digest) in (("timing", timing), ("memory", peak)):
        directory = Path(directory)
        raw = (directory / "result.json").read_bytes()
        _require(sha256(raw).hexdigest() == result_digest, "Unexpected result digest")
        expected = json.loads(raw)
        digest = expected["plan_sha256"]
        result = review(directory, digest)
        _require(result["complete"] and _same(result, expected) and not result["smoke"]
                 and result["phase"] == mode, "Need a reproduced complete measurement for each phase")
        plans.append(_read_plan(directory, digest))
        checked[mode] = result
    for field in ("profiles", "runtime", "controller", "prompt_ids", "power"):
        _require(_same(plans[0][field], plans[1][field]), f"Mismatched {field}")
    gls = plans[0]["protocol"]["include_gls"]
    _require(plans[0]["trial_id"] != plans[1]["trial_id"] and gls == plans[1]["protocol"]["include_gls"],
             "Duplicate trial or incompatible decision rule")
    result = inference.analyse(checked["timing"]["metrics"], checked["memory"]["metrics"], include_gls=gls)
    return dict(result, complete=True, same_bits=True, length=checked["timing"]["length"],
                timing_result_sha256=timing[1], memory_result_sha256=peak[1])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "external", "tokenizer", "native-profile", "external-profile", "directory"):
        cli.add_argument("--"+name, type=Path)
    cli.add_argument("--length", type=int, choices=ref.LENGTHS, default=32)
    cli.add_argument("--phase", choices=tuple(SEEDS))
    cli.add_argument("--gls", choices=("gate", "sensitivity"), default="sensitivity",
                     help="Predeclare GLS role. The agreed split design uses sensitivity only.")
    cli.add_argument("--smoke", action="store_true", help="One triplet only, excluded from analysis")
    cli.add_argument("--worker", help=argparse.SUPPRESS)
    cli.add_argument("--index", type=int, help=argparse.SUPPRESS)
    cli.add_argument("--review", help="Recompute from raw data with an independent plan SHA-256")
    cli.add_argument("--timing-result", nargs=2, metavar=("DIR", "SHA256"))
    cli.add_argument("--memory-result", nargs=2, metavar=("DIR", "SHA256"))
    cli.add_argument("--output", type=Path)
    args = cli.parse_args(argv)
    if args.worker:
        _worker(args)
        return 0
    try:
        if args.timing_result or args.memory_result:
            _require(args.timing_result and args.memory_result and args.output, "Supply both results and --output")
            _require(args.output.parent.resolve() not in {Path(args.timing_result[0]).resolve(),
                                                         Path(args.memory_result[0]).resolve()},
                     "Combined report must be outside both input directories")
            result = combine(args.timing_result, args.memory_result)
            write_report(args.output, result)
            print("combined", _hash(args.output))
        elif args.review:
            result = review(args.directory, args.review)
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            _require(all((args.model, args.external, args.tokenizer, args.directory, args.phase,
                          args.native_profile, args.external_profile)), "Provide phase and all input paths")
            args.directory.mkdir()
            try:
                result = run(args)
            except (Exception, KeyboardInterrupt) as exc:
                drift = isinstance(exc, pilot.Drift)
                result = dict(complete=False, decision="fail" if drift else "inconclusive",
                              optimization_accepted=False, reason=f"{type(exc).__name__}: {exc}")
            write_report(args.directory / "result.json", result)
            print("result", _hash(args.directory / "result.json"), flush=True)
        if result["decision"] == "fail":
            print(result.get("reason", "Measured regression"), file=sys.stderr)
            return 1
        if not result["complete"]:
            print(result["reason"], file=sys.stderr)
            return 2
        return 0
    except Exception as exc:
        print(f"Cannot complete experiment: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
