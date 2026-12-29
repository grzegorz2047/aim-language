"""Short warm-path comparison of three concurrent SmolLM2 DirectML sessions.

Each fresh process owns A, A2 and C. Requests are strictly sequential. Neither
initialization nor memory use is comparable with a single-session deployment.
"""
import argparse
import ctypes
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns as clock, sleep
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import bench_smol_series as series, smol_quick_stats as stats
from tools.qwen4.atomic import publish, write_report
from tools.qwen4.bench_smol_pilot import _hash, _require, _same, ref, external
from tools.qwen4.bench_smol_series import pilot, gpu, workers, _run


def protocol(length, smoke):
    _require(type(length) is int and length in ref.LENGTHS and type(smoke) is bool, "Invalid quick design")
    jobs = stats.schedule()
    if smoke:
        jobs = jobs[:1]
        jobs[0]["rounds"] = jobs[0]["rounds"][:1]
    return dict(schema="smol-quick-1", purpose="check" if smoke else "diagnostic", smoke=smoke,
                length=length, steps=56, mode="capture", capacity=ref.CAPACITY, seed=stats.SEED,
                jobs=jobs, warmups=["creation", "reverse"], arm_sha256=pilot.ARMS, measured_cyclic_gc=False,
                tokenizer_sha256=ref.smol.TOKENIZER, margin_percent=1, cpu_below=pilot.QUIET_BELOW,
                cpu_wait_limit=pilot.WAIT_LIMIT, cpu_interval_seconds=1, timeout_per_job_seconds=120,
                sampling="Two consecutive positive PID samples after the final request only",
                diagnostic_only=True, optimization_accepted=False)


def _runtime():
    data = series._runtime()
    for path in (Path(__file__), Path(stats.__file__)):
        data["files"][path.name] = _hash(path)
    return data


def _orders(job):
    return [job["creation"], job["creation"][::-1], *job["rounds"]]


def _available():
    """Windows MEMORYSTATUSEX. Keep host headroom separate from process usage."""
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("physical", ctypes.c_uint64), ("available", ctypes.c_uint64),
                    ("remaining", ctypes.c_uint64 * 5)]
    data = Status()
    data.length = ctypes.sizeof(data)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
        raise OSError("GlobalMemoryStatusEx failed")
    return data.available


def _plan(directory, digest):
    raw = (directory/"plan.json").read_bytes()
    _require(sha256(raw).hexdigest() == digest, "Changed plan")
    plan = json.loads(raw)
    p = plan["protocol"]
    _require(_same(p, protocol(p["length"], p["smoke"])), "Unrecognized schedule")
    return plan


def _worker(args):
    from tokenizers import Tokenizer
    plan = _plan(args.directory, args.worker)
    p = plan["protocol"]
    job = p["jobs"][args.index]
    data, prompt, ids = pilot._prompt(args.tokenizer, p["length"])
    runtime = _runtime()
    _require(ids == plan["prompt_ids"] and _same(runtime, plan["runtime"]), "Runtime or prompt changed")
    pid = os.getpid()
    created = workers.process_created(pid)
    print(json.dumps(dict(pid=pid, ppid=os.getppid(), created=created)), flush=True)
    _require(input() == "start", "Parent unavailable")
    ref.pin(args.model)
    tokenizer = Tokenizer.from_str(data.decode("utf8"))
    with external.verified(args.external, pilot.CANDIDATE) as (staged, layout):
        paths = {"A": str(args.model), "A2": str(args.model), "C": staged}
        sources = dict(A=pilot.NATIVE, A2=pilot.NATIVE, C=layout["sha256"])
        io, runs = {}, []
        available = [_available()]
        for arm in job["creation"]:
            session = ref.smol._session(paths[arm], 0, capture=True)
            io[arm] = ref.StableIO(session, p["capacity"])
        _require(len({id(x.session) for x in io.values()}) == 3, "Sessions must be independent")
        enabled = gc.isenabled()
        try:
            for r, order in enumerate(_orders(job)):
                if r == 2:
                    available.append(_available())
                    gc.disable()
                for arm in order:
                    start = clock()
                    run = ref.generate(io[arm].session, tokenizer, prompt, p["length"], p["steps"], io=io[arm])
                    run.update(end_ns=clock(), start_ns=start, arm=arm, round_index=r-2)
                    runs.append(run)
        finally:
            if enabled:
                gc.enable()
        available.append(_available())
        print("sample", flush=True)
        _require(input() == "finish", "Missing sampling acknowledgement")
        write_report(args.directory/f"{args.index:03d}.json",
                     dict(index=args.index, plan_sha256=args.worker, pid=pid, created=created, runtime=runtime,
                          sources=sources, creation=list(io), runs=runs, available_bytes=available))
        ref.pin(args.model)


def _acquire(args, plan, index, digest):
    dest = args.directory
    cmd = [sys.executable, "-B", __file__, "--worker", digest, "--index", str(index),
           "--directory", dest, "--model", args.model, "--external", args.external, "--tokenizer", args.tokenizer]
    entry = dict(index=index, before_ns=clock(), cpu=[pilot._cpu()])
    for _ in range(pilot.WAIT_LIMIT):
        sleep(1)
        entry["cpu"].append(pilot._cpu())
        if series._quiet(entry["cpu"]):
            break
    else:
        write_report(dest/"cpu-stop.json", entry)
        raise ValueError(f"No quiet CPU interval before process {index}")
    entry.update(ready_ns=clock(), power_before=pilot._power())
    _require(_same(entry["power_before"], plan["power"]), "Power state changed before launch")
    entry["launched_ns"] = clock()
    child = None
    try:
        with (dest/f"{index:03d}.stderr").open("xb") as err, workers.supervised(cmd, err) as child:
            ready = json.loads(child.stdout.readline())
            pid = ready["pid"]
            created = workers.verify_worker(child, pid, ready["ppid"], ready["created"])
            entry.update(pid=pid, launcher_pid=child.pid, worker_ppid=ready["ppid"], worker_created=created)
            with gpu.Sampler(pid, "timing") as sampler:
                child.stdin.write("start\n")
                child.stdin.flush()
                _require(child.stdout.readline().strip() == "sample", "Worker failed before final sampling")
            child.stdin.write("finish\n")
            child.stdin.flush()
            entry["gpu"] = sampler.result()
            _require(child.wait(timeout=45) == 0, "Worker failed after requests")
    finally:
        entry.update(exited_ns=clock(), returncode=child.poll() if child is not None else None)
        path = dest/f"{index:03d}.json"
        if path.exists():
            entry["report_sha256"] = _hash(path)
        try:
            entry["power_after"] = pilot._power()
        finally:
            write_report(dest/f"{index:03d}.record.json", entry)


def _record(directory, index, digest, plan, reference):
    receipt = (directory/f"{index:03d}.record.json").read_bytes()
    entry = json.loads(receipt)
    raw = (directory/f"{index:03d}.json").read_bytes()
    _require(sha256(raw).hexdigest() == entry["report_sha256"], "Changed worker report")
    row = json.loads(raw)
    _require(all(type(x) is int and 0 < x <= 0xffffffff for x in
                 (row["pid"], entry["pid"], entry["launcher_pid"], entry["worker_ppid"]))
             and entry["worker_ppid"] != entry["pid"] and entry["launcher_pid"] in (entry["worker_ppid"], entry["pid"])
             and row["pid"] == entry["pid"] and row["plan_sha256"] == digest
             and type(entry["index"]) is type(row["index"]) is int and entry["index"] == row["index"] == index
             and type(row["created"]) is type(entry["worker_created"]) is int
             and 0 < row["created"] == entry["worker_created"] < 1 << 64
             and _same(row["sources"], pilot.ARMS) and _same(row["runtime"], plan["runtime"]),
             "Wrong process, model or runtime")
    pilot._check_outputs(row, plan, reference)
    return row, entry, sha256(receipt).hexdigest()


def _validate(plan, row, entry, seen, stamps, traces, prior):
    p = plan["protocol"]
    job = p["jobs"][row["index"]]
    stamp = row["pid"], row["created"]
    _require(stamp not in stamps and entry["returncode"] == 0 and type(entry["returncode"]) is int,
             "Duplicate or failed worker")
    stamps.add(stamp)
    cpu = entry["cpu"]
    _require(2 <= len(cpu) <= pilot.WAIT_LIMIT+1 and series._quiet(cpu)
             and all(type(entry[k]) is int for k in ("before_ns", "ready_ns", "launched_ns", "exited_ns"))
             and prior < entry["before_ns"] < entry["ready_ns"] <= entry["launched_ns"]
             and entry["ready_ns"]-entry["before_ns"] >= (len(cpu)-1)*999_000_000
             and all(_same(entry[k], plan["power"]) for k in ("power_before", "power_after")),
             "Invalid CPU preflight, clock or power state")
    orders = _orders(job)
    _require(len(row["available_bytes"]) == 3 and all(type(n) is int and n >= 0 for n in row["available_bytes"]),
             "Missing physical memory observations")
    _require(row["creation"] == job["creation"] and len(row["runs"]) == 3*len(orders),
             "Wrong creation order or run count")
    rounds = []
    end = entry["launched_ns"]
    for i, run in enumerate(row["runs"]):
        r, pos = divmod(i, 3)
        _require(run["arm"] == orders[r][pos] and type(run["round_index"]) is int
                 and run["round_index"] == r-2 and run["prompt_ids"] == plan["prompt_ids"], "Wrong arm, round or prompt")
        metrics = _run(run, p["length"], p["steps"], seen)
        trace = tuple(run["step_ns"])
        _require(trace not in traces and type(run["start_ns"]) is type(run["end_ns"]) is int
                 and end <= run["start_ns"] and run["start_ns"]+metrics["elapsed_ns"] <= run["end_ns"],
                 "Duplicate trace or inconsistent clocks")
        traces.add(trace)
        end = run["end_ns"]
        if r >= 2:
            if pos == 0:
                rounds.append({})
            rounds[-1][run["arm"]] = metrics
    evidence = entry["gpu"]
    checked = gpu._timing_report(row["pid"], evidence["start_ns"], evidence["end_ns"], evidence["samples"], [])
    _require(checked["complete"] and _same(evidence, checked)
             and end <= checked["start_ns"] < checked["end_ns"] <= entry["exited_ns"], "Invalid final GPU evidence")
    return rounds


def _baseline(directory, plan):
    ids, tokens, hashes = pilot._profiles(directory, plan)
    _require(ids == plan["prompt_ids"], "Unexpected reference prompt")
    return {(field, j): v for field, values in (("tokens", tokens), ("logits_sha256", hashes))
            for j, v in enumerate(values)}


def review(directory, digest):
    result = dict(complete=False, decision="inconclusive", diagnostic_only=True, optimization_accepted=False,
                  plan_sha256=digest, process_count=0)
    try:
        plan = _plan(directory, digest)
        p = plan["protocol"]
        result.update(smoke=p["smoke"], length=p["length"])
        # Inspect authenticated predictions before any resource or timing failure.
        reference, records, problem = {}, [], None
        try:
            reference = _baseline(directory, plan)
        except pilot.Drift:
            raise
        except pilot._INVALID as exc:
            problem = exc
        for i in range(len(p["jobs"])):
            try:
                records.append(_record(directory, i, digest, plan, reference))
                result["process_count"] += 1
            except pilot.Drift:
                raise
            except pilot._INVALID as exc:
                problem = problem or exc
        if (directory/"stop.json").exists():
            raise ValueError(json.loads((directory/"stop.json").read_bytes())["reason"])
        if problem:
            raise problem
        _require(len(records) == len(list(directory.glob("*.record.json")))
                 == len(list(directory.glob("[0-9][0-9][0-9].json")))
                 and not (directory/"cpu-stop.json").exists(), "Unexpected or stopped process")
        _require(_same(plan["runtime"], _runtime()), "Changed runtime")
        controller = plan["controller"]
        _require("Arc" in controller["Name"] and controller["DriverVersion"] and controller["PNPDeviceID"]
                 and _same(controller, json.loads((directory/"controller-end.json").read_bytes())),
                 "Changed controller")
        _require(type(plan["power"]["ac"]) is int and plan["power"]["ac"] == 1
                 and plan["power"]["scheme"], "AC required")
        seen, stamps, traces = set(), set(), set()
        prior, processes = 0, []
        for row, entry, _ in records:
            processes.append(_validate(plan, row, entry, seen, stamps, traces, prior))
            prior = entry["exited_ns"]
        if not p["smoke"]:
            analysis = stats.analyse(processes)
            result.update(analysis=analysis, decision=analysis["decision"])
        return dict(result, complete=True, same_bits=True, generation_count=len(seen),
                    measured_count=sum(3*len(process) for process in processes),
                    available_bytes=[row["available_bytes"] for row, _, _ in records],
                    record_sha256=[rec[2] for rec in records])
    except pilot.Drift as exc:
        result.update(same_bits=False, decision="fail", reason=str(exc))
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
    return result


def _prepare(args):
    p = protocol(args.length, args.smoke)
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
        publish(args.directory/f"profile-{arm}.json", raw)
        plan["profiles"][arm] = sha256(raw).hexdigest()
    reference = _baseline(args.directory, plan)
    write_report(args.directory/"plan.json", plan)
    digest = _hash(args.directory/"plan.json")
    print(f"plan {digest}", flush=True)
    return plan, digest, reference


def run(args):
    plan, digest, reference = _prepare(args)
    prior = 0
    seen, stamps, traces = set(), set(), set()
    jobs = plan["protocol"]["jobs"]
    try:
        for i in range(len(jobs)):
            _acquire(args, plan, i, digest)
            row, entry, _ = _record(args.directory, i, digest, plan, reference)
            _validate(plan, row, entry, seen, stamps, traces, prior)
            prior = entry["exited_ns"]
            print(f"{i+1}/{len(jobs)} processes", flush=True)
        series._finish_controller(args.directory)
    except (Exception, KeyboardInterrupt) as exc:
        write_report(args.directory/"stop.json", dict(index=i, reason=f"Stopped at {i}: {type(exc).__name__}: {exc}"))
    return review(args.directory, digest)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    for option in ("model", "external", "tokenizer", "native-profile", "external-profile"):
        cli.add_argument("--"+option, type=Path)
    cli.add_argument("--length", type=int, choices=ref.LENGTHS, default=32)
    cli.add_argument("--smoke", action="store_true", help="One process and one round after warming up, no estimate")
    cli.add_argument("--review", help="Recompute from the original directory and independent plan SHA-256")
    cli.add_argument("--worker", help=argparse.SUPPRESS)
    cli.add_argument("--index", type=int, help=argparse.SUPPRESS)
    args = cli.parse_args(argv)
    if args.worker:
        _worker(args)
        return 0
    try:
        if args.review:
            result = review(args.directory, args.review)
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            _require(all((args.model, args.external, args.tokenizer, args.native_profile, args.external_profile)),
                     "Supply both models, tokenizer and both matched profiles")
            args.directory.mkdir()
            try:
                result = run(args)
            except (Exception, KeyboardInterrupt) as exc:
                result = dict(complete=False, decision="fail" if isinstance(exc, pilot.Drift) else "inconclusive",
                              diagnostic_only=True, optimization_accepted=False, reason=f"{type(exc).__name__}: {exc}")
            write_report(args.directory/"result.json", result)
            print("result", _hash(args.directory/"result.json"), flush=True)
        if result["decision"] == "fail":
            print(result.get("reason", "Diagnostic regression"), file=sys.stderr)
            return 1
        if not result["complete"]:
            print(result["reason"], file=sys.stderr)
            return 2
        return 0
    except Exception as exc:
        print(f"Cannot complete quick comparison: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
