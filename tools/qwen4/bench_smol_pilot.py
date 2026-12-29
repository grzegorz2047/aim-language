"""Run a predeclared SmolLM2 GPU pilot. Each invocation of the worker is one process.

A and A2 are the same original graph. C is the specific staged graph of Dev6.5.
There is no release mode. Keep the whole directory and the printed plan digest.
"""

import argparse
from contextlib import ExitStack
import ctypes as ct
from hashlib import sha256
from itertools import permutations
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import median, stdev
import subprocess
import sys
from time import perf_counter_ns as clock, sleep
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import probe_smol_reference as ref, smol_external_dml as external
from tools.qwen4 import smol_gpu_sample as gpu, smol_worker as workers
from tools.qwen4.atomic import publish, write_report
from tools.qwen4.compare_smol_reference import _run, _screen
from tools.qwen4.compare_smol_trial import METRICS
from tools.qwen4.ram_windows import _process


CANDIDATE = "25df4113decf59a26b47bff6b54ae5e0bb799890e9e88d4439f64ca5f3018010"
NATIVE = ref.smol.MODEL
ARMS = {"A": NATIVE, "A2": NATIVE, "C": CANDIDATE}
INTERVAL = 25
QUIET_BELOW = 25
WAIT_LIMIT = 30
SEED = 250606
MEMORY = METRICS[5:9]
V2_FILES = ("bench_smol_pilot.py", "probe_smol_reference.py", "probe_smol_generation.py",
         "smol_external_dml.py", "smol_gpu_sample.py", "ram_windows.py",
         "compare_smol_trial.py", "compare_smol_reference.py", "smol_resident.py")
FILES = (*V2_FILES, "smol_mapped.py", "dense_hf.py", "dml_options.py", "../bench_onnx_gpu25.py",
         "atomic.py", "smol_worker.py")


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _same(x, y):
    return json.dumps(x, sort_keys=True, allow_nan=False) == json.dumps(y, sort_keys=True, allow_nan=False)


def _require(test, why):
    if not test:
        raise ValueError(why)


def _runtime():
    import numpy
    import onnx
    import tokenizers
    settings = ref.smol._settings(0, False)
    settings["session_config"]["ep.dml.enable_graph_capture"] = "1"
    return dict(python=sys.version.split()[0], ort=ref.smol.ort.__version__, tokenizers=tokenizers.__version__,
                provider=ref.smol.gpu.PROVIDER, device=0, settings=settings,
                numpy=numpy.__version__, onnx=onnx.__version__,
                files={name: _hash(Path(__file__).parent / name) for name in FILES})


def _controller():
    command = ("Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,PNPDeviceID "
               "| ConvertTo-Json -Compress")
    raw = subprocess.check_output(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                                  timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
    device = json.loads(raw)
    _require(isinstance(device, dict) and "Arc" in device["Name"] and device["DriverVersion"]
             and device["PNPDeviceID"], "Expected one Intel Arc controller and its driver")
    return device


def _power():
    status = (ct.c_ubyte * 12)()
    guid = ct.c_void_p()
    k = ct.windll.kernel32
    if not k.GetSystemPowerStatus(ct.byref(status)) or ct.windll.powrprof.PowerGetActiveScheme(
            None, ct.byref(guid)) or not guid.value:
        raise OSError("Power state unavailable")
    try:
        from uuid import UUID
        return dict(ac=int(status[0]), scheme=str(UUID(bytes_le=ct.string_at(guid, 16))))
    finally:
        k.LocalFree(guid)


def _cpu():
    values = [ct.c_uint64() for _ in range(3)]
    if not ct.windll.kernel32.GetSystemTimes(*(ct.byref(x) for x in values)):
        raise OSError("System CPU counters unavailable")
    return [v.value for v in values]


def _load(before, after):
    _require(all(isinstance(x, list) and len(x) == 3 and all(type(t) is int and t >= 0 for t in x)
                 for x in (before, after)), "Invalid CPU counters")
    idle, kernel, user = (y-x for x, y in zip(before, after, strict=True))
    _require(0 <= idle <= kernel and user >= 0 and kernel+user > 0, "Invalid system CPU times")
    return 100 * (1 - idle / (kernel + user))


def _quiet():
    counts = [_cpu()]
    for _ in range(WAIT_LIMIT):
        sleep(1)
        counts.append(_cpu())
        if _load(*counts[-2:]) < QUIET_BELOW:
            break
    return counts


def _ready(counts):
    _require(isinstance(counts, list) and 2 <= len(counts) <= WAIT_LIMIT+1, "Missing CPU preflight")
    values = [_load(a, b) for a, b in zip(counts, counts[1:])]
    _require(all(v >= QUIET_BELOW for v in values[:-1]), "Skipped a quiet interval")
    return values[-1] < QUIET_BELOW


def _schedule(purpose):
    if purpose == "smoke":
        return [["A", "A2", "C"]]
    _require(purpose == "pilot", "No decision series in this tool")
    rng = random.Random(SEED)
    orders = [list(order) for order in permutations(ARMS)] * 2
    rng.shuffle(orders)
    return orders


def _protocol(purpose, length):
    _require(type(length) is int and length in ref.LENGTHS, "Invalid prompt length")
    return dict(schema="smol-pilot-v3", purpose=purpose, order=_schedule(purpose), seed=SEED,
                cpu_before_percent_below=QUIET_BELOW, cpu_checks_max=WAIT_LIMIT, cpu_check_seconds=1,
                arm_sha256=ARMS, tokenizer_sha256=ref.smol.TOKENIZER, interval_ms=INTERVAL,
                margin_percent=1, mode="capture", capacity=ref.CAPACITY, length=length,
                steps=56, warmups=1, repeats=5, startup="model SHA included, separate verified-file clock",
                sampling="maximum observed PID Shared Usage, not a continuous peak", optimization_accepted=False)


def _prompt(tokenizer, length):
    from tokenizers import Tokenizer
    data = ref.smol._read(tokenizer, 2104556, ref.smol.TOKENIZER)
    parsed = Tokenizer.from_str(data.decode("utf8"))
    text = ref.prompts(parsed)[length]
    return data, text, parsed.encode(text, add_special_tokens=False).ids


def _worker(args):
    from tokenizers import Tokenizer
    plan = json.loads((args.directory / "plan.json").read_bytes())
    protocol = plan["protocol"]
    n, steps = protocol["length"], protocol["steps"]
    data, prompt, ids = _prompt(args.tokenizer, n)
    runtime = _runtime()
    _require(ids == plan["prompt_ids"] and _same(runtime, plan["runtime"]), "Runtime or prompt changed")
    _require(_hash(args.directory / "plan.json") == args.worker, "Plan changed")
    source = "native" if args.model else "external"
    created = workers.process_created(os.getpid())
    print(json.dumps(dict(pid=os.getpid(), ppid=os.getppid(), created=created)), flush=True)
    _require(input() == "start", "Parent did not start the trial")
    with ExitStack() as stack:
        start = clock()
        if args.model:
            ref.pin(args.model)
            path, checked = str(args.model), NATIVE
        else:
            path, info = stack.enter_context(external.verified(args.external, CANDIDATE))
            checked = info["sha256"]
        verified = clock()
        tokenizer = Tokenizer.from_str(data.decode("utf8"))
        session = ref.smol._session(path, 0, capture=True)
        io = ref.StableIO(session, ref.CAPACITY)
        runs = [ref.generate(session, tokenizer, prompt, n, steps, start=start, io=io)]
        for _ in range(protocol["warmups"] + protocol["repeats"]):
            runs.append(ref.generate(session, tokenizer, prompt, n, steps, io=io))
        memory = _process()
        finish = clock()
        # The final PDH sample must be taken before releasing the session.
        print("sample", flush=True)
        _require(input() == "finish", "Missing end-of-sampling signal")
        if args.model:
            ref.pin(args.model)
        report = dict(complete=True, pid=os.getpid(), created=created, plan_sha256=args.worker, index=args.index,
                      source=source, source_sha256=checked, started_ns=start, finished_ns=finish,
                      verification_ns=verified-start, runs=runs, memory=memory, runtime=runtime)
        write_report(args.directory / f"{args.index:03d}.json", report)


def _child(args, index, arm, digest):
    directory = args.directory
    source = ["--external", args.external] if arm == "C" else ["--model", args.model]
    cmd = [sys.executable, "-B", __file__, "--worker", digest, "--index", str(index),
           "--directory", directory, "--tokenizer", args.tokenizer, *source]
    before = _power()
    launched = clock()
    with (directory / f"{index:03d}.stderr").open("xb") as err, workers.supervised(cmd, err) as child:
        ready = json.loads(child.stdout.readline())
        pid = ready["pid"]
        created = workers.verify_worker(child, pid, ready["ppid"], ready["created"])
        with gpu.SharedGpuSampler(pid, interval_ms=INTERVAL) as sampler:
            child.stdin.write("start\n")
            child.stdin.flush()
            _require(child.stdout.readline().strip() == "sample", f"Worker {index} failed during inference")
        child.stdin.write("finish\n")
        child.stdin.flush()
        _require(child.wait(timeout=45) == 0, f"Worker {index} did not complete")
    end = clock()
    return dict(index=index, arm=arm, pid=pid, launcher_pid=child.pid, worker_ppid=ready["ppid"],
                worker_created=created, launched_ns=launched, exited_ns=end,
                power_before=before, power_after=_power(), cpu_after=_cpu(),
                report_sha256=_hash(directory / f"{index:03d}.json"), gpu=sampler.result())


def _provenance(row, entry, plan, digest):
    arm, pid = entry["arm"], entry["pid"]
    _require(row.get("complete") is True and "error" not in row and row["plan_sha256"] == digest
             and all(type(v) is int and 0 < v <= 0xffffffff
                     for v in (pid, row["pid"], entry["launcher_pid"], entry["worker_ppid"]))
             and entry["worker_ppid"] != pid
             and type(entry["index"]) is int and type(row["index"]) is int
             and entry["launcher_pid"] in (entry["worker_ppid"], pid)
             and row["index"] == entry["index"] and row["pid"] == pid
             and _same(row["runtime"], plan["runtime"])
             and row["source"] == ("external" if arm == "C" else "native")
             and row["source_sha256"] == ARMS[arm], "Wrong arm, report, process or runtime")
    if plan["protocol"]["schema"] == "smol-pilot-v3":
        _require(type(row["created"]) is int and type(entry["worker_created"]) is int
                 and 0 < row["created"] == entry["worker_created"] < 1 << 64, "Wrong worker creation time")


def _metrics(row, entry, plan, digest, used):
    _provenance(row, entry, plan, digest)
    p, pid = plan["protocol"], entry["pid"]
    _require(_same(entry["power_before"], plan["power"]) and _same(entry["power_after"], plan["power"]),
             "Power source or scheme changed")
    _require(_ready(entry["preflight_cpu"]), "CPU not ready before worker")
    if p["schema"] == "smol-pilot-v3":
        _require(_same(entry["preflight_cpu"][-1], entry["cpu_before"])
                 and type(entry["preflight_end_ns"]) is int
                 and 0 < entry["preflight_end_ns"] <= entry["launched_ns"], "Invalid CPU preflight boundary")
    start, end = row["started_ns"], row["finished_ns"]
    _require(all(type(v) is int for v in (start, end, entry["launched_ns"], entry["exited_ns"]))
             and 0 < entry["launched_ns"] <= start < end <= entry["exited_ns"], "Bad process boundaries")
    sampling = entry["gpu"]
    _require(sampling.get("complete") is True, f"GPU sample failure at slot {entry['index']}: {sampling.get('errors')}")
    gpu.validate(sampling, pid, interval_ms=INTERVAL)
    _require(entry["launched_ns"] <= sampling["samples"][0]["perf_counter_ns"] <= sampling["start_ns"] <= start
             and end <= sampling["end_ns"] <= sampling["samples"][-1]["perf_counter_ns"] <= entry["exited_ns"],
             "GPU sampling did not bracket the measurements")
    runs = row["runs"]
    _require(len(runs) == 1 + p["warmups"] + p["repeats"], "Missing generations")
    timing = [_run(r, p["length"], p["steps"], used) for r in runs]
    _require(any(s["bytes"] and s["perf_counter_ns"] < start + timing[0]["elapsed_ns"]
                 for s in sampling["samples"]), "Missing positive GPU sample before first request ended")
    _require(sum(t["elapsed_ns"] for t in timing) <= end-start, "Inconsistent process duration")
    _require(all(r["prompt_ids"] == plan["prompt_ids"] for r in runs), "Wrong prompt")
    if any(ref.identity(r) != ref.identity(runs[0]) for r in runs[1:]):
        raise Drift("Output changed within a process")
    verification = row["verification_ns"]
    _require(type(verification) is int and 0 < verification < timing[0]["ttft_ns"], "Invalid SHA clock")
    memory = row["memory"]
    _require(set(memory) == set(MEMORY) and all(type(v) is int and v > 0 for v in memory.values())
             and memory["private_bytes"] <= memory["peak_pagefile_bytes"]
             and memory["working_set_bytes"] <= memory["peak_working_set_bytes"], "Invalid process memory")
    warm = timing[1+p["warmups"]:]
    metrics = {k: median(t[k] for t in warm) for k in METRICS[:5]}
    metrics.update(memory, gpu_shared_bytes=sampling["gpu_shared_bytes"],
                   peak_gpu_shared_bytes=sampling["peak_gpu_shared_bytes"],
                   startup_ns=timing[0]["ttft_ns"], startup_elapsed_ns=timing[0]["elapsed_ns"])
    return metrics, ref.identity(runs[0]), dict(cpu_percent=_load(entry["cpu_before"], entry["cpu_after"]),
              model_verification_ns=verification, startup_after_verification_ns=timing[0]["ttft_ns"]-verification)


class Drift(ValueError):
    """Bitwise output mismatch, distinct from an incomplete measurement."""


def _summary(rows):
    ratios = {}
    worst_s = 0.0
    for x, y in (("A2", "A"), ("A", "A2"), ("C", "A"), ("C", "A2")):
        ratios[x + "_vs_" + y] = stats = {}
        for k in rows[0][x]:
            # Normalize the adverse direction for stalls. Keep throughput changes in tok/s units.
            raw = [r[x][k]/r[y][k] for r in rows]
            bad = [1/v for v in raw] if k == "decode_tokens_s" else raw
            s = 100*stdev(math.log(v) for v in raw) if len(raw) > 1 else None
            worst_s = max(worst_s, s or 0)
            stats[k] = dict(log_ratio_sd_percent=s, max_cost_ratio=max(bad),
                            over_115_percent=sum(v > 1.15 for v in bad),
                            change_percent=100*math.expm1(sum(map(math.log, raw))/len(raw)))
    result = dict(ratios=ratios, medians={arm: {k: median(r[arm][k] for r in rows)
                                                for k in rows[0][arm]} for arm in ARMS})
    if len(rows) == 12:
        n = max(102, 6*math.ceil(14*worst_s**2/6))
        result.update(max_log_ratio_sd_percent=worst_s, proposed_blocks=n, noise_too_high=n > 300)
    return result


def _validate_plan(plan, end_controller, *, archive=False):
    protocol = plan["protocol"]
    expected = _protocol(protocol["purpose"], protocol["length"])
    runtime = _runtime()
    if archive:
        # v2 did not record the extra files or package versions. The former
        # driver is pinned by the caller's plan digest. Require the original
        # result digest AND a full recomputation from raw records in review().
        expected["schema"] = "smol-pilot-v2"
        files = {name: runtime["files"][name] for name in V2_FILES}
        driver = "bench_smol_pilot.py"
        files[driver] = plan["runtime"]["files"][driver]
        _require(re.fullmatch("[0-9a-f]{64}", files[driver]), "Missing archived driver hash")
        runtime = {k: v for k, v in runtime.items() if k not in ("numpy", "onnx")}
        runtime["files"] = files
    _require(_same(protocol, expected)
             and _same(end_controller, plan["controller"]) and end_controller["DriverVersion"]
             and end_controller["Name"] and end_controller["PNPDeviceID"]
             and plan["power"]["ac"] == 1 and plan["power"]["scheme"]
             and re.fullmatch("[0-9a-f]{32}", plan["trial_id"])
             and _same(plan["runtime"], runtime), "Pilot plan or environment changed")
    ids = plan["prompt_ids"]
    _require(isinstance(ids, list) and len(ids) == protocol["length"] and ids[0] == 19556
             and all(type(t) is int and 0 <= t < ref.smol.VOCAB for t in ids), "Invalid pinned prompt")


def _profiles(directory, plan):
    p = plan["protocol"]
    if p["purpose"] == "smoke":
        return None
    expected = None
    seen = set()
    for arm in ("A", "C"):
        raw = (directory / f"profile-{arm}.json").read_bytes()
        _require(sha256(raw).hexdigest() == plan["profiles"][arm], "Profile digest changed")
        data = json.loads(raw)
        _require(data["mode"] == p["mode"] and data["ort"] == plan["runtime"]["ort"]
                 and data["steps"] == p["steps"] and data["settings"] == plan["runtime"]["settings"],
                 "Unmatched DirectML profile")
        if arm == "C":
            _require(data["paired"]["control_sha256"] == plan["profiles"]["A"]
                     and data["paired"]["same_bits"] is True
                     and data["paired"]["matched_runs"] == 1+len(ref.LENGTHS)*(1+data["repeats"]),
                     "Wrong native profile for candidate")
        else:
            native = data
        outputs, _, _ = _screen(data, native, seen, False, external_sha256=CANDIDATE if arm == "C" else None)
        if expected is not None and outputs != expected:
            raise Drift("Different outputs between profiled arms")
        expected = outputs
    return expected[p["length"]]


_INVALID = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError)


def _check_outputs(row, plan, reference):
    """Compare every usable prediction, even when another step or a timing is invalid."""
    runs = row.get("runs")
    if not isinstance(runs, list):
        return
    for j, run in enumerate(runs):
        if not isinstance(run, dict) or run.get("prompt_ids") != plan["prompt_ids"]:
            continue
        if not all(type(v) is int for v in run["prompt_ids"]):
            continue
        for field in ("tokens", "logits_sha256"):
            values = run.get(field)
            if not isinstance(values, list):
                continue
            for step, value in enumerate(values[:plan["protocol"]["steps"]]):
                valid = (type(value) is int and 0 <= value < ref.smol.VOCAB if field == "tokens"
                         else isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value))
                if valid and reference.setdefault((field, step), value) != value:
                    raise Drift(f"{field} mismatch at slot {row['index']}, generation {j}, step {step}")


def _records(directory, plan, digest, report):
    """Check bits before applying stop conditions. Never trust an unpaired worker file."""
    reference, records = {}, []
    first_error = None
    try:
        baseline = _profiles(directory, plan)
        if baseline is not None:
            _require(baseline[0] == plan["prompt_ids"], "Profile prompt does not match plan")
            for field, values in zip(("tokens", "logits_sha256"), baseline[1:], strict=True):
                reference.update(((field, step), v) for step, v in enumerate(values))
    except Drift:
        raise
    except _INVALID as exc:
        first_error = exc
    order = (arm for block in plan["protocol"]["order"] for arm in block)
    for index, arm in enumerate(order):
        try:
            receipt = (directory / f"{index:03d}.record.json").read_bytes()
            entry = json.loads(receipt)
            raw = (directory / f"{index:03d}.json").read_bytes()
            _require(entry["arm"] == arm and entry["index"] == index
                     and entry["report_sha256"] == sha256(raw).hexdigest(),
                     "Report hash, arm or slot does not match the predeclared order")
            row = json.loads(raw)
            _provenance(row, entry, plan, digest)
        except _INVALID as exc:
            first_error = first_error or exc
            continue
        records.append((row, entry, sha256(receipt).hexdigest()))
    report["process_count"] = len(records)
    for row, _, _ in records:
        _check_outputs(row, plan, reference)
    if (directory / "worker-stop.json").exists():
        raise ValueError(json.loads((directory / "worker-stop.json").read_bytes())["reason"])
    if (directory / "cpu-stop.json").exists():
        stop = json.loads((directory / "cpu-stop.json").read_bytes())
        raise ValueError(f"No quiet interval before slot {stop['index']}")
    if first_error is not None:
        raise first_error
    return records


def review(directory, digest, *, archived_result=None):
    report = dict(complete=False, decision="inconclusive", optimization_accepted=False,
                  scope="Pilot only. Never combine with a decision series.", plan_sha256=digest)
    try:
        raw = (directory / "plan.json").read_bytes()
        _require(sha256(raw).hexdigest() == digest, "Unexpected plan digest")
        plan = json.loads(raw)
        _validate_plan(plan, plan["controller"], archive=archived_result is not None)
        records = _records(directory, plan, digest, report)
        _require(_same(plan["controller"], json.loads((directory / "controller-end.json").read_bytes())),
                 "Pilot controller changed")
        rows, used, traces = [], set(), set()
        entry_hashes = []
        stamps = set()
        prior = index = 0
        diagnostics = []
        for order in plan["protocol"]["order"]:
            block = {}
            pids = set()
            for arm in order:
                row, entry, receipt_hash = records[index]
                entry_hashes.append(receipt_hash)
                stamp = (entry["pid"], entry.get("worker_created", entry["launched_ns"]))
                if plan["protocol"]["schema"] == "smol-pilot-v3":
                    _require(entry["preflight_end_ns"] > prior, "Stale preflight clock")
                _require(entry["launched_ns"] > prior and stamp not in stamps and entry["pid"] not in pids,
                         "Overlapping or repeated worker")
                stamps.add(stamp)
                pids.add(entry["pid"])
                metrics, _, extra = _metrics(row, entry, plan, digest, used)
                trace = tuple(tuple(r["step_ns"]) for r in row["runs"])
                _require(trace not in traces, "Repeated timing traces")
                traces.add(trace)
                diagnostics.append(dict(index=index, arm=arm, **extra))
                block[arm] = metrics
                prior = entry["exited_ns"]
                index += 1
            rows.append(block)
        _require(len(list(directory.glob("*.record.json"))) == index, "Unexpected process records")
        rebuilt = dict(report, complete=True, same_bits=True, process_count=index, generation_count=len(used),
                       record_sha256=entry_hashes, metrics=rows, diagnostics=diagnostics, **_summary(rows))
        if archived_result is not None:
            original = (directory / "result.json").read_bytes()
            _require(sha256(original).hexdigest() == archived_result
                     and _same(json.loads(original), rebuilt), "Archived result not reproduced")
        return rebuilt
    except Drift as exc:
        report.update(same_bits=False, decision="fail", reason=str(exc))
    except _INVALID as exc:
        report["reason"] = str(exc)
    return report


def run(args):
    _require(args.model and args.external and args.tokenizer, "Supply the model, external directory and tokenizer")
    protocol = _protocol(args.purpose, args.length)
    controller, power = _controller(), _power()
    _require(power["ac"] == 1, "Pilot requires AC power")
    # Read each input once before starting workers, including the original model.
    ref.pin(args.model)
    with external.verified(args.external, CANDIDATE):
        pass
    _, _, prompt = _prompt(args.tokenizer, args.length)
    plan = dict(trial_id=uuid4().hex, protocol=protocol, controller=controller, power=power,
                runtime=_runtime(), prompt_ids=prompt)
    directory = args.directory
    if args.purpose == "pilot":
        _require(args.native_profile and args.external_profile, "Both DirectML profiles are required")
    directory.mkdir()
    if args.purpose == "pilot":
        plan["profiles"] = {}
        for arm, path in (("A", args.native_profile), ("C", args.external_profile)):
            raw = path.read_bytes()
            publish(directory / f"profile-{arm}.json", raw)
            plan["profiles"][arm] = sha256(raw).hexdigest()
        _profiles(directory, plan)
    write_report(directory / "plan.json", plan)
    digest = _hash(directory / "plan.json")
    print(f"plan {digest}", flush=True)
    for i, arm in enumerate(a for order in protocol["order"] for a in order):
        try:
            counts = _quiet()
            boundary = clock()
            ready = _ready(counts)
            if ready:
                entry = _child(args, i, arm, digest)
        except Exception as exc:
            reason = f"Worker stopped at slot {i} ({arm}): {type(exc).__name__}: {exc}"
            write_report(directory / "worker-stop.json", dict(index=i, arm=arm, reason=reason))
            return review(directory, digest)
        if not ready:
            write_report(directory / "cpu-stop.json", dict(index=i, preflight_cpu=counts))
            return review(directory, digest)
        # Reuse the last system snapshot as the exact CPU interval boundary.
        # Back-to-back GetSystemTimes samples can disagree at sub-tick intervals.
        entry.update(preflight_cpu=counts, preflight_end_ns=boundary, cpu_before=counts[-1])
        write_report(directory / f"{i:03d}.record.json", entry)
        print(f"{i+1} {arm} samples={entry['gpu']['valid_samples']} "
              f"max_gap_ms={entry['gpu']['max_gap_ns']/1e6:.2f}", flush=True)
        if not entry["gpu"]["complete"] or entry["power_after"] != power or entry["power_before"] != power:
            break
    write_report(directory / "controller-end.json", _controller())
    return review(directory, digest)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--external", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--native-profile", type=Path)
    p.add_argument("--external-profile", type=Path)
    p.add_argument("--purpose", choices=("smoke", "pilot"), default="smoke")
    p.add_argument("--length", type=int, choices=ref.LENGTHS, default=32)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--review", help="Recompute with a previously recorded plan SHA-256")
    p.add_argument("--archived-result-sha256", help="Only for replaying a pinned v2 result with --review")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--index", type=int, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.archived_result_sha256 is not None and not args.review:
        p.error("--archived-result-sha256 requires --review")
    if args.worker:
        _worker(args)
        return 0
    if args.review:
        result = review(args.directory, args.review, archived_result=args.archived_result_sha256)
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        result = run(args)
        write_report(args.directory / "result.json", result)
        print("result", _hash(args.directory / "result.json"), flush=True)
    if not result["complete"]:
        print(result["reason"], file=sys.stderr)
        return 1 if result["decision"] == "fail" else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
