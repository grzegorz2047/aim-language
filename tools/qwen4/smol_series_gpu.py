"""Supervisor-side PDH evidence for separate timing and memory series.

Enter Sampler before sending start. Leave it on the worker's signal after all
seven requests, while the worker still holds the session and waits for finish.
Only memory opens a counter during inference. Its peak is the maximum sampled
Shared Usage across the window. Shorter spikes can still be missed.
"""

from copy import deepcopy
import json
from time import perf_counter_ns, sleep

from tools.qwen4 import smol_gpu_sample as gpu


INTERVAL = 25
FINAL_LIMIT = 40


def _check_settings(pid, mode):
    gpu._settings(pid, INTERVAL)
    if mode not in ("timing", "memory"):
        raise ValueError("Expected timing or memory GPU mode")


def _timing_report(pid, start, end, samples, errors):
    if (type(start) is not int or type(end) is not int or not 0 < start <= end
            or not isinstance(samples, list)):
        raise ValueError("Invalid post-request PDH window")
    previous = None
    valid = consecutive = gap = 0
    errors = list(errors)
    if len(samples) > FINAL_LIMIT:
        errors.append("Too many post-request PDH reads")
    for i, row in enumerate(samples):
        if consecutive == 2:
            errors.append("Expected stop after first pair of positive PDH reads")
        if (not isinstance(row, dict) or set(row) - {"perf_counter_ns", "bytes", "error"}
                or not {"perf_counter_ns", "bytes"} <= set(row)
                or "error" in row and (not isinstance(row["error"], str) or row["bytes"] is not None)):
            raise ValueError("Malformed post-request GPU sample")
        t, value = row["perf_counter_ns"], row["bytes"]
        if type(t) is not int or not start <= t <= end:
            raise ValueError("Post-request GPU sample outside counter lifetime")
        if previous is not None:
            gap = max(gap, t-previous)
            if t-previous < INTERVAL*1_000_000:
                errors.append("Post-request GPU reads less than 25 ms apart")
        previous = t
        if value is not None and (type(value) is not int or not 0 <= value < 1 << 64):
            raise ValueError(f"Invalid GPU byte count at {i+1}")
        if value:
            valid += 1
            consecutive += 1
        else:
            consecutive = 0
    if consecutive != 2:
        errors.append("Need two consecutive positive post-request GPU reads")
    return dict(mode="timing", complete=not errors, source=gpu._SOURCE, pid=pid, interval_ms=INTERVAL,
                start_ns=start, end_ns=end, samples=samples, valid_samples=valid, max_gap_ns=gap,
                gpu_shared_bytes=samples[-1]["bytes"] if samples else None, errors=errors)


def _after_requests(pid):
    start = perf_counter_ns()
    samples, errors = [], []
    try:
        with gpu._counter(pid) as read:
            for i in range(FINAL_LIMIT):
                if i:
                    sleep(INTERVAL/1000)
                try:
                    row = dict(bytes=read())
                except OSError as exc:
                    row = dict(bytes=None, error=str(exc))
                samples.append(dict(row, perf_counter_ns=perf_counter_ns()))
                if i and samples[-2]["bytes"] and row["bytes"]:
                    break
    except OSError as exc:
        errors.append(f"Post-request PDH counter: {exc}")
    return _timing_report(pid, start, perf_counter_ns(), samples, errors)


class Sampler:
    """One context per live worker. Read result() only after leaving it."""

    def __init__(self, pid, mode):
        _check_settings(pid, mode)
        self._pid = pid
        self._continuous = gpu.SharedGpuSampler(pid, interval_ms=INTERVAL) if mode == "memory" else None
        self._used = False
        self._report = None

    def __enter__(self):
        if self._used:
            raise RuntimeError("Series sampler already used")
        self._used = True
        if self._continuous is not None:
            self._continuous.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._continuous is not None:
            self._continuous.__exit__(exc_type, exc, tb)
        elif exc_type is None:
            self._report = _after_requests(self._pid)

    def result(self):
        if self._continuous is not None:
            return dict(self._continuous.result(), mode="memory")
        if self._report is None:
            raise RuntimeError("No completed post-request sampling window")
        return deepcopy(self._report)


def _coverage(samples, begin, finish, first_token):
    times = [s["perf_counter_ns"] for s in samples if begin <= s["perf_counter_ns"] <= finish]
    positive = [s["perf_counter_ns"] for s in samples if s["bytes"]]
    creation = [t for t in positive if begin <= t <= finish]
    if positive[0] >= first_token:
        raise ValueError("No positive Shared Usage before the first token")
    if not creation:
        raise ValueError("No positive Shared Usage during session creation")
    midpoint = (begin+finish)//2
    peak = max((s for s in samples if s["bytes"]), key=lambda s: s["bytes"])
    return dict(first_positive_ns=positive[0], first_session_positive_ns=creation[0],
                peak_ns=peak["perf_counter_ns"], first_token_ns=first_token,
                session_samples=len(times), session_positive=len(creation),
                samples_by_half=[sum(t <= midpoint for t in times), sum(t > midpoint for t in times)],
                positive_by_half=[sum(t <= midpoint for t in creation), sum(t > midpoint for t in creation)])


def validate(report, pid, mode, worker, *, launched_ns, exited_ns):
    """Recompute the evidence against the worker and supervisor clocks.

    Coverage is derived on review, when both sources are available. If saved
    alongside a memory report it must match on the next review.
    """
    _check_settings(pid, mode)
    if not isinstance(report, dict) or report.get("mode") != mode:
        raise ValueError("Missing or mismatched GPU sampling mode")
    if not isinstance(worker, dict) or type(worker.get("pid", pid)) is not int or worker.get("pid", pid) != pid:
        raise ValueError("Worker PID disagrees with GPU sampling target")
    clocks = [worker.get(k) for k in ("start_ns", "session_start_ns", "session_end_ns", "ttft_ns", "end_ns")]
    if any(type(t) is not int or t <= 0 for t in [launched_ns, *clocks, exited_ns]):
        raise ValueError("Missing or invalid worker, session or process clock")
    start, begin, finish, ttft, end = clocks
    first = start+ttft
    if not launched_ns <= start < begin < finish < first < end <= exited_ns:
        raise ValueError("Worker, session, first token or process clocks out of order")
    if report.get("errors") != []:
        raise ValueError(f"Missing or failed GPU evidence: {report.get('errors')}")
    if mode == "timing":
        checked = _timing_report(pid, report.get("start_ns"), report.get("end_ns"), report.get("samples"), [])
        if not checked["complete"]:
            raise ValueError(", ".join(checked["errors"]))
        if not end <= checked["start_ns"] < checked["end_ns"] <= exited_ns:
            raise ValueError("Timing PDH must run after all requests and before worker exit")
    else:
        data = {k: v for k, v in report.items() if k not in ("mode", "coverage")}
        checked = dict(gpu.validate(data, pid, interval_ms=INTERVAL), mode=mode)
        samples = checked["samples"]
        if not (launched_ns <= samples[0]["perf_counter_ns"] <= checked["start_ns"] <= start
                and end <= checked["end_ns"] <= samples[-1]["perf_counter_ns"] <= exited_ns):
            raise ValueError("Memory PDH must cover all requests within the worker lifetime")
        coverage = _coverage(samples, begin, finish, first)
        if "coverage" in report:
            checked["coverage"] = coverage
    if json.dumps(checked, sort_keys=True, allow_nan=False) != json.dumps(report, sort_keys=True, allow_nan=False):
        raise ValueError("GPU samples, PID, aggregates or coverage disagree with the report")
    if mode == "memory":
        checked["coverage"] = coverage
    return checked
