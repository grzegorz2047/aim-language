"""Sample one live child's shared GPU usage from its Windows supervisor.

Enter before releasing the child and leave while its session is still alive.
The peak is the maximum of PDH observations across this PID's adapters.
Shorter spikes can be missed. Never add this gauge to process memory on UMA.
"""

from contextlib import contextmanager
import ctypes as c
from threading import Event, Thread
from time import perf_counter_ns

from tools.qwen4 import ram_windows as ram


_SOURCE = "PDH GPU Process Memory / Shared Usage (sampled)"


def _settings(pid, interval_ms):
    if type(pid) is not int or not 1 <= pid <= 0xffffffff:
        raise ValueError("Invalid process ID")
    if type(interval_ms) is not int or not 1 <= interval_ms <= 1000:
        raise ValueError("Expected an integer sampling interval of 1..1000 ms")


@contextmanager
def _counter(pid):
    """Keep a single wildcard query on the sampling thread for this window."""
    lib = c.WinDLL("pdh")
    dword, handle, fn = ram._DWORD, ram._HANDLE, ram._function
    pointer = c.POINTER
    op = fn(lib, "PdhOpenQueryW", dword, c.c_wchar_p, c.c_size_t, pointer(handle))
    add = fn(lib, "PdhAddEnglishCounterW", dword, handle, c.c_wchar_p, c.c_size_t, pointer(handle))
    collect = fn(lib, "PdhCollectQueryData", dword, handle)
    array = fn(lib, "PdhGetFormattedCounterArrayW", dword, handle, dword,
               pointer(dword), pointer(dword), c.c_void_p)
    close = fn(lib, "PdhCloseQuery", dword, handle)
    query, counter = handle(), handle()
    ram._check(op(None, 0, c.byref(query)))
    try:
        ram._check(add(query, r"\GPU Process Memory(*)\Shared Usage", 0, c.byref(counter)))

        def read():
            ram._check(collect(query))
            return ram._gauge(array, counter, pid)

        yield read
    finally:
        ram._check(close(query))


def _report(pid, interval_ms, start_ns, end_ns, samples, errors):
    """Include both boundary observations in the same time and memory series."""
    if (type(start_ns) is not int or type(end_ns) is not int or not 0 <= start_ns <= end_ns
            or not isinstance(samples, list)):
        raise ValueError("Invalid GPU sampling window")
    valid = positive = gap = 0
    peak = last = previous = None
    lost = False
    errors = list(errors)
    for row in samples:
        if not isinstance(row, dict) or set(row) != {"perf_counter_ns", "bytes"}:
            raise ValueError("Invalid GPU sample")
        t, last = row["perf_counter_ns"], row["bytes"]
        if type(t) is not int or t < 0 or previous is not None and t <= previous:
            raise ValueError("Nonmonotonic GPU sample clock")
        if previous is not None:
            gap = max(gap, t - previous)
        previous = t
        if last is not None:
            if type(last) is not int or not 0 <= last < 1 << 64:
                raise ValueError("Invalid GPU byte count")
            valid += 1
            peak = max(peak or 0, last)
        if last:
            positive += 1
        elif positive:
            lost = True
    limit = 3 * interval_ms * 1_000_000
    if not samples or samples[0]["perf_counter_ns"] > start_ns or previous < end_ns:
        errors.append("Samples do not bracket the measurement window")
    if gap > limit:
        errors.append("GPU sample gap exceeds three intervals")
    if positive < 2:
        errors.append("Need at least two positive GPU samples")
    if lost:
        errors.append("GPU usage disappeared after a positive sample")
    if not last:
        errors.append("No positive final GPU sample")
    return dict(complete=not errors, source=_SOURCE, pid=pid, interval_ms=interval_ms,
                start_ns=start_ns, end_ns=end_ns, max_gap_ns=gap, gap_limit_ns=limit,
                valid_samples=valid, gpu_shared_bytes=last, peak_gpu_shared_bytes=peak,
                samples=samples, errors=errors)


def validate(report, pid, interval_ms=25):
    """Recompute every aggregate. Reject incomplete or inconsistent evidence."""
    _settings(pid, interval_ms)
    if not isinstance(report, dict) or report.get("errors") != []:
        raise ValueError("Missing or failed GPU sampling report")
    expected = _report(pid, interval_ms, report.get("start_ns"), report.get("end_ns"),
                       report.get("samples"), [])
    if not expected["complete"]:
        raise ValueError(", ".join(expected["errors"]))
    if report != expected or any(type(report[k]) is not type(v) for k, v in expected.items()):
        raise ValueError("GPU report disagrees with samples, PID or interval")
    return expected


class SharedGpuSampler:
    """One-use supervisor context with an initial read and a final read on exit."""

    def __init__(self, pid, interval_ms=25):
        _settings(pid, interval_ms)
        self._pid = pid
        self._interval = interval_ms
        self._samples = []
        self._errors = []
        self._ready = Event()
        self._stop = Event()
        self._thread = None
        self._end = None

    def _sample(self, read):
        try:
            value = read()
        except OSError as exc:
            value = None
            self._errors.append(f"Sample {len(self._samples)}: {exc}")
        self._samples.append(dict(perf_counter_ns=perf_counter_ns(), bytes=value))

    def _run(self):
        try:
            with _counter(self._pid) as read:
                self._sample(read)
                self._ready.set()
                period = self._interval * 1_000_000
                due = self._samples[-1]["perf_counter_ns"] + period
                while not self._stop.wait(max(0, due - perf_counter_ns()) / 1e9):
                    self._sample(read)
                    due += period
                    now = self._samples[-1]["perf_counter_ns"]
                    if due <= now:  # Skip missed ticks instead of reporting catch-up bursts.
                        due = now + period
                self._sample(read)
        except Exception as exc:
            self._errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            self._ready.set()

    def __enter__(self):
        if self._thread is not None:
            raise RuntimeError("Sampler already used")
        self._thread = Thread(target=self._run, name="PDH shared GPU", daemon=True)
        self._thread.start()
        try:
            if not self._ready.wait(10):
                raise TimeoutError("GPU counter initialization timed out")
            self._start = perf_counter_ns()
            return self
        except BaseException:
            self._stop.set()
            self._thread.join(10)
            raise

    def __exit__(self, exc_type, exc, tb):
        end = perf_counter_ns()
        self._stop.set()
        self._thread.join(10)
        if self._thread.is_alive():
            if exc_type is None:
                raise TimeoutError("GPU sampling did not stop")
            return
        if exc_type is not None:
            self._errors.append("Measurement aborted")
        self._end = end

    def result(self):
        if self._end is None:
            raise RuntimeError("Read samples after leaving the context")
        return _report(self._pid, self._interval, self._start, self._end,
                       [dict(s) for s in self._samples], self._errors)
