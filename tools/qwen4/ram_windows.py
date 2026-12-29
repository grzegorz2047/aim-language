"""Current process memory and independent Windows GPU Process Memory gauges.

Call snapshot once before the baseline to initialize PDH outside measured work.
PDH and process samples are asynchronous. Dedicated/shared, local/nonlocal,
commit and process memory can overlap, especially on UMA. Never add them.
"""

import atexit
import ctypes as c
from functools import lru_cache
import os
import sys
from threading import Lock


_DWORD = c.c_uint32
_HANDLE = c.c_void_p
_PROCESS = ("private_bytes", "peak_pagefile_bytes", "working_set_bytes", "peak_working_set_bytes")
_GAUGES = {
    "gpu_dedicated_bytes": "Dedicated Usage",
    "gpu_shared_bytes": "Shared Usage",
    "gpu_committed_bytes": "Total Committed",
    "gpu_local_bytes": "Local Usage",
    "gpu_nonlocal_bytes": "Non Local Usage",
}
_MORE_DATA = 0x800007D2
_LARGE_NOSCALE = 0x0400 | 0x1000
_LOCK = Lock()


class _Memory(c.Structure):
    # PROCESS_MEMORY_COUNTERS_EX (psapi.h)
    _fields_ = [("cb", _DWORD), ("faults", _DWORD),
                ("PeakWorkingSetSize", c.c_size_t), ("WorkingSetSize", c.c_size_t),
                ("quota", c.c_size_t * 4), ("PagefileUsage", c.c_size_t),
                ("PeakPagefileUsage", c.c_size_t), ("PrivateUsage", c.c_size_t)]


class _Value(c.Structure):
    # PDH_FMT_COUNTERVALUE with its union read as LONGLONG (pdh.h).
    _fields_ = [("status", _DWORD), ("large", c.c_int64)]


class _Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("value", _Value)]


def _function(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


@lru_cache(maxsize=1)
def _kernel():
    dll = c.WinDLL("kernel32", use_last_error=True)
    return (_function(dll, "GetCurrentProcess", _HANDLE),
            _function(dll, "K32GetProcessMemoryInfo", c.c_int, _HANDLE, c.POINTER(_Memory), _DWORD))


def _process():
    current, read = _kernel()
    m = _Memory(cb=c.sizeof(_Memory))
    if not read(current(), c.byref(m), m.cb):
        raise c.WinError(c.get_last_error())
    return dict(private_bytes=m.PrivateUsage, peak_pagefile_bytes=m.PeakPagefileUsage,
                working_set_bytes=m.WorkingSetSize, peak_working_set_bytes=m.PeakWorkingSetSize)


def _check(status):
    if status:
        raise OSError(f"PDH status 0x{status:08x}")


def _own(items, pid):
    """Sum a single gauge across this process's adapter instances only."""
    prefix = f"pid_{pid}_"
    values = {}
    for item in items:
        name = (item.name or "").lower()
        if not name.startswith(prefix):
            continue
        if item.value.status not in (0, 1) or item.value.large < 0 or name in values:
            raise OSError("Invalid or duplicate GPU process instance")
        values[name] = item.value.large
    return sum(values.values()) if values else None


def _gauge(array, counter, pid):
    # PDH reports array size in bytes, including names. Re-query if instances changed.
    for _ in range(3):
        size, count = _DWORD(), _DWORD()
        status = array(counter, _LARGE_NOSCALE, c.byref(size), c.byref(count), None)
        if status != _MORE_DATA:
            _check(status)
            return None
        if not 0 < size.value <= 8 << 20:
            raise OSError("Unexpected PDH buffer size")
        buf = c.create_string_buffer(size.value)
        status = array(counter, _LARGE_NOSCALE, c.byref(size), c.byref(count), buf)
        if status == _MORE_DATA:
            continue
        _check(status)
        if count.value * c.sizeof(_Item) > len(buf):
            raise OSError("Invalid PDH item count")
        return _own((_Item * count.value).from_buffer(buf), pid)
    raise OSError("PDH instance list changed during sampling")


class _Query:
    def __init__(self):
        lib = c.WinDLL("pdh")
        op = _function(lib, "PdhOpenQueryW", _DWORD, c.c_wchar_p, c.c_size_t, c.POINTER(_HANDLE))
        add = _function(lib, "PdhAddEnglishCounterW", _DWORD, _HANDLE, c.c_wchar_p,
                        c.c_size_t, c.POINTER(_HANDLE))
        close = _function(lib, "PdhCloseQuery", _DWORD, _HANDLE)
        self.collect = _function(lib, "PdhCollectQueryData", _DWORD, _HANDLE)
        self.array = _function(lib, "PdhGetFormattedCounterArrayW", _DWORD, _HANDLE, _DWORD,
                               c.POINTER(_DWORD), c.POINTER(_DWORD), c.c_void_p)
        self.handle = _HANDLE()
        _check(op(None, 0, c.byref(self.handle)))
        atexit.register(close, self.handle)
        self.counters = {}
        self.errors = []
        for key, name in _GAUGES.items():
            counter = _HANDLE()
            status = add(self.handle, rf"\GPU Process Memory(*)\{name}", 0, c.byref(counter))
            if status:
                self.errors.append(f"{name}: 0x{status:08x}")
            else:
                self.counters[key] = counter

    def sample(self, pid):
        values = dict.fromkeys(_GAUGES)
        notes = self.errors.copy()
        if self.counters:
            _check(self.collect(self.handle))
        for key, counter in self.counters.items():
            try:
                values[key] = _gauge(self.array, counter, pid)
            except OSError as exc:
                notes.append(f"{_GAUGES[key]}: {exc}")
        if any(values[key] is None for key in self.counters):
            notes.append(f"Missing GPU Process Memory sample for PID {pid}")
        return dict(**values, gpu_source="PDH GPU Process Memory", gpu_note="; ".join(notes) or None)


@lru_cache(maxsize=1)
def _query():
    try:
        return _Query(), None
    except (OSError, AttributeError) as exc:
        return None, str(exc)


def snapshot() -> dict:
    """Return bytes for the calling PID. None indicates unavailable data, never zero."""
    pid = os.getpid()
    result = dict(pid=pid, gpu_source=None, gpu_note=None, **dict.fromkeys(_GAUGES))
    if sys.platform != "win32":
        result.update(dict.fromkeys(_PROCESS))
        result["gpu_note"] = "Windows process and GPU counters unavailable on this platform"
        return result
    with _LOCK:
        query, error = _query()
        if query is None:
            result["gpu_note"] = error
        else:
            try:
                result.update(query.sample(pid))
            except OSError as exc:
                result["gpu_note"] = str(exc)
        result.update(_process())
    return result
