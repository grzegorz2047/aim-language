"""Supervise one Windows benchmark process, including a possible venv launcher.

The worker prints pid, ppid and process_created(pid) before waiting for start.
The supervisor calls verify_worker before releasing it. Both timestamps are
absolute Windows FILETIME ticks, separate from the benchmark's monotonic clock.
"""

from contextlib import contextmanager, ExitStack
import ctypes as c
from functools import lru_cache
import math
import os
import subprocess
from threading import Event, Timer


_HANDLE = c.c_void_p
_DWORD = c.c_uint32
_SIZE = c.c_size_t
_CREATE_SUSPENDED = 0x4
_KILL_ON_JOB_CLOSE = 0x2000
_QUERY = 0x1000 | 0x100000  # PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE


class _Limits(c.Structure):
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, including basic limits and IO_COUNTERS.
    _fields_ = [("times", c.c_int64 * 2), ("flags", _DWORD), ("working_set", _SIZE * 2),
                ("active", _DWORD), ("affinity", _SIZE), ("priority", _DWORD), ("scheduling", _DWORD),
                ("io", c.c_uint64 * 6), ("memory", _SIZE * 4)]


class _Thread(c.Structure):
    _fields_ = [("size", _DWORD), ("usage", _DWORD), ("tid", _DWORD), ("pid", _DWORD),
                ("base", c.c_int32), ("delta", c.c_int32), ("flags", _DWORD)]


@lru_cache(maxsize=1)
def _kernel():
    if os.name != "nt":
        raise OSError("Windows process supervision required")
    k = c.WinDLL("kernel32", use_last_error=True)
    h, d, b = _HANDLE, _DWORD, c.c_int

    def bind(name, result, *args):
        f = getattr(k, name)
        f.restype, f.argtypes = result, args

    bind("CreateJobObjectW", h, h, c.c_wchar_p)
    bind("SetInformationJobObject", b, h, b, c.POINTER(_Limits), d)
    bind("AssignProcessToJobObject", b, h, h)
    bind("IsProcessInJob", b, h, h, c.POINTER(b))
    bind("TerminateJobObject", b, h, d)
    bind("OpenProcess", h, d, b, d)
    bind("GetProcessTimes", b, h, *([c.POINTER(c.c_uint64)] * 4))
    bind("WaitForSingleObject", d, h, d)
    bind("CreateToolhelp32Snapshot", h, d, d)
    bind("Thread32First", b, h, c.POINTER(_Thread))
    bind("Thread32Next", b, h, c.POINTER(_Thread))
    bind("OpenThread", h, d, b, d)
    bind("GetProcessIdOfThread", d, h)
    bind("ResumeThread", d, h)
    bind("CloseHandle", b, h)
    return k


def _check(ok):
    if not ok:
        raise c.WinError(c.get_last_error())


@contextmanager
def _owned(handle):
    _check(handle and handle != _HANDLE(-1).value)
    try:
        yield handle
    finally:
        _check(_kernel().CloseHandle(handle))


def _pid(value):
    if type(value) is not int or not 0 < value <= 0xffffffff:
        raise ValueError("Invalid process ID")
    return value


def _created(handle):
    fields = [c.c_uint64() for _ in range(4)]
    k = _kernel()
    _check(k.GetProcessTimes(handle, *(c.byref(x) for x in fields)))
    if not fields[0].value or k.WaitForSingleObject(handle, 0) != 258:  # WAIT_TIMEOUT
        raise ValueError("Worker is no longer active")
    return fields[0].value


def process_created(pid):
    """Return a live process's creation FILETIME as an integer in 100 ns units."""
    pid = _pid(pid)
    with _owned(_kernel().OpenProcess(_QUERY, False, pid)) as handle:
        return _created(handle)


def _member(job, handle):
    result = c.c_int()
    _check(_kernel().IsProcessInJob(handle, job, c.byref(result)))
    if not result.value:
        raise ValueError("Process is outside the supervisor's job")


def verify_worker(child, pid, ppid, created):
    """Check the ready message and retain the actual interpreter's process handle."""
    _pid(pid)
    _pid(ppid)
    if (type(created) is not int or created <= 0 or pid == ppid
            or ppid != (os.getpid() if pid == child.pid else child.pid)
            or child._aim_job is None or child.poll() is not None):
        raise ValueError("Unexpected worker identity or parent")
    handle = child._aim_handles.enter_context(_owned(_kernel().OpenProcess(_QUERY, False, pid)))
    _member(child._aim_job, handle)
    if _created(handle) != created or pid == child.pid and created != child.launcher_created:
        raise ValueError("Worker creation FILETIME changed")
    return created


def _resume(pid):
    # Popen closes the primary thread handle. Only resume the unique thread
    # of this still-suspended launcher, after checking ownership again.
    k = _kernel()
    tids = []
    with _owned(k.CreateToolhelp32Snapshot(4, 0)) as snapshot:  # TH32CS_SNAPTHREAD
        row = _Thread(size=c.sizeof(_Thread))
        _check(k.Thread32First(snapshot, c.byref(row)))
        while True:
            if row.pid == pid:
                tids.append(row.tid)
            row.size = c.sizeof(row)
            if not k.Thread32Next(snapshot, c.byref(row)):
                _check(c.get_last_error() == 18)  # ERROR_NO_MORE_FILES
                break
    if len(tids) != 1:
        raise OSError("Cannot identify the suspended launcher's primary thread")
    with _owned(k.OpenThread(0x0800 | 0x0002, False, tids[0])) as thread:
        if k.GetProcessIdOfThread(thread) != pid or k.ResumeThread(thread) != 1:
            raise OSError("Cannot safely resume the assigned launcher")


@contextmanager
def supervised(cmd, err, timeout=120):
    """Yield a pipe-connected Popen. The deadline covers its entire process tree."""
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 86400:
        raise ValueError("Invalid worker timeout")
    k = _kernel()
    with _owned(k.CreateJobObjectW(None, None)) as job:
        limits = _Limits(flags=_KILL_ON_JOB_CLOSE)
        _check(k.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)))
        expired = Event()

        def terminate():
            expired.set()
            # The launcher may already have exited while a descendant holds stdout.
            _check(k.TerminateJobObject(job, 1))

        timer = Timer(timeout, terminate)
        timer.daemon = True
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                              text=True, shell=False, creationflags=subprocess.CREATE_NO_WINDOW |
                              _CREATE_SUSPENDED) as child, ExitStack() as handles:
            try:
                # PROCESS_SET_QUOTA and PROCESS_TERMINATE are required for assignment.
                launcher = handles.enter_context(_owned(k.OpenProcess(_QUERY | 0x101, False, child.pid)))
                _check(k.AssignProcessToJobObject(job, launcher))
                _member(job, launcher)
                child.launcher_created = _created(launcher)
                child._aim_handles, child._aim_job = handles, job
                timer.start()
                _resume(child.pid)
                yield child
            finally:
                timer.cancel()
                if timer.ident is not None:
                    timer.join()
                child._aim_job = None
                # Also handles failure before assignment, when the job is empty.
                if child.poll() is None:
                    child.kill()
                if expired.is_set():
                    raise TimeoutError("Worker process tree exceeded the deadline")
