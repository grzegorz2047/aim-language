"""Jednowątkowa baza C oraz wspólny detektor dla próby hybrydowej."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
FLAGS = ["-std=c17", "-O3", "-march=native", "-Wall", "-Wextra", "-shared", "-fPIC"]


class Native:
    limit = 65536

    def __init__(self):
        if not np.little_endian:
            raise ValueError("Skaner C wymaga little endian.")
        self.lib = None
        self.temp = TemporaryDirectory(prefix="aim-lab9-")
        path = Path(self.temp.name) / ("gap.dll" if os.name == "nt" else "gap.so")
        start = perf_counter_ns()
        try:
            subprocess.run(["gcc", *FLAGS, str(HERE / "reference.c"), "-o", str(path)],
                           check=True, timeout=90)
            self.compile_us = (perf_counter_ns()-start)/1000
            start = perf_counter_ns()
            self.lib = ct.CDLL(str(path))
            p, i = ct.c_void_p, ct.c_int
            self.lib.policy.argtypes = [p, ct.c_size_t, p, p, p]
            self.lib.policy.restype = None
            self.lib.spans.argtypes = [p, i, i, i, i, p]
            self.lib.spans.restype = i
            self.avx2 = bool(self.lib.avx2())
            self.load_us = (perf_counter_ns()-start)/1000
        except BaseException:
            self.close()
            raise

    def close(self):
        if os.name == "nt" and self.lib is not None:
            import _ctypes
            _ctypes.FreeLibrary(self.lib._handle)
        self.lib = None
        self.temp.cleanup()

    def runs(self, samples, threshold, floor):
        if (samples.ndim != 2 or samples.shape[1] not in (1, 2) or samples.dtype != np.int16
                or not samples.flags.c_contiguous or not samples.flags.aligned
                or not 1 <= len(samples) <= 1 << 24
                or not 0 <= threshold <= 32767 or not 1 <= floor <= 65535):
            raise ValueError("Niepoprawny blok PCM.")
        out = np.empty((len(samples)//floor+2, 2), np.int32)
        count = self.lib.spans(samples.ctypes.data, *samples.shape, threshold, floor,
                               out.ctypes.data)
        return out[:count]

    def evaluate(self, records):
        n = len(records)
        if (records.shape != (n, 10) or records.dtype != np.uint8
                or not records.flags.c_contiguous or not 1 <= n <= self.limit):
            raise ValueError("Oczekiwano macierzy uint8[B,10].")
        result = np.empty((n, 7), np.uint8), np.empty(n, np.int64), np.empty(n, np.int64)
        self.lib.policy(records.ctypes.data, n, *(r.ctypes.data for r in result))
        return result

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
