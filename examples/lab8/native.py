"""Budowa lokalnego modułu C. Funkcja pack przygotowuje rekordy dla AIM."""
import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np


HERE = Path(__file__).resolve().parent
FLAGS = ["-std=c17", "-O3", "-march=native", "-Wall", "-Wextra", "-shared", "-fPIC"]


def require(array, shape, dtype):
    if (not isinstance(array, np.ndarray) or array.shape != shape or array.dtype != dtype
            or not array.flags.c_contiguous):
        raise ValueError(f"Wymagany spójny bufor {shape} typu {np.dtype(dtype)}.")


def weights(raw):
    from safetensors.numpy import load

    tensors = load(raw)
    result = []
    for key, shape, bound in (("0.weight", (24, 128), 8), ("0.bias", (24,), 8192),
                              ("1.weight", (2, 24), 8), ("1.bias", (2,), 131072)):
        v = tensors["layers." + key]
        require(v, shape, np.float32)
        if not np.all(np.abs(v) <= bound) or not np.array_equal(v, np.rint(v)):
            raise ValueError("Wariant C wymaga wag całkowitych w określonych granicach.")
        result.append(v.astype(np.int32))
    return result


def validate(photos, pairs):
    require(photos, (len(photos), 256), np.uint8)
    require(pairs, (len(pairs), 2), np.uint32)
    if pairs.size and int(pairs.max()) >= len(photos):
        raise ValueError("Indeks zdjęcia poza zakresem.")


class Native:
    """Biblioteka istnieje w katalogu tymczasowym do zamknięcia tego obiektu."""
    def __init__(self):
        if not shutil.which("gcc"):
            raise ValueError("Wariant natywny wymaga GCC. Uruchom program z --engine numpy.")
        self.lib = None
        self.network = None
        self.temp = TemporaryDirectory(prefix="aim-dublety-")
        path = Path(self.temp.name) / ("pairs.dll" if os.name == "nt" else "pairs.so")
        try:
            start = perf_counter_ns()
            build = subprocess.run(["gcc", *FLAGS, str(HERE / "reference.c"), "-o", str(path)],
                                   capture_output=True, timeout=90)
            if build.returncode:
                raise ValueError("Nie udało się zbudować C. " +
                                 build.stderr.decode("utf-8", "replace")[:400])
            self.compile_us = (perf_counter_ns()-start)/1000
            start = perf_counter_ns()
            self.lib = ct.CDLL(str(path))
            p, n = ct.c_void_p, ct.c_size_t
            self.lib.net_bytes.restype = n
            self.lib.implementation.restype = ct.c_char_p
            for name, signature in (("init", [p]*5), ("pack", [p, p, n, p]),
                                    ("classic", [p, p, n, p, p, p]),
                                    ("optimized", [p, p, n, p, p, p]),
                                    ("fused", [p, p, p, n, p, p, p])):
                fn = getattr(self.lib, name)
                fn.argtypes = signature
                fn.restype = None
            self.implementation = self.lib.implementation().decode("ascii")
            self.load_us = (perf_counter_ns()-start)/1000
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.lib is not None and os.name == "nt":
            import _ctypes
            _ctypes.FreeLibrary(self.lib._handle)
        self.lib = None
        self.temp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def prepare(self, raw):
        layers = weights(raw)
        self.network = np.empty(self.lib.net_bytes(), np.uint8)
        self.lib.init(self.network.ctypes.data, *(v.ctypes.data for v in layers))
        return layers

    def pack(self, photos, pairs):
        validate(photos, pairs)
        out = np.empty((len(pairs), 128), np.uint8)
        self.lib.pack(photos.ctypes.data, pairs.ctypes.data, len(pairs), out.ctypes.data)
        return out

    def bind(self, method, data, outputs, pairs=None):
        """Porównanie C. Sprawdź bufory przed pomiarem, utrzymuj je do końca wywołań."""
        if self.network is None or method not in ("classic", "optimized", "fused"):
            raise ValueError("Najpierw przygotuj wagi i wskaż metodę C.")
        if method == "fused":
            validate(data, pairs)
            n = len(pairs)
            args = [data.ctypes.data, pairs.ctypes.data, n]
        else:
            n = len(data)
            require(data, (n, 128), np.uint8)
            args = [data.ctypes.data, n]
        for arr, shape, dtype in zip(outputs, [(n, 1), (n,), (n,)],
                                     [np.uint8, np.int64, np.int64], strict=True):
            require(arr, shape, dtype)
            if not arr.flags.writeable:
                raise ValueError("Wyjście C wymaga bufora z prawem zapisu.")
        fn = getattr(self.lib, method)
        args.extend(arr.ctypes.data for arr in outputs)
        args = (self.network.ctypes.data, *args)
        def run(owners=(self.network, data, outputs, pairs)):
            if self.lib is None:
                raise ValueError("Biblioteka jest zamknięta.")
            fn(*args)
        return run
