"""Budowa i wiązanie porównywanych jąder, wyłącznie w katalogu tymczasowym."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
from examples.lab10.lower import parameters, specialized
from examples.lab10.strokes import HERE, F


FLAGS = ["-std=c17", "-O3", "-march=native", "-Wall", "-Wextra", "-shared", "-fPIC"]


def timed(call):
    start = perf_counter_ns()
    result = call()
    return result, round((perf_counter_ns()-start)/1000,3)


class Library:
    def __init__(self, path, generated, extra):
        self.lib = None
        self.cost = {}
        self.methods = []
        self.generated = generated
        name = "lower" if generated else "reference"
        dst = path / (name+(".dll" if os.name=="nt" else ".so"))
        flags = list(FLAGS)
        if extra and not generated:
            flags.append("-DAIM_SINGLE")
        if generated:
            text,self.cost["source_us"] = timed(specialized)
            self.cost["source_bytes"] = (path/"generated.h").write_bytes(text.encode("ascii"))
            flags.extend(["-DAIM_LOWER", "-I", str(path)])
        cmd = ["gcc", *flags, str(HERE/"reference.c"), "-o", str(dst)]
        _,self.cost["compiler_us"] = timed(lambda: subprocess.run(cmd, check=True, timeout=100))
        self.cost["library_bytes"] = dst.stat().st_size
        self.lib,self.cost["load_us"] = timed(lambda: ct.CDLL(str(dst)))
        try:
            self.lib.implementation.restype = ct.c_char_p
            self.isa = self.lib.implementation().decode("ascii")
            self.lib.net_size.restype = ct.c_size_t
            self.network = ct.create_string_buffer(self.lib.net_size())
            self.cost["packed_bytes"] = len(self.network)
            self.lib.setup.argtypes = [ct.c_void_p]*3
            self.lib.setup.restype = None
            (w,b),self.cost["read_us"] = timed(parameters)
            _,self.cost["pack_us"] = timed(
                lambda: self.lib.setup(self.network,w.ctypes.data,b.ctypes.data))
            names = ("lowered","lowered2","lowered4") if generated else ("direct","sparse","tiled","compact","compact8")
            if extra and not generated:
                names += ("single","wide")
            for name in names:
                if hasattr(self.lib,name):
                    fn = getattr(self.lib,name)
                    fn.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_size_t]+[ct.c_void_p]*3
                    fn.restype = None
                    self.methods.append(name)
        except BaseException:
            self.close()
            raise

    def bind(self, method, batch, outputs):
        n = len(batch)
        if (self.lib is None or method not in self.methods or not 1<=n<=16480 or
                batch.shape!=(n,F) or batch.dtype!=np.uint8 or not batch.flags.c_contiguous):
            raise ValueError("Wymagany spójny bufor uint8[B,256] i dostępna metoda.")
        for arr,(shape,kind) in zip(outputs,[((n,1),np.uint8),((n,),np.int64),((n,),np.int64)],strict=True):
            if (arr.shape!=shape or arr.dtype!=kind or not arr.flags.c_contiguous
                    or not arr.flags.writeable or not arr.flags.aligned):
                raise ValueError("Niezgodny bufor wyjściowy.")
        if any(np.shares_memory(a,b) for i,a in enumerate((batch,*outputs)) for b in outputs[i:]):
            raise ValueError("Bufory nie mogą się nakładać.")
        fn = getattr(self.lib,method)
        args = (self.network,batch.ctypes.data,n,*(out.ctypes.data for out in outputs))
        def execute(_keep=batch):
            if self.lib is None:
                raise RuntimeError("Biblioteka została zamknięta.")
            fn(*args)
            return outputs
        return execute

    def close(self):
        if self.lib and os.name=="nt":
            import _ctypes
            _ctypes.FreeLibrary(self.lib._handle)
        self.lib = None


class Native:
    def __init__(self, extra=True):
        self.temp = TemporaryDirectory(prefix="aim-rysik-")
        self.modules = []
        self.methods = {}
        try:
            for generated in (False,True):
                module = Library(Path(self.temp.name), generated,extra)
                self.modules.append(module)
                self.methods.update({name:module for name in module.methods})
                if module.isa=="C17":
                    break
        except BaseException:
            self.close()
            raise

    def bind(self, method, batch, outputs):
        return self.methods[method].bind(method,batch,outputs)

    def close(self):
        for module in self.modules:
            module.close()
        self.temp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
