"""Run a locally built, hash-pinned D3D11 projection on the primary adapter."""

import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
import weakref

import numpy as np

from tools.qwen4.smol_bf16 import WIDTH, VOCAB, _ids, _hidden


def _load(library, digest):
    path = Path(library).resolve(strict=True)
    if path.suffix.lower() != ".dll" or path.stat().st_size > 16 << 20 or sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected projection DLL or SHA-256")
    if os.name != "nt":
        raise RuntimeError("D3D11 requires Windows")
    dll = c.CDLL(str(path), winmode=0x800)  # Resolve imported system DLLs in System32.
    def bind(name, result, *params):
        f = getattr(dll, name)
        f.argtypes, f.restype = list(params), result
    ptr = c.c_void_p
    bind("aim_create", ptr, ptr)
    bind("aim_destroy", None, ptr)
    bind("aim_lookup", c.c_int, ptr, ptr, c.c_int, ptr)
    bind("aim_project", c.c_int, ptr, ptr, c.c_int, ptr)
    bind("aim_error", c.c_char_p)
    bind("aim_adapter", c.c_char_p, ptr)
    return dll


def _error(dll):
    return RuntimeError((dll.aim_error() or b"D3D11 head failed").decode("utf8", errors="replace"))


def measure_device(library, digest):
    """Sample a new context and its shaders before any model buffers exist."""
    from tools.qwen4.ram_windows import snapshot
    snapshot()
    before = snapshot()
    dll = _load(library, digest)
    dll.aim_device_only.argtypes = []
    dll.aim_device_only.restype = c.c_void_p
    handle = dll.aim_device_only()
    if not handle:
        raise _error(dll)
    try:
        return dict(device=dll.aim_adapter(handle).decode("utf8"), dll_sha256=digest,
                    start=before, device_only=snapshot())
    finally:
        dll.aim_destroy(handle)


class Head:
    def __init__(self, table, device, library, digest):
        if (device != 0 or not isinstance(table, np.ndarray) or table.dtype != np.uint16
                or table.shape != (WIDTH, VOCAB) or not table.flags.c_contiguous):
            raise ValueError("Expected adapter 0 and a packed SmolLM2 table")
        dll = self.dll = _load(library, digest)
        handle = self.handle = dll.aim_create(table.ctypes.data)
        if not handle:
            raise _error(dll)
        weakref.finalize(self, dll.aim_destroy, handle)
        name = dll.aim_adapter(handle)
        if not name:
            raise _error(dll)
        self.info = dict(device=name.decode("utf8"), platform="Direct3D 11", device_type="GPU",
                         dll_sha256=digest)
        self.calls = dict(lookup=0, project=0)

    def _run(self, fn, x, kind, cols):
        rows = x.shape[1]
        y = np.empty((1, rows, cols), dtype=np.float32)
        if fn(self.handle, x.ctypes.data, rows, y.ctypes.data):
            raise _error(self.dll)
        self.calls[kind] += 1
        return y

    def lookup(self, ids):
        return self._run(self.dll.aim_lookup, _ids(ids), "lookup", WIDTH)

    def project(self, hidden):
        return self._run(self.dll.aim_project, _hidden(hidden), "project", VOCAB)


def self_test(library, digest):
    """Offline driver diagnostic. No reference model or timing measurements."""
    data = measure_device(library, digest)
    table = np.zeros((WIDTH, VOCAB), "u2")
    table[0] = 0x3f80  # 1.0
    table[1, ::2] = 0x3f81  # 1 + 2**-7
    table[1, 1::2] = 0x3f80
    head = Head(table, 0, library, digest)
    if data["device"] != head.info["device"]:
        raise ValueError("Adapter changed during self-test")
    for rows in (255, 256):
        ids = np.arange(VOCAB-rows, VOCAB, dtype="i8")[None, :]
        expected = table[:, -rows:].T.astype("u4") << 16
        if not np.array_equal(head.lookup(ids)[0].view("u4"), expected):
            raise ValueError("Lookup bits changed at the sequence boundary")
    for rows in (257, 600):
        try:
            head.lookup(np.zeros((1, rows), dtype="i8"))
        except ValueError:
            continue
        raise ValueError("Oversized lookup accepted")
    # With one rounding the even columns retain 2**-30. An intermediate
    # rounded product loses it. Five rows also exercise the staging boundary.
    x = np.zeros((1, 5, WIDTH), dtype="f4")
    x[0, :, 0] = -(1 + 2**-7 + 2**-23)
    x[0, :, 1] = 1 + 2**-23
    x[0, 4, 0] = 0
    x[0, 4, 1] = 1
    scores = head.project(x)[0]
    if (not np.all(scores[:4, ::2] == 2**-30) or not np.all(scores[:4, 1::2] == -(2**-7))
            or not np.all(scores[4, ::2] == 1 + 2**-7) or not np.all(scores[4, 1::2] == 1)):
        raise ValueError("FP32 multiply-add or output staging mismatch")
    return dict(**data, passed=True, lookup_rows=[255, 256], refused_rows=[257, 600],
                projection_rows=5, residual=float(scores[0, 0]), optimization_accepted=False)


if __name__ == "__main__":
    import argparse
    from tools.qwen4.atomic import write_report

    parser = argparse.ArgumentParser(description="Check D3D11 lookup and rounding without a model")
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("Choose a new report in an existing directory")
    write_report(args.output, self_test(args.dll, args.sha256))
