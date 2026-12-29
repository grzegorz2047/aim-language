"""Run a locally built, hash-pinned D3D11 projection on the primary adapter."""

import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
import weakref

import numpy as np

from tools.qwen4.smol_bf16 import WIDTH, VOCAB, _ids, _hidden


def load_pinned_dll(library, digest):
    from tools.qwen4.smol_mapped import _read_only_handle
    path = Path(library).resolve(strict=True)
    # Keep Windows' deny-write/deny-delete sharing in force through LoadLibrary.
    with open(path, "rb", opener=_read_only_handle if os.name == "nt" else None) as f:
        if (path.suffix.lower() != ".dll" or os.fstat(f.fileno()).st_size > 16 << 20
                or sha256(f.read()).hexdigest() != digest):
            raise ValueError("Unexpected projection DLL or SHA-256")
        if os.name != "nt":
            raise RuntimeError("D3D11 requires Windows")
        return c.CDLL(str(path), winmode=0x800)  # Resolve imported system DLLs in System32.


def _load(library, digest):
    dll = load_pinned_dll(library, digest)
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


class PrefetchHead(Head):
    """Single-consumer head. A projection may supply only the very next lookup."""

    def __init__(self, table, device, library, digest):
        super().__init__(table, device, library, digest)
        self._combined = self.dll.aim_project_next
        self._combined.argtypes = [c.c_void_p] * 5
        self._combined.restype = c.c_int
        self.info["prefetch"] = True
        self.stats = dict(combined=0, hits=0, misses=0, mismatches=0)
        self.reset_sequence()

    def reset_sequence(self):
        self._next = None

    def lookup(self, ids):
        pending, self._next = self._next, None
        data = _ids(ids)
        if pending is not None and data.size == 1 and int(data[0, 0]) == pending[0]:
            self.calls["lookup"] += 1
            self.stats["hits"] += 1
            return pending[1]
        y = self._run(self.dll.aim_lookup, data, "lookup", WIDTH)
        self.stats["misses"] += 1
        return y

    def project(self, hidden):
        self._next = None
        x = _hidden(hidden)
        if x.shape[1] != 1:
            return self._run(self.dll.aim_project, x, "project", VOCAB)
        scores = np.empty((1, 1, VOCAB), dtype=np.float32)
        vector = np.empty((1, 1, WIDTH), dtype=np.float32)
        token = c.c_int32(-1)
        if self._combined(self.handle, x.ctypes.data, scores.ctypes.data, c.byref(token), vector.ctypes.data):
            raise _error(self.dll)
        self.calls["project"] += 1
        self.stats["combined"] += 1
        # Host selection remains authoritative, including ties.
        if (token.value == int(scores.argmax()) and np.isfinite(scores).all()
                and np.isfinite(vector).all()):
            self._next = token.value, vector
        else:
            self.stats["mismatches"] += 1
        return scores

    def check_greedy(self, runs, steps):
        n = runs * steps
        if (self.calls != dict(lookup=n, project=n)
                or self.stats != dict(combined=n, hits=n-runs, misses=runs, mismatches=0)):
            raise ValueError("Incomplete or inconsistent D3D11 prefetch")


def self_test(library, digest, *, prefetch=False):
    """Offline driver diagnostic. No reference model or timing measurements."""
    data = measure_device(library, digest)
    # Fill every upload tile. Three shifts encode all token bits across rows,
    # including bits above 8. Values are exact multiples of 2**-11 in [1/16, 1).
    table = np.empty((WIDTH, VOCAB), "u2")
    col = np.arange(VOCAB, dtype="u2")
    parts = (col, col >> 4, col >> 9)
    for k, row in enumerate(table):
        row[:] = 0x3d80 + ((parts[k % 3] + 37*k) & 511)
    table[0] = 0x3f80  # 1.0
    table[1, ::2] = 0x3f81  # 1 + 2**-7
    table[1, 1::2] = 0x3f80
    table[5] = table[1, ::-1]  # Reverse which half of a packed pair needs FMA.
    if prefetch:
        # Distinguish the last odd/even columns from the first two.
        table[2, -2:] = [0x4000, 0x4040]
        table[3, -2] = 0x4080
        # Lane zero sees 256 before the reduction brings in 255.
        table[4, 255:257] = 0x4080
    head = (PrefetchHead if prefetch else Head)(table, 0, library, digest)
    if data["device"] != head.info["device"]:
        raise ValueError("Adapter changed during self-test")
    scatter = [i for i in (0, 1, 255, 256, 511, 4096, 24576, 32768) if i < VOCAB]
    gathered = head.lookup(np.array([scatter], dtype="i8"))
    if not np.array_equal(gathered[0].view("u4"), table[:, scatter].T.astype("u4") << 16):
        raise ValueError("Lookup bits changed for scattered token IDs")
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
    # An intermediate rounded product loses 2**-30. Exercise both parities,
    # the complete reduction and the last K after the staging boundary.
    x = np.zeros((1, 5, WIDTH), dtype="f4")
    x[0, :2, 0] = -(1 + 2**-7 + 2**-23)
    x[0, 0, 1] = x[0, 1, 5] = 1 + 2**-23
    x[0, 2, :] = 1
    x[0, 3, 1] = x[0, 4, -1] = 1
    expected = np.zeros((5, VOCAB), "f4")
    expected[0, ::2], expected[0, 1::2] = 2**-30, -(2**-7)
    expected[1] = expected[0, ::-1]
    # All partial sums are exact in FP32. Even 576 * 4 * 2**11 fits in 24 bits.
    for row in table:
        expected[2] += (row.astype("u4") << 16).view("f4")
    expected[3:] = (table[[1, -1]].astype("u4") << 16).view("f4")
    scores = head.project(x)[0]
    if scores.dtype != np.float32 or not np.array_equal(scores.view("u4"), expected.view("u4")):
        raise ValueError("FP32 multiply-add or output staging mismatch")
    if prefetch:
        control = np.zeros((1, 1, WIDTH), "f4")
        for col, sign, expected in ((0, 1, 0), (1, -1, 1), (2, 1, VOCAB-1),
                                    (3, 1, VOCAB-2), (4, 1, 255)):
            control.fill(0)
            control[0, 0, col] = sign
            logits = head.project(control)
            if int(logits.argmax()) != expected:
                raise ValueError("Invalid projection on tie or high token ID")
            # A signed one-hot input selects an entire row, including all
            # the nonwinning logits of the single-token shader.
            words = table[col].astype("u4") << 16
            if sign < 0:
                words |= np.uint32(0x80000000)
            if logits.dtype != np.float32 or not np.array_equal(logits[0, 0].view("u4"), words):
                raise ValueError("Unexpected prefetched logit bits")
            hit = head.lookup(np.array([[expected]], dtype="i8"))
            if not np.array_equal(hit[0, 0].view("u4"), table[:, expected].astype("u4") << 16):
                raise ValueError("Invalid prefetched embedding")
        if head.stats != dict(combined=5, hits=5, misses=3, mismatches=0):
            raise ValueError("Invalid shader top-1 or lookup count")
        data["prefetch"] = head.stats
    return dict(**data, passed=True, lookup_ids=scatter, lookup_rows=[255, 256], refused_rows=[257, 600],
                projection_rows=5, reduction_width=WIDTH, residual=float(scores[0, 0]),
                odd_residual=float(scores[1, 1]), optimization_accepted=False)


if __name__ == "__main__":
    import argparse
    from tools.qwen4.atomic import write_report

    parser = argparse.ArgumentParser(description="Check D3D11 lookup and rounding without a model")
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefetch", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("Choose a new report in an existing directory")
    write_report(args.output, self_test(args.dll, args.sha256, prefetch=args.prefetch))
