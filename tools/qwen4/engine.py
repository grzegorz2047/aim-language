"""Windows CPU / llama.cpp fd36a77cf. One context, single stream, no warmup.

with CPU(first_shard, n_ctx=512, threads=4, hook=fun) as c:
    logits, events = c.infer(c.tokens(prompt))
    logits, events = c.infer([int(logits.argmax())], reset=False)

fun(event) runs synchronously *before* each GET_ROWS or MUL_MAT_ID. Return
None to use the file mapping, or dict[int, bytes] with the complete set of
referenced rows or experts in original GGUF quantization. No mapped writes.
The GGML shape and strides have fastest dimension first. Indices are in
logical order with dimension 0 changing fastest, including duplicates.
Callbacks can prevent fusion and change the order of fp operations. To
turn off barriers and callbacks for a complete model use enable=False.
"""
import ctypes as C
from functools import wraps
import os
from pathlib import Path
import threading
import numpy as np
if __package__:
    from .build_engine import library_dir, verify_runtime
else:
    from build_engine import library_dir, verify_runtime

HERE = Path(__file__).resolve().parent
DLLDIR = library_dir()
verify_runtime(DLLDIR)
_search = os.add_dll_directory(str(DLLDIR))
_dll = C.CDLL(str(HERE / "engine.dll"))
_i, _s, _p, _b = C.c_int, C.c_size_t, C.c_void_p, C.c_char_p
_i64p, _sp = C.POINTER(C.c_int64), C.POINTER(C.c_size_t)


class _Event(C.Structure):
    _fields_ = [
        ("op", _b), ("name", _b), ("source", _b),
        ("type_id", _i), ("itemsize", _i),
        ("size", _s), ("stride", _s), ("index_size", _s),
        ("ne", _i64p), ("index_ne", _i64p), ("nb", _sp), ("index_nb", _sp),
        ("indices", _p),
    ]


_obs = C.CFUNCTYPE(_i, C.POINTER(_Event))
_dll.start.argtypes = [_b, _b, _i, _i, _i]
_dll.stop.argtypes = []
_dll.stop.restype = None
_dll.encode.argtypes = [_b, _i, _p, _i]
_dll.piece.argtypes = [_i, _p, _i]
_dll.is_eog.argtypes = [_i]
_dll.run.argtypes = [_p, _i, _obs, _p, _i]
_dll.stage.argtypes = [C.c_int64, _b, _s]
_open = {}  # 0: token of the single open model


def _exclusive(operation):
    """Reject concurrent or reentrant calls even while ctypes releases the GIL."""
    @wraps(operation)
    def guarded(self, *args, **kwargs):
        token = object()
        try:
            # One atomic C call claims ownership. An interrupt right after it is
            # already inside try, so finally can recognize and drop the claim.
            if self._owner.setdefault(0, token) is not token:
                raise RuntimeError("CPU context busy")
            return operation(self, *args, **kwargs)
        finally:
            try:
                self._finish(token)
            except KeyboardInterrupt:
                self._finish(token)
                raise
    return guarded


def _inspect(e, hook, events, dll=_dll):
    if not e.indices or e.itemsize not in (4, 8):
        raise RuntimeError(f"unreadable index tensor for {e.source!r}")
    shape = e.index_ne[:4]
    idx = np.ndarray(tuple(reversed(shape)), dtype=f"i{e.itemsize}",
                     strides=tuple(reversed(e.index_nb[:4])),
                     buffer=(C.c_char * e.index_size).from_address(e.indices))
    indices = idx.ravel().tolist()
    op = e.op.decode()
    ne = e.ne[:4]
    event = dict(op=op, name=e.name.decode("utf8", "replace"),
                 source=e.source.decode("utf8", "replace"), type_id=e.type_id,
                 size=e.size, stride=e.stride, ne=ne, shape=ne, nb=e.nb[:4],
                 index_shape=shape, indices=indices)
    events.append(event)
    if hook is None:
        return
    needed = set(indices)
    rows = hook(event)
    if rows is None:
        return
    if not isinstance(rows, dict) or rows.keys() != needed:
        raise ValueError(f"{e.source!r} requires a dict containing every requested index")
    axis = 1 if op == "GET_ROWS" else 2
    if any(n != 1 for n in ne[axis+1:]) or ne[axis] * e.stride != e.size:
        raise ValueError(f"unsupported row layout {e.source!r} {ne}")
    for i in needed:
        data = rows[i]
        if not isinstance(data, bytes) or len(data) != e.stride or not 0 <= i < ne[axis]:
            raise ValueError(f"bad {e.source!r} index {i} or row, expected {e.stride} bytes")
        rc = dll.stage(i, data, len(data))
        if rc:
            raise RuntimeError(f"cannot stage {e.source!r}[{i}], rc={rc}")


class CPU:
    def __init__(self, path, threads=4, n_ctx=512, hook=None, enable=True):
        if not enable and hook is not None:
            raise ValueError("hook requires enable=True")
        if not 0 < threads <= 128 or not 0 < n_ctx <= 131072:
            raise ValueError((threads, n_ctx))
        self.path = Path(path).resolve(strict=True)
        self.n_ctx, self.threads = int(n_ctx), int(threads)
        self.hook, self.enable = hook, bool(enable)
        self.v = self.used = 0
        self._owner = {}
        self._close_pending = False

    def _finish(self, token):
        """Idempotent. Honor a close requested by __exit__, then drop ownership."""
        while self._owner.get(0) is token:
            if self._close_pending:
                if self.v:
                    self._stop()
                self._close_pending = False
            self._owner.pop(0, None)
            if self._close_pending:  # Requested after the check above.
                self._owner.setdefault(0, token)

    @_exclusive
    def __enter__(self):
        if self.v:
            raise RuntimeError("CPU model already open")
        # Prepare arguments before claiming the process-wide model slot.
        args = (str(DLLDIR).encode(), str(self.path).encode(),
                self.threads, self.n_ctx, int(self.enable))
        v, token = None, object()
        try:
            if _open.setdefault(0, token) is not token:
                raise RuntimeError("CPU model already open")
            v = _dll.start(*args)
            if v <= 0:
                raise RuntimeError(f"llama initialization failed {v}")
            self.v, self.used = v, 0
            return self
        except BaseException:
            if _open.get(0) is token:
                # A signal may arrive after native start succeeded, before v was stored.
                if v is None or v > 0:
                    self._stop()
                else:
                    _open.pop(0, None)
            raise

    def _stop(self):
        try:
            _dll.stop()
        finally:
            self.v = self.used = 0
            _open.pop(0, None)

    @_exclusive
    def close(self):
        if self.v:
            self._stop()

    def __exit__(self, *exc):
        # A worker or callback can still own the model. Never wait for it here.
        token = object()
        try:
            self._close_pending = True
            self._owner.setdefault(0, token)
        finally:
            try:
                self._finish(token)
            except KeyboardInterrupt:
                self._finish(token)
                raise

    def __del__(self):
        # Ctrl+C between __enter__ and the with body skips __exit__.
        if getattr(self, "v", 0):
            self._stop()

    @_exclusive
    def tokens(self, s):
        if not self.v:
            raise RuntimeError("model closed")
        return self._tokens(s)

    def _tokens(self, s):
        data = s.encode("utf8")
        ids = np.empty(max(len(data) + 32, self.n_ctx), "i4")
        n = _dll.encode(data, len(data), ids.ctypes.data, ids.size)
        if n < 0:
            raise ValueError(f"tokenizer returned {n}")
        return ids[:n].copy()

    @_exclusive
    def piece_bytes(self, token):
        if not 0 <= token < self.v:
            raise ValueError(token)
        buf = C.create_string_buffer(1024)
        n = _dll.piece(int(token), buf, len(buf))
        if n < 0:
            buf = C.create_string_buffer(-n)
            n = _dll.piece(int(token), buf, len(buf))
        if n < 0:
            raise ValueError(token)
        return buf.raw[:n]

    def piece(self, token):
        return self.piece_bytes(token).decode("utf8", "replace")

    @_exclusive
    def is_eog(self, token):
        if not 0 <= token < self.v:
            raise ValueError(token)
        return bool(_dll.is_eog(int(token)))

    @_exclusive
    def infer(self, ids, reset=True):
        if not self.v:
            raise RuntimeError("CPU context unavailable")
        ids = self._tokens(ids) if isinstance(ids, str) else np.asarray(ids)
        used = 0 if reset else self.used
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < ids.size <= self.n_ctx - used:
            raise ValueError(f"expected 1..{self.n_ctx - used} token IDs")
        if ids.min() < 0 or ids.max() >= self.v:
            raise ValueError("token ID outside vocabulary")
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        logits = np.empty(self.v, dtype=np.float32)
        events, errors = [], []

        @_obs
        def cb(ptr):
            try:
                _inspect(ptr.contents, self.hook, events)
                return 1
            except BaseException as exc:
                errors.append(exc)
                return 0

        try:
            rc = _dll.run(ids.ctypes.data, ids.size, cb, logits.ctypes.data, int(reset))
            if errors:
                raise errors[0]
            if rc == -5 and self.enable and threading.current_thread() is threading.main_thread():
                # The bridge reports a failed observer as -5. ctypes can swallow
                # Ctrl+C at callback entry before our try can record the exception.
                raise KeyboardInterrupt
            if rc:
                raise RuntimeError(f"llama decode rc={rc}")
            self.used = used + ids.size
            return logits, events
        except BaseException:
            # KV and next_pos may already have advanced. Never reuse this context.
            self._stop()
            raise
