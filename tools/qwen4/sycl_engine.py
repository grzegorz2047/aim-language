"""One-owner, eagerly checked SmolLM2 decoder on the tested SYCL device.

The DLL owns device buffers and lends one host buffer per upload callback.
Calls are synchronous. Each prompt starts from empty KV, even in a batch of
user prompts. A full audit uses separate, bounded host-side row buffers.
"""
from contextlib import ExitStack
import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
import struct
import sys

import numpy as np


DEVICE = "Intel(R) Arc(TM) 130V GPU (8GB) / 1.15.38308"
VOCAB = 49152
CAPACITY = 256
_READ = c.CFUNCTYPE(None, c.c_uint32, c.c_void_p, c.c_size_t, c.POINTER(c.c_uint32))


def batch(n):
    if type(n) is not int or not 1 <= n <= CAPACITY:
        raise ValueError("Expected 1..256 prompt tokens")
    return 8 if n <= 32 else 16


def down(n):
    """Reduction chains for the whole prompt. Each decode step uses one."""
    batch(n)
    if n == 1 or n > 32:
        return 1
    if n <= 4:
        return 16
    return 8 if n <= 16 else 2


def _read_only(path, flags):
    """Open with FILE_SHARE_READ only. Keep the handle across validation and use."""
    from ctypes import wintypes as w
    import msvcrt

    kernel = c.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, c.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
    create.restype = w.HANDLE
    handle = create(path, 0x80000000, 1, None, 3, 0x80, None)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        kernel.CloseHandle(w.HANDLE(handle))
        raise


def _bind(dll):
    def bind(name, result, *params):
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = list(params), result

    ptr, size, u32 = c.c_void_p, c.c_size_t, c.c_uint32
    bind("smol_error", c.c_char_p)
    bind("smol_create", ptr)
    bind("smol_device", c.c_char_p, ptr)
    bind("smol_destroy", None, ptr)
    bind("block_upload_stream49", c.c_int, ptr, _READ, c.POINTER(size), size, ptr, size)
    bind("unified_create_stream49", ptr, ptr, _READ, ptr, size)
    bind("unified_destroy", None, ptr)
    bind("project_configure", c.c_int, ptr, u32, u32)
    bind("batch_configure", c.c_int, ptr, u32)
    bind("batch_prompt", c.c_int, ptr, ptr, size, u32, ptr, size, ptr, size)
    bind("prompt_step", c.c_int, ptr, u32, ptr, size, u32)
    bind("prompt_row", c.c_int, ptr, size, ptr, size)
    bind("kv_start", c.c_int, ptr, ptr, size)
    bind("kv_read_layer", c.c_int, ptr, size, ptr, size)


class _Upload:
    """Fill C++ scratch space in order and recheck the full hash before success."""

    def __init__(self, file, prefix, digest, sizes):
        self.file = file
        self.whole = sha256(prefix)
        self.digest = digest
        self.sizes = sizes
        self.position = 0
        self.failure = None

    def __call__(self, index, dst, size, ok):
        # Exceptions escaping a ctypes callback would be silently ignored.
        ok[0] = 0
        try:
            if self.failure is not None or not dst or index != self.position or index >= len(self.sizes):
                raise ValueError("Out-of-order or repeated SYCL upload")
            if size != self.sizes[index] or not size:
                raise ValueError("Incorrect SYCL upload length")
            with memoryview((c.c_ubyte * size).from_address(dst)) as buf:
                if self.file.readinto(buf) != size:
                    raise ValueError("Truncated SYCL weights")
                self.whole.update(buf)
            if index + 1 == len(self.sizes):
                if self.file.read(1) or self.whole.hexdigest() != self.digest:
                    raise ValueError("SYCL weights changed during upload")
            self.position += 1
            ok[0] = 1
        except BaseException as exc:
            self.failure = exc.with_traceback(None)

    def check(self, dll, result):
        if self.failure is not None:
            raise self.failure
        _check(dll, result)
        if self.position != len(self.sizes):
            raise ValueError("Incomplete SYCL upload")


def _check(dll, result):
    if not result:
        raise RuntimeError((dll.smol_error() or b"Unknown SYCL error").decode("utf8", errors="replace"))


def _upload(stack, dll, handle, extra, tiles):
    from tools.qwen4.sycl_prepare import EXTRA, TABLE_OFFSET, TABLE_SIZE, TILES

    # Both GPU consumers share the packed A table. Only the prefix lives in
    # Python. Stream the table directly into the reusable bridge buffer.
    count = 30 * 3 * 576
    prefix = extra.read(TABLE_OFFSET)
    scales = np.frombuffer(prefix, "<f4", count)
    rope = np.frombuffer(prefix, "<f4", 257 * 64, offset=scales.nbytes)
    chunk = 1 << 20
    table = _Upload(extra, prefix, EXTRA,
                    [min(chunk, TABLE_SIZE - i) for i in range(0, TABLE_SIZE, chunk)])

    # AIMPRJ1 is hash-pinned before reading its fixed 210-entry index.
    record = struct.Struct("<IIQQ32s")
    start = struct.calcsize("<8sII32s32s")
    header = tiles.read((start + 210 * record.size + 127) & -128)
    lengths = [record.unpack_from(header, start + i * record.size)[3] for i in range(210)]
    projections = _Upload(tiles, header, TILES, lengths)
    result = dll.block_upload_stream49(handle, _READ(projections), (c.c_size_t * 210)(*lengths),
                                       len(lengths), scales.ctypes.data, scales.size)
    projections.check(dll, result)
    decoder = dll.unified_create_stream49(handle, _READ(table), rope.ctypes.data, rope.size)
    if decoder:
        stack.callback(dll.unified_destroy, decoder)
    table.check(dll, decoder)
    return decoder


def _validate_device(device):
    if device != DEVICE:
        raise ValueError(f"Unverified device or driver {device!r}. Expected {DEVICE}")


def _check_scores(scores):
    if not np.isfinite(scores).all() or scores.min() == scores.max():
        raise ValueError("Missing or invalid SYCL logits")


class Engine:
    """Single caller. Validate and pin files through upload, then reuse the model."""

    def __init__(self, dll: Path, runtime_dir: Path, weights: Path, *, unverified=False):
        self._paths = (dll, runtime_dir, weights)
        self._unverified = unverified
        self._stack = None

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("SYCL engine is already in use")
        # Unified Runtime can load additional adapters and layers before we
        # can inspect the selected device. A local build has the same policy.
        for name in ("UR_ADAPTERS_FORCE_LOAD", "UR_ADAPTERS_SEARCH_PATH", "UR_ENABLE_LAYERS"):
            if name in os.environ:
                raise ValueError(f"Unset {name} before using this SYCL engine")
        if os.name != "nt" or sys.byteorder != "little" or c.sizeof(c.c_void_p) != 8:
            raise RuntimeError("This SYCL bridge requires 64-bit Windows")
        from tools.qwen4 import sycl_build, sycl_prepare

        library, root, weights = (p.resolve(strict=True) for p in self._paths)
        with ExitStack() as stack, ExitStack() as files:
            def pin(path):
                return files.enter_context(open(path, "rb", opener=_read_only))

            source = pin(library)
            pin(sycl_build.manifest_path(library))
            for name in sycl_build.RUNTIMES:
                pin(root / name)
            self.verified = sycl_build.validate(library, root, unverified=self._unverified)
            digest = sha256()
            while buf := source.read(1 << 20):
                digest.update(buf)
            self.dll_sha256 = digest.hexdigest()
            pin(weights / "manifest.json")
            pin(weights / "tokenizer.json")
            extra = pin(weights / "extra.bin")
            tiles = pin(weights / "tiles.aiproj")
            sycl_prepare.validate(weights)

            # Preload the four validated runtimes in dependency order. The
            # bridge may resolve additional imports from System32 only.
            stack.enter_context(os.add_dll_directory(str(root)))
            self._runtimes = [c.WinDLL(str(root / name), winmode=0x100 | 0x800)
                              for name in sycl_build.RUNTIMES]
            dll = self._dll = c.CDLL(str(library), winmode=0x800)
            _bind(dll)
            handle = self._handle = dll.smol_create()
            _check(dll, handle)
            stack.callback(dll.smol_destroy, handle)
            self.device = dll.smol_device(handle).decode("utf8")
            _validate_device(self.device)
            self._decoder = _upload(stack, dll, handle, extra, tiles)
            _check(dll, dll.project_configure(self._decoder, 4, 1))
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        try:
            self._stack.close()
        finally:
            self._stack = self._decoder = self._handle = self._dll = self._runtimes = None

    def _prefill(self, inputs, rule, scores):
        dll = self._dll
        _check(dll, dll.kv_start(self._handle, None, 0))
        scores.fill(np.nan)
        _check(dll, dll.batch_prompt(self._decoder, inputs.ctypes.data, inputs.size, rule,
                                     scores.ctypes.data, scores.size, None, 0))

    def _kv_hash(self, n):
        # The reference layout is [layer, key/value, head, active position, lane].
        digest = sha256()
        layer = np.empty((2, 3, n, 64), "<f4")
        for i in range(30):
            layer.fill(np.nan)
            _check(self._dll, self._dll.kv_read_layer(self._handle, i, layer.ctypes.data, layer.size))
            if not np.isfinite(layer).all():
                raise ValueError("Missing or invalid active KV")
            digest.update(layer)
        return digest.hexdigest()

    def _prefill_hash(self, inputs, rule, scores, first):
        # Replay only after the actual decode. Read one vocabulary row at a
        # time from the prefill workspace, without a full hidden-state trace.
        self._prefill(inputs, rule, scores)
        if sha256(scores).hexdigest() != first:
            raise ValueError("Replayed SYCL prefill differs from the fast path")
        digest = sha256()
        for i in range(inputs.size):
            scores.fill(np.nan)
            _check(self._dll, self._dll.prompt_row(self._decoder, i, scores.ctypes.data, scores.size))
            _check_scores(scores)
            digest.update(scores)
        if sha256(scores).hexdigest() != first:
            raise ValueError("Last SYCL prefill row differs from the fast path")
        return digest.hexdigest()

    def run(self, ids: list[int], steps: int, *, audit=False, eos=None):
        """Generate fixed-length greedy answers unless an explicit EOS is supplied."""
        if self._stack is None:
            raise RuntimeError("Open the SYCL engine before inference")
        n = len(ids)
        width, rule = batch(n), down(n)
        if type(steps) is not int or not 1 <= steps <= 64 or n + steps - 1 > CAPACITY:
            raise ValueError("Expected 1..64 steps and at most 256 positions")
        if any(type(t) is not int or not 0 <= t < VOCAB for t in ids):
            raise ValueError("Invalid input token ID")
        if eos is not None and (type(eos) is not int or not 0 <= eos < VOCAB):
            raise ValueError("Invalid end token ID")
        inputs = np.asarray(ids, "<u4")
        scores = np.empty(VOCAB, "<f4")
        tokens, logits, kv = [], [], []
        dll = self._dll
        _check(dll, dll.batch_configure(self._decoder, width))
        self._prefill(inputs, rule, scores)
        for i in range(steps):
            if i:
                scores.fill(np.nan)
                _check(dll, dll.prompt_step(self._decoder, tokens[-1], scores.ctypes.data, scores.size, 1))
            _check_scores(scores)
            logits.append(sha256(scores).hexdigest())
            tokens.append(int(scores.argmax()))
            if audit:
                kv.append(self._kv_hash(n + i))
            if tokens[-1] == eos:
                break
        result = dict(tokens=tokens, logits=logits)
        if audit:
            full = self._prefill_hash(inputs, rule, scores, logits[0])
            result.update(kv=kv, final_kv=kv[-1], full_prefill_sha256=full)
        return result
