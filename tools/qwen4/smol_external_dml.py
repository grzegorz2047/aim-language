"""Stage the pinned AIMMAP graph as standard ONNX with one external FP32 file.

Use a trusted local directory. Keep both files immutable throughout inference.
Windows handles deny writes and deletion while ORT opens the verified paths.
"""

import argparse
from contextlib import contextmanager, ExitStack
import errno
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import smol_mapped as mapped, smol_mapped_dml as dml
from tools.qwen4.atomic import write_report


_GRAPH = "model.onnx"
_DATA = "weights.bin"


def _write(directory, blob, bindings):
    model = onnx.ModelProto.FromString(blob)
    segments = []
    seen = set()
    total = 0
    offset = 0
    for t in model.graph.initializer:
        if t.data_location != onnx.TensorProto.EXTERNAL:
            continue
        if t.name in seen or t.name not in bindings or t.data_type != onnx.TensorProto.FLOAT:
            raise ValueError("Unexpected external initializer")
        seen.add(t.name)
        a = bindings[t.name].numpy()
        if a.dtype != np.dtype("<f4") or a.shape != tuple(t.dims) or not a.flags.c_contiguous:
            raise ValueError("Invalid FP32 projection or token table")
        padding = bytes(-offset % mapped._ALIGN)
        offset += len(padding)
        segments.extend((padding, memoryview(a).cast("B")))
        info = dict(location=_DATA, offset=str(offset), length=str(a.nbytes))
        del t.external_data[:]
        for key, value in info.items():
            t.external_data.add(key=key, value=value)
        total += a.nbytes
        offset += a.nbytes
    if seen != bindings.keys() or total != mapped.body._TOTAL:
        raise ValueError("Incomplete external weights")
    graph = model.SerializeToString()
    digest = sha256()
    for name, size, parts in ((_GRAPH, len(graph), [graph]), (_DATA, offset, segments)):
        digest.update(size.to_bytes(8, "little"))
        with (directory / name).open("xb") as f:
            for part in parts:
                digest.update(part)
                if f.write(part) != len(part):
                    raise OSError("Truncated ONNX bundle")
    return digest.hexdigest()


@contextmanager
def _files(directory):
    with ExitStack() as stack:
        digest = sha256()
        sizes = {}
        for name, limit in ((_GRAPH, mapped._MAX_GRAPH),
                            (_DATA, mapped.body._TOTAL + mapped._ALIGN * (mapped.body._PROJECTIONS + 1))):
            path = directory / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Expected ordinary ONNX and weights files")
            opener = mapped._read_only_handle if os.name == "nt" else None
            f = stack.enter_context(open(path, "rb", opener=opener))
            before = mapped._snapshot(os.fstat(f.fileno()))
            size = before[-1]
            if not 0 < size <= limit:
                raise ValueError("Invalid external file size")
            digest.update(size.to_bytes(8, "little"))
            while chunk := f.read(1 << 20):
                digest.update(chunk)
            if (f.tell() != size or before != mapped._snapshot(os.fstat(f.fileno()))
                    or before != mapped._snapshot(path.stat())):
                raise ValueError("External file changed during verification")
            sizes[name] = size
        yield dict(sha256=digest.hexdigest(), sizes=sizes)


def _publish(source, target):
    """Atomically rename a directory without replacing even an empty directory."""
    if os.name == "nt":
        source.rename(target)  # Windows rename fails when the destination exists.
        return
    # Plain POSIX rename can remove a concurrently created empty destination.
    import ctypes as c
    libc = c.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = [c.c_int, c.c_char_p, c.c_int, c.c_char_p, c.c_uint]
        # AT_FDCWD, RENAME_NOREPLACE
        status = rename(-100, os.fsencode(source), -100, os.fsencode(target), 1)
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rename = libc.renamex_np
        rename.argtypes = [c.c_char_p, c.c_char_p, c.c_uint]
        status = rename(os.fsencode(source), os.fsencode(target), 4)  # RENAME_EXCL
    else:
        raise OSError(errno.ENOTSUP, "No atomic no-replace directory rename", target)
    if status:
        code = c.get_errno()
        raise OSError(code, os.strerror(code), target)


def pack(path, digest, directory):
    directory = Path(directory)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    blob, bindings, layout = dml.build(path, digest)
    # Keep cleanup scoped to the private wrapper. A successful rename moves
    # only its contents out, and a failed rename never touches the destination.
    with TemporaryDirectory(prefix=".aim-onnx-", dir=directory.parent) as tmp:
        staged = Path(tmp) / "bundle"
        staged.mkdir()
        expected = _write(staged, blob, bindings)
        with verified(staged, expected) as (_, actual):
            report = dict(**actual, mapped_sha256=digest, source=layout["source"])
        _publish(staged, directory)
    return report


@contextmanager
def verified(directory, expected):
    if not mapped._digest(expected):
        raise ValueError("Expected a trusted external bundle digest")
    directory = directory.resolve(strict=True)
    with _files(directory) as actual:
        if actual["sha256"] != expected:
            raise ValueError("External ONNX or weights SHA-256 mismatch")
        yield str(directory / _GRAPH), actual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapped", type=Path, required=True)
    p.add_argument("--mapped-sha256", required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if args.report.exists() or args.report.is_symlink() or not args.report.parent.is_dir():
        p.error("Expected a new report path inside an existing directory")
    write_report(args.report, pack(args.mapped, args.mapped_sha256, args.directory))


if __name__ == "__main__":
    main()
