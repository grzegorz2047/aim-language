"""Publish a verified AIMON archive of one inline ONNX file, without inference.

The source is packed once with block-level checks. A separate read of the
closed temporary archive decodes into a byte counter and SHA-256 sink.
Both output paths must be new. No second ONNX file is created.
"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

from google.protobuf.message import DecodeError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4.dense_hf import _snapshot
from tools.qwen4.inline_pack import measure, restore


class _Sink:
    def __init__(self, limit):
        self.limit = limit
        self.size = 0
        self.digest = sha256()

    def write(self, data):
        if self.size + len(data) > self.limit:
            raise ValueError("Restored bytes exceed source size")
        self.digest.update(data)
        self.size += len(data)
        return len(data)


def _new(path):
    if path.exists() or path.is_symlink() or not path.parent.is_dir():
        raise ValueError(f"Expected a new file in an existing directory: {path}")


def _recheck_source(path, snapshot, expected):
    # File identity, size and timestamps can all survive an in-place rewrite.
    digest = sha256()
    remaining = snapshot[-1]
    with path.open("rb") as f:
        if _snapshot(os.fstat(f.fileno())) != snapshot:
            raise ValueError("Source changed before final verification")
        while remaining:
            data = f.read(min(remaining, 4 << 20))
            if not data:
                raise ValueError("Truncated source during final verification")
            digest.update(data)
            remaining -= len(data)
        if f.read(1) or digest.hexdigest() != expected or _snapshot(os.fstat(f.fileno())) != snapshot:
            raise ValueError("Source SHA-256 or metadata changed before publication")


def pack(path, archive, output, *, level=5):
    """Write the archive and verification report without replacing either path."""
    path, archive, output = map(Path, (path, archive, output))
    _new(archive)
    _new(output)
    archive, output = archive.resolve(), output.resolve()
    if archive == output:
        raise ValueError("Archive and report paths must be distinct")
    source = _snapshot(path.stat())
    size = source[-1]
    sink = _Sink(size)
    start = perf_counter()
    file = NamedTemporaryFile(dir=archive.parent, prefix=".aimon-", suffix=".tmp", delete=False)
    staged = Path(file.name)
    try:
        with file:
            report = measure(path, archive=file, level=level)
        packed = perf_counter()
        snapshot = _snapshot(staged.lstat())
        if not report["exact"] or report["raw_bytes"] != size or report["packed_bytes"] != snapshot[-1]:
            raise ValueError("Inconsistent lengths or verification result after packing")
        with staged.open("rb") as stream:
            checked = restore(stream, sink, expected_sha256=report["sha256"], max_bytes=size)
            if _snapshot(os.fstat(stream.fileno())) != snapshot or stream.tell() != snapshot[-1]:
                raise ValueError("Archive changed or was not completely read")
        restored = perf_counter()
        digest = sink.digest.hexdigest()
        fields = ("sha256", "restored_sha256", "archive_sha256", "raw_bytes", "packed_bytes", "blocks", "exact")
        if (sink.size != size or digest != report["sha256"] or digest != report["restored_sha256"]
                or any(checked[k] != report[k] for k in fields)):
            raise ValueError("Independent restoration differs from source or archive")
        _recheck_source(path, source, digest)
        if _snapshot(path.stat()) != source or _snapshot(staged.lstat()) != snapshot:
            raise ValueError("Source or archive changed before publication")
        _new(output)
        report.update(archive_bytes=snapshot[-1], verified_bytes=sink.size, verified_sha256=digest,
                      pack_seconds=packed - start, restore_seconds=restored - packed,
                      pack_verify_seconds=perf_counter() - start)
        # Windows rename and POSIX link both fail if another writer won the race.
        if os.name == "nt":
            staged.rename(archive)
        else:
            os.link(staged, archive)
    finally:
        staged.unlink(missing_ok=True)
    try:
        write_report(output, report)
    except Exception as exc:
        raise OSError(f"Verified archive already published at {archive}. "
                      f"Cannot write report {output}: {exc}") from exc
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--level", type=int, choices=(1, 5), default=5)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        pack(args.path, args.archive, args.output, level=args.level)
    except (DecodeError, OSError, ValueError) as exc:
        print(f"Cannot pack ONNX: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
