"""Measure a streaming reversible ONNX representation, without publishing an archive.

Only top-level FP32 initializer raw_data is transformed. All remaining ONNX
bytes stay in their original positions as literal records. Every representation
includes the same version/size prefix, record headers, and final SHA-256.
"""

from hashlib import sha256
from io import BytesIO, IOBase, UnsupportedOperation
import os
from pathlib import Path
import re
import stat
import struct

import numpy as np
from onnx import GraphProto, ModelProto, TensorProto as T

from aim_lang.weights.archive import decompress, zstd
from tools.qwen4.dense_hf import _fields, _initializer, _snapshot


_LIMIT = 4 << 20
_MAGIC = b"AIMON25\x01"
_PREFIX = struct.Struct("<8sQ")
_RECORD = struct.Struct("<BII")  # codec, original bytes, payload bytes
_MODES = ("raw", "zstd", "bytelanes_zstd", "high16_bytelanes_zstd")


def _initializers(f, message, start, end, depth=0):
    """Audit every known tensor field, but transform only root graph initializers.

    Walk message boundaries, including attributes, subgraphs, sparse tensors,
    functions and training graphs. Large byte fields stay on disk.
    """
    if depth > 64:
        raise ValueError("ONNX nesting limit exceeded (maximum depth 64)")
    graphs = 0
    for n, wire, _, payload, stop in _fields(f, start, end):
        field = message.fields_by_number.get(n)
        if field is None or field.message_type is None:
            continue
        if wire != 2:
            raise ValueError("Invalid nested ONNX message")
        if depth == 0 and n == ModelProto.GRAPH_FIELD_NUMBER:
            graphs += 1
        if field.message_type == T.DESCRIPTOR:
            t, raw = _initializer(f, payload, stop)
            if t.external_data or t.data_location != T.DEFAULT:
                raise ValueError("External ONNX tensor data are not supported")
            if depth == 1 and message == GraphProto.DESCRIPTOR and n == GraphProto.INITIALIZER_FIELD_NUMBER:
                yield t, raw
        else:
            yield from _initializers(f, field.message_type, payload, stop, depth+1)
    if depth == 0 and graphs != 1:
        raise ValueError("Expected one ONNX graph")


def _checked_initializers(f, size):
    # dense_hf bounds each metadata segment and walks fewer than 65536
    # protobuf fields per message. Large typed values count towards those
    # limits even for Constant nodes retained as literal bytes.
    try:
        yield from _initializers(f, ModelProto.DESCRIPTOR, 0, size)
    except ValueError as exc:
        if str(exc) == "Oversized ONNX metadata":
            raise ValueError(
                "Oversized ONNX metadata (1 MiB / 1048576 bytes per tensor segment outside raw_data). "
                "Large numeric Constant tensors and initializers can use raw_data instead of typed lists."
            ) from exc
        if str(exc) == "Too many ONNX fields":
            raise ValueError(
                "Too many ONNX fields (maximum 65535 protobuf fields per message). "
                "Long Constant value_floats or value_ints lists can use a tensor with raw_data."
            ) from exc
        raise


def _spans(f, size):
    cursor = 0
    names = set()
    for t, raw in _checked_initializers(f, size):
        if not t.name or t.name in names:
            raise ValueError("Expected unique named inline initializers")
        names.add(t.name)
        if t.data_type != T.FLOAT:
            continue
        if (t.HasField("segment") or t.double_data or t.int32_data or t.int64_data
                or t.uint64_data or t.string_data or any(d < 0 for d in t.dims)):
            raise ValueError("Invalid FP32 initializer")
        elements = 0 if 0 in t.dims else 1
        for d in t.dims:
            elements *= d
            if elements > size // 4:
                raise ValueError("Oversized FP32 initializer")
        if raw is None:
            # Typed float_data remains literal, preserving the protobuf encoding.
            if len(t.float_data) != elements:
                raise ValueError("Missing or short FP32 initializer")
            continue
        offset, count = raw
        if t.float_data or count != 4 * elements or not cursor <= offset <= size - count:
            raise ValueError("Inconsistent FP32 initializer range")
        if offset > cursor:
            yield False, offset - cursor
        if count:
            yield True, count
        cursor = offset + count
    if cursor < size:
        yield False, size - cursor


def _encode(raw, fp32, level=5):
    if not 0 < len(raw) <= _LIMIT or (fp32 and len(raw) % 4):
        raise ValueError("Invalid ONNX block size")
    plain = zstd.compress(raw, level=level)
    mode, payload, zero = 0, raw, 0
    lanes_bytes = len(raw)
    if fp32:
        if len(plain) < len(payload):
            mode, payload = 1, plain
        # ONNX raw_data is little-endian. Never cast floats or canonicalize NaNs.
        lanes = np.frombuffer(raw, "u1").reshape(-1, 4).T.copy()
        shuffled = zstd.compress(lanes, level=level)
        lanes_bytes = len(shuffled)
        if len(shuffled) < len(payload):
            mode, payload = 2, shuffled
        zero = len(raw) // 4 - int(np.count_nonzero(np.frombuffer(raw, "<u2")[::2]))
        if zero == len(raw) // 4:
            high = zstd.compress(lanes[2:], level=level)
            if len(high) < len(payload):
                mode, payload = 3, high
    return _RECORD.pack(mode, len(raw), len(payload)) + payload, len(plain), zero, lanes_bytes


def _layout(header):
    if len(header) != _RECORD.size:
        raise ValueError("Truncated record")
    mode, size, stored = _RECORD.unpack(header)
    # Plain Zstd, used by the baseline, can expand short inputs.
    limit = size + (size >> 8) + 128 if mode == 1 else size
    if (mode >= len(_MODES) or not 0 < size <= _LIMIT or not 0 < stored <= limit
            or (mode >= 2 and size % 4)):
        raise ValueError("Invalid record header")
    return mode, size, stored


def _decode(record):
    mode, size, stored = _layout(record[:_RECORD.size])
    if len(record) != _RECORD.size + stored:
        raise ValueError("Truncated or oversized record payload")
    data = memoryview(record)[_RECORD.size:]
    expected = size // 2 if mode == 3 else size
    decoded = decompress(data, expected) if mode else bytes(data)
    if len(decoded) != expected:
        raise ValueError("Wrong decoded length")
    if mode < 2:
        return decoded
    columns = np.frombuffer(decoded, "u1").reshape(-1, size // 4)
    # One strided copy per byte lane, avoiding per-element serialization.
    words = bytearray(size)
    target = np.frombuffer(words, "u1")
    for i, column in enumerate(columns, start=4 - len(columns)):
        target[i::4] = column
    return words


def _writer(sink):
    write = getattr(sink, "write", sink)
    if not callable(write):
        raise TypeError("Expected a writable binary sink or write callable")
    return write


def _separate(*streams):
    seen, files = set(), []
    for stream in streams:
        if stream is None:
            continue
        owner = getattr(stream, "__self__", stream)
        if id(owner) in seen:
            raise ValueError("The source and output streams must be distinct")
        seen.add(id(owner))
        if isinstance(owner, IOBase):
            try:
                info = os.fstat(owner.fileno())
            except UnsupportedOperation:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue  # Distinct pipes can share st_dev and st_ino on Windows.
            if any(os.path.samestat(info, previous) for previous in files):
                raise ValueError("The source and output streams must be distinct")
            files.append(info)


def _write(write, data):
    if write is not None:
        written = write(data)
        if type(written) is not int or written != len(data):
            raise OSError("Short write of ONNX data")


def measure(path, sink=None, *, archive=None, level=5):
    """Verify all bytes. Optionally emit restored ONNX to sink and encoded records to archive.

    A sink must acknowledge the full byte count. Discard its contents if this
    function raises. The returned SHA-256 can be checked against a pinned hash.
    """
    if type(level) is not int or level not in (1, 5):
        raise ValueError("Expected Zstd level 1 or 5")
    path = Path(path)
    write = _writer(sink) if sink is not None else None
    store = _writer(archive) if archive is not None else None
    source, restored, packed = sha256(), sha256(), sha256()

    def emit(data):
        packed.update(data)
        _write(store, data)

    modes = dict.fromkeys((*_MODES, "literal"), 0)
    payload = plain = plain_fp = lane_total = literal = zeros = consumed = 0
    with path.open("rb") as f:
        snapshot = _snapshot(os.fstat(f.fileno()))
        size = snapshot[-1]
        _separate(f, write, store)
        spans = list(_spans(f, size))
        prefix = _PREFIX.pack(_MAGIC, size)
        emit(prefix)
        f.seek(0)
        for fp32, remaining in spans:
            while remaining:
                n = min(_LIMIT, remaining)
                raw = f.read(n)
                if len(raw) != n:
                    raise ValueError("Truncated ONNX source")
                record, zstd_bytes, zero, lane_bytes = _encode(raw, fp32, level)
                output = _decode(record)
                if output != raw:
                    raise ValueError(f"Different ONNX bytes at block offset {consumed}")
                source.update(raw)
                restored.update(output)
                emit(record)
                _write(write, output)
                modes[_MODES[record[0]] if fp32 else "literal"] += 1
                payload += len(record) - _RECORD.size
                plain += zstd_bytes
                plain_fp += zstd_bytes if fp32 else n
                lane_total += lane_bytes
                literal += 0 if fp32 else n
                zeros += zero
                remaining -= n
                consumed += n
        if (consumed != size or f.read(1) or snapshot != _snapshot(os.fstat(f.fileno()))
                or snapshot != _snapshot(path.stat()) or source.digest() != restored.digest()):
            raise ValueError("Source changed, missing bytes or SHA-256 mismatch")
        emit(source.digest())
    blocks = sum(modes.values())
    overhead = len(prefix) + blocks * _RECORD.size + source.digest_size
    return dict(raw_bytes=size, packed_bytes=overhead + payload, header_bytes=overhead,
                payload_bytes=payload, level=level, zstd_bytes=overhead + plain, zstd_fp32_bytes=overhead + plain_fp,
                bytelanes_zstd_bytes=overhead + lane_total,
                literal_bytes=literal, fp32_values=(size - literal) // 4, zero_low16_values=zeros,
                blocks=blocks, modes=modes, sha256=source.hexdigest(), restored_sha256=restored.hexdigest(),
                archive_sha256=packed.hexdigest(), exact=True, optimization_accepted=False)


def restore(archive, sink, *, expected_sha256, max_bytes):
    """Decode from the current stream position using an independently pinned ONNX SHA-256.

    Only use the output after success. On failure an append-only BytesIO is
    rolled back. Other sinks may contain unverified bytes and must be discarded.
    """
    if (type(max_bytes) is not int or max_bytes <= 0 or not isinstance(expected_sha256, str)
            or not re.fullmatch("[a-fA-F0-9]{64}", expected_sha256)):
        raise ValueError("Expected a positive byte limit and an independent SHA-256")
    write = _writer(sink)
    _separate(archive, write)
    owner = getattr(write, "__self__", write)
    rollback = None
    if isinstance(owner, BytesIO):
        with owner.getbuffer() as view:
            if owner.tell() != view.nbytes:
                raise ValueError("Expected an empty or append-only output buffer")
            rollback = owner.tell()
    restored, packed = sha256(), sha256()
    consumed = blocks = 0

    def read(n):
        nonlocal consumed
        data = archive.read(n)
        if not isinstance(data, bytes) or len(data) != n:
            raise ValueError("Truncated archive")
        consumed += n
        packed.update(data)
        return data

    magic, size = _PREFIX.unpack(read(_PREFIX.size))
    if magic != _MAGIC or not 0 < size <= max_bytes:
        raise ValueError("Invalid archive or exceeded byte limit")
    remaining = size
    try:
        while remaining:
            header = read(_RECORD.size)
            _, n, stored = _layout(header)
            if n > remaining:
                raise ValueError("Record exceeds the declared ONNX length")
            output = _decode(header + read(stored))
            restored.update(output)
            _write(write, output)
            remaining -= n
            blocks += 1
        trailer = read(restored.digest_size)
        if archive.read(1) != b"":
            raise ValueError("Trailing archive bytes")
        if restored.digest() != trailer or restored.digest() != bytes.fromhex(expected_sha256):
            raise ValueError("ONNX SHA-256 mismatch")
    except BaseException:
        if rollback is not None:
            owner.seek(rollback)
            owner.truncate()
        raise
    return dict(raw_bytes=size, packed_bytes=consumed, blocks=blocks, sha256=trailer.hex(),
                restored_sha256=restored.hexdigest(), archive_sha256=packed.hexdigest(), exact=True)
