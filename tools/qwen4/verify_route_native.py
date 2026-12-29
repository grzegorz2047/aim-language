"""Offline proof for one recorded Qwen4 route on Windows NTFS.

Build disposable sparse shards from validated byte ranges. First observe every
sparse operand before its kernel without replacing any data. Then disable all
hooks and compare every FP32 output bit. This checks only the recorded prompt
and steps. Unobserved native routing and the full shard digests remain unknown.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aim_moe25 import projection
from tools.qwen4.collect_routes import _LOCAL, _NAMES, _PLE, _ROWS, _ROW_BYTES, _VOCAB, _ple_indices
from tools.qwen4.route_store import REVISION, RouteStore, _read
from tools.qwen4.verify import MODEL, PARTS, SAMPLE, verify_files


def _cpu(*args, **kwargs):
    from tools.qwen4.engine import CPU
    return CPU(*args, **kwargs)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _ntfs(path):
    if os.name != "nt":
        raise RuntimeError("The scratch directory requires Windows NTFS")
    import ctypes as c
    k = c.WinDLL("kernel32", use_last_error=True)
    root = c.create_unicode_buffer(32768)
    name = c.create_unicode_buffer(256)
    flags = c.c_uint32()
    if not k.GetVolumePathNameW(str(path), root, len(root)):
        raise c.WinError(c.get_last_error())
    if not k.GetVolumeInformationW(root, None, 0, None, None, c.byref(flags), name, len(name)):
        raise c.WinError(c.get_last_error())
    _require(k.GetDriveTypeW(root) in (2, 3) and name.value == "NTFS" and flags.value & 0x40,
             "Expected a local NTFS volume with sparse file support")


def _size_sparse(f, logical_size):
    import ctypes as c
    import msvcrt
    import stat
    k = c.WinDLL("kernel32", use_last_error=True)
    size = c.c_uint32()
    handle = c.c_void_p(msvcrt.get_osfhandle(f.fileno()))
    if not k.DeviceIoControl(handle, 0x900C4, None, 0, None, 0, c.byref(size), None):
        raise c.WinError(c.get_last_error())
    _require(os.fstat(f.fileno()).st_file_attributes & stat.FILE_ATTRIBUTE_SPARSE_FILE,
             "Failed to confirm the sparse attribute")
    # Avoid a CRT resize that may write zeros for the entire logical file.
    f.seek(logical_size)
    if not k.SetEndOfFile(handle):
        raise c.WinError(c.get_last_error())
    _require(os.fstat(f.fileno()).st_size == logical_size, "Incorrect sparse file size")


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Invalid SHA-256")
    return value


def _ids(ids, count, limit):
    return (isinstance(ids, list) and len(ids) == count
            and all(type(i) is int and 0 <= i < limit for i in ids) and len(set(ids)) == count)


def _plan(record, tensors):
    """Derive offsets from the pinned header, never from a path in the report."""
    steps, routes, tokens = record["steps"], record["routes"], record["tokens"]
    _require(record["mode"] == "direct" and record["store"]["revision"] == REVISION,
             "Unexpected source revision or mode")
    _require(isinstance(record["prompt"], str) and record["prompt"]
             and type(record["threads"]) is int and 1 <= record["threads"] <= 128,
             "Invalid prompt or CPU thread count")
    _require(2 <= len(steps) <= 128 and len(steps) == len(routes) == len(tokens),
             "Mismatched step count")
    experts, ple = {}, {}
    for name, i, digest in record["digests"]:
        _require(type(i) is int and (name, i) not in experts, "Invalid expert digest key")
        experts[name, i] = _digest(digest)
    for i, digest in record["ple_digests"]:
        _require(type(i) is int and i not in ple, "Invalid PLE digest key")
        ple[i] = _digest(digest)

    required = {}
    history = []
    for step, (info, route, token) in enumerate(zip(steps, routes, tokens, strict=True)):
        ids = info["input"]
        _require(_ids(ids, 1, _VOCAB) and (not step or ids == [tokens[step - 1]])
                 and type(token) is int and 0 <= token < _VOCAB
                 and type(info["token"]) is int and info["token"] == token,
                 f"Broken token chain at step {step}")
        _digest(info["sha256"])
        if record["prompt"] == "Hello" and step < len(SAMPLE):
            _require(info["sha256"] == SAMPLE[step], "Mismatch with known Hello logits")
        history.extend(ids)
        rows = info["ple_indices"]
        _require(_ids(rows, 16, _ROWS) and rows == _ple_indices(history),
                 f"Bad PLE indices at step {step}")
        for row in rows:
            _require(row in ple, f"Missing PLE digest at row {row}")
            required[1, PARTS[1][1] + row * _ROW_BYTES, _ROW_BYTES] = ple[row]
        _require(len(route) == len(_NAMES), f"Incomplete FFN route at step {step}")
        for pos, (name, selected, stride) in enumerate(route):
            _require(name == _NAMES[pos] and name in tensors and _ids(selected, 8, 256)
                     and (not pos % 3 or selected == route[pos - 1][1]),
                     f"Invalid FFN selection at step {step}, call {pos}")
            t = tensors[name]
            expected = (512, 2048, 256) if "_down_" in name else (2048, 512, 256)
            _require(t.name == name and tuple(t.shape) == expected
                     and type(stride) is int and stride == projection(t, 0)[1],
                     f"Bad expert layout {name}")
            for i in selected:
                _require((name, i) in experts, f"Missing expert digest for {name} [{i}]")
                offset, count = projection(t, i)
                required[0, offset, count] = experts[name, i]

    _require(len(required) == len(experts) + len(ple), "Unused or aliased digest entries")
    manifest = record["store"]["ranges"]
    _require(all(len(row) == 4 and all(type(n) is int for n in row[:3]) for row in manifest)
             and manifest == [[*key, h] for key, h in sorted(required.items())],
             "Recorded range manifest disagrees with selected projections and PLE")
    return required


def _layout(store, required):
    # A range is a header, a shared tensor fragment, or a routed operand.
    parts = [[(0, count, digest, False)] for _, count, digest, _ in PARTS]
    parts[0].extend((o, n, h, False) for o, n, h in store.dense)
    for (shard, offset, count), digest in required.items():
        parts[shard].append((offset, count, digest, True))
    reserved = 0
    for ranges, (size, *_) in zip(parts, PARTS, strict=True):
        ranges.sort()
        end = 0
        for offset, count, _, _ in ranges:
            _require(end <= offset and 0 < count <= size - offset, "Overlapping or invalid range")
            end = offset + count
            # Conservative NTFS allocation bound, including partial 64 KiB units.
            reserved += (((end + 65535) >> 16) - (offset >> 16)) << 16
    return parts, reserved


def _assemble(folder, store, layout):
    paths = [folder / MODEL.format(i) for i in (1, 2)]
    for shard, (path, ranges) in enumerate(zip(paths, layout, strict=True)):
        with path.open("xb", buffering=0) as f:
            _size_sparse(f, PARTS[shard][0])
            for offset, count, digest, routed in ranges:
                if routed:
                    data = store(shard, offset, count)
                    _require(len(data) == count and sha256(data).hexdigest() == digest,
                             f"Route bytes disagree with the recording at {shard}:{offset}")
                else:
                    data = _read(store.paths[shard], offset, count, digest)
                f.seek(offset)
                _require(f.write(data) == count, "Incomplete sparse file write")
            os.fsync(f.fileno())
    # Read back from separate handles after closing both writers.
    for path, ranges in zip(paths, layout, strict=True):
        for offset, count, digest, _ in ranges:
            _read(path, offset, count, digest)
    verify_files(paths, sample=True)
    return paths[0]


class _Guard:
    """Observe sparse operands before each kernel. Never return replacement rows."""
    def __init__(self, tensors):
        self.tensors = tensors

    def begin(self, info, route):
        self.route, self.pos = route, 0
        self.rows, self.seen = info["ple_indices"], False
        self.token = info["input"]

    def __call__(self, event):
        name, ids = event["source"], event["indices"]
        if event["op"] == "GET_ROWS":
            if name == _PLE:
                _require(not self.seen and ids == self.rows and event["type_id"] == 20
                         and event["ne"] == [128, _ROWS, 1, 1] and event["stride"] == _ROW_BYTES
                         and event["size"] == _ROWS * _ROW_BYTES and event["index_shape"] == [16, 1, 1, 1],
                         "Unexpected PLE read")
                self.seen = True
            elif name == "token_embd.weight":
                _require(ids in (self.token, [0]) and event["ne"] == [2048, _VOCAB, 1, 1]
                         and event["type_id"] == 8 and event["stride"] == 2176
                         and event["size"] == _VOCAB * 2176, "Unexpected token embedding read")
            else:
                _require(name not in self.tensors and _LOCAL.fullmatch(name),
                         f"Unexpected GET_ROWS source {name}")
            return None
        _require(event["op"] == "MUL_MAT_ID" and self.seen and self.pos < len(self.route)
                 and [name, ids, event["stride"]] == self.route[self.pos],
                 f"Off-route expert read at call {self.pos}: {name}")
        tensor = self.tensors[name]
        _require(event["type_id"] == tensor.typ and event["size"] == tensor.size
                 and event["ne"] == [*tensor.shape, 1] and event["index_shape"] == [8, 1, 1, 1],
                 f"Unexpected runtime layout {name}")
        self.pos += 1
        return None

    def finish(self):
        _require(self.seen and self.pos == len(self.route), "Incomplete observed route")


def _run(path, record, tensors, reference=None):
    guard = _Guard(tensors) if reference is None else None
    outputs = []
    with _cpu(path, threads=record["threads"], n_ctx=128, hook=guard, enable=guard is not None) as cpu:
        ids = cpu.tokens(record["prompt"]).tolist()
        _require(cpu.v == _VOCAB and ids == record["steps"][0]["input"], "Different tokenizer")
        for i, step in enumerate(record["steps"]):
            if guard:
                guard.begin(step, record["routes"][i])
            scores, events = cpu.infer(ids, reset=i == 0)
            if guard:
                guard.finish()
            else:
                _require(not events, "Callbacks unexpectedly enabled during native run")
            _require(scores.shape == (_VOCAB,) and scores.dtype == np.float32
                     and np.isfinite(scores).all() and scores.max() != scores.min(),
                     f"Invalid logits at step {i}")
            raw = scores.tobytes()
            if reference is not None:
                _require(raw == reference[i], f"Native logit bits differ at step {i}")
            _require(sha256(raw).hexdigest() == step["sha256"],
                     f"Logit digest differs from the recording at step {i}")
            token = int(scores.argmax())
            _require(token == step["token"], f"Different output token at step {i}")
            if guard:
                outputs.append(raw)
            ids = [token]
    return outputs


def verify(directory, cache, record_path, scratch):
    with record_path.open("rb") as f:
        raw = f.read((64 << 20) + 1)
    _require(len(raw) <= 64 << 20, "Oversized route report")
    record = json.loads(raw)
    pinned = sha256(raw).hexdigest()
    paths = [directory / MODEL.format(i) for i in (1, 2)]
    tensors = verify_files(paths, sample=True)
    required = _plan(record, tensors)
    store = RouteStore(directory, cache, download_bytes=0)
    store.require_ranges(record["store"])
    layout, reserved = _layout(store, required)
    _require(shutil.disk_usage(scratch).free >= reserved + (512 << 20),
             "Insufficient scratch space including the 512 MiB reserve")
    with TemporaryDirectory(prefix="aim-qwen4-native-", dir=scratch) as temporary:
        path = _assemble(Path(temporary), store, layout)
        snapshot = store.snapshot()
        _require(snapshot["requests"] == 0 and snapshot["download_bytes"] == 0
                 and snapshot["ranges"] == record["store"]["ranges"],
                 "Offline reconstruction does not cover the recorded ranges")
        reference = _run(path, record, tensors)
        _run(path, record, tensors, reference)
    return dict(record_sha256=pinned, revision=REVISION, prompt=record["prompt"],
                steps=len(reference), tokens=record["tokens"], logits_checked=len(reference) * _VOCAB,
                logits_sha256=[sha256(data).hexdigest() for data in reference],
                expert_calls=len(reference) * len(_NAMES), distinct_projections=len(record["digests"]),
                distinct_ple_rows=len(record["ple_digests"]), dense_ranges=len(store.dense),
                filled_bytes=sum(n for ranges in layout for _, n, _, _ in ranges),
                download_bytes=0, guarded_route_verified=True, native_verified=True,
                native_routes_observed=False, full_shards_verified=False, optimization_accepted=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    args = p.parse_args(argv)
    directory = args.directory.resolve(strict=True)
    cache = args.cache.resolve()
    scratch = args.scratch.resolve(strict=True)
    record = args.record.resolve(strict=True)
    output = args.output
    if (not directory.is_dir() or not scratch.is_dir() or not output.parent.is_dir()
            or output.exists() or output.is_symlink() or not record.is_file()
            or record.stat().st_size > 64 << 20):
        p.error("Expected existing source and scratch directories, a bounded record and a fresh output")
    for root in (directory, cache):
        if scratch.is_relative_to(root) or output.resolve().is_relative_to(root):
            p.error("Keep scratch and output outside the original recording and cache")
    _ntfs(scratch)
    result = verify(directory, cache, record, scratch)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
