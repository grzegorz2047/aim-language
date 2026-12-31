"""Offline, lossless comparison of expert weight groups in a verified Qwen4 trace.

Every distinct projection is counted once, independent of how often the router
selected it. The identity map is the same external trace for every codec.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aim_lang.weights.archive import WIDTH
from tools.qwen4.moe import projection
from tools.qwen4.shared import MODES, encode_group, decode_group, inspect_group, read_row
from tools.qwen4.atomic import write_report
from tools.qwen4.record import HELLO
from tools.qwen4.route_store import RouteStore, REVISION
from tools.qwen4.verify import MODEL, verify_files
from tools.qwen4.verify_route_native import _plan


def permuted(base, block_bytes):
    """Shuffle whole blocks of the base deterministically, preserving its byte distribution."""
    data = np.frombuffer(base, dtype=np.uint8).reshape(-1, block_bytes)
    order = np.random.default_rng(2506).permutation(len(data))
    return data[order].tobytes()


def coincidence(rows, block_bytes):
    """Count exact duplicates only within a tensor, and compare to a shuffled base."""
    if not rows or type(block_bytes) is not int or block_bytes <= 0:
        raise ValueError("Empty group or invalid block width")
    width = len(rows[0])
    if width < 2 * block_bytes or width % block_bytes or any(len(row) != width for row in rows):
        raise ValueError("Inconsistent matrix layout")
    first = np.frombuffer(rows[0], dtype=np.uint8).reshape(-1, block_bytes)
    shuffled = np.frombuffer(permuted(rows[0], block_bytes), dtype=np.uint8).reshape(first.shape)
    same = control = same_blocks = 0
    unique = set()
    for i, row in enumerate(rows):
        unique.update(row[j:j+block_bytes] for j in range(0, width, block_bytes))
        if i:
            current = np.frombuffer(row, dtype=np.uint8).reshape(first.shape)
            match = current == first
            same += int(match.sum())
            same_blocks += int(match.all(axis=1).sum())
            control += int(np.count_nonzero(current == shuffled))
    total = width * len(rows) // block_bytes
    return dict(blocks=total, repeated_blocks=total-len(unique), repeated_rows=len(rows)-len(set(rows)),
                vs_base_blocks=same_blocks, vs_base_bytes=same, vs_shuffled_bytes=control,
                compared_bytes=(len(rows)-1)*width)


class _Reader(BytesIO):
    transferred = 0

    def read(self, n=-1):
        data = super().read(n)
        self.transferred += len(data)
        return data


def describe(rows, typ):
    """Compare complete containers, including the base, framing and checksums."""
    if typ not in WIDTH or not rows or any(len(row) != 4096 * WIDTH[typ] for row in rows):
        raise ValueError("Wrong quantization type or number of blocks")
    matches = coincidence(rows, WIDTH[typ])
    sizes, payload = {}, {}
    smallest = None
    for mode in MODES:
        packed = encode_group(rows, mode=mode)
        info = inspect_group(packed)
        if info["mode"] != mode or decode_group(packed) != rows:
            raise ValueError(f"Inexact reconstruction in {mode}")
        sizes[mode] = len(packed)
        payload[mode] = info["payload_bytes"]
        if mode == "xor":
            corrections = sum(info["part_bytes"][1:])
        if smallest is None or len(packed) < len(smallest):
            smallest = packed
        del packed
    # Ties use the same order as encode_group(mode="auto").
    best = min(MODES, key=sizes.get)
    control = [permuted(rows[0], WIDTH[typ]), *rows[1:]]
    scrambled = encode_group(control, mode="xor")
    if decode_group(scrambled) != control:
        raise ValueError("Inexact reconstruction of negative control")
    # Compare the corrections alone: shuffling changes compressibility of the base.
    other = inspect_group(scrambled)
    with _Reader(smallest) as stream:
        for i in reversed(range(len(rows))):
            if read_row(stream, i, sha256(rows[i]).hexdigest()) != rows[i]:
                raise ValueError(f"Bad random access for {best} at {i}")
        transferred = stream.transferred
    return dict(typ=typ, matrices=len(rows), source_bytes=sum(map(len, rows)), matches=matches,
                random_read_bytes=transferred, corrections_bytes=corrections,
                shuffled_corrections_bytes=sum(other["part_bytes"][1:]),
                shuffled_group_bytes=len(scrambled),
                stored_bytes=sizes, payload_bytes=payload, best=best, best_bytes=sizes[best])


def summarize(groups):
    if not groups:
        raise ValueError("No recorded projections")
    raw = sum(g["source_bytes"] for g in groups)
    stored = {m: sum(g["stored_bytes"][m] for g in groups) for m in MODES}
    return dict(groups=len(groups), matrices=sum(g["matrices"] for g in groups),
                source_bytes=raw, stored_bytes=stored,
                corrections_bytes=sum(g["corrections_bytes"] for g in groups),
                shuffled_corrections_bytes=sum(g["shuffled_corrections_bytes"] for g in groups),
                shuffled_group_bytes=sum(g["shuffled_group_bytes"] for g in groups),
                cold_full_group_bytes=sum(g["best_bytes"] * g["matrices"] for g in groups),
                random_read_bytes=sum(g["random_read_bytes"] for g in groups),
                payload_bytes={m: sum(g["payload_bytes"][m] for g in groups) for m in MODES},
                best_bytes=sum(g["best_bytes"] for g in groups),
                best_counts=dict(Counter(g["best"] for g in groups)),
                xor_better_than_zstd=sum(g["stored_bytes"]["xor"] < g["stored_bytes"]["zstd"]
                                         for g in groups),
                matches={k: sum(g["matches"][k] for g in groups) for k in groups[0]["matches"]})


def group_rows(record, tensors, reader):
    """Read each matrix once. IDs and file locations come from different sources."""
    by_name = defaultdict(dict)
    for name, idx, digest in record["digests"]:
        if idx in by_name[name]:
            raise ValueError("Repeated matrix key")
        by_name[name][idx] = digest
    for name, ids in sorted(by_name.items()):
        t = tensors[name]
        rows = []
        order = sorted(ids)
        for i in order:
            offset, length = projection(t, i)
            row = reader(0, offset, length)
            if len(row) != length or sha256(row).hexdigest() != ids[i]:
                raise ValueError(f"Wrong GGUF bytes for {name} [{i}]")
            rows.append(row)
        yield name, t.typ, order, rows


def run(directory, cache, source):
    with source.open("rb") as f:
        raw = f.read((64 << 20) + 1)
    if len(raw) > 64 << 20:
        raise ValueError("Oversized trace")
    record = json.loads(raw)
    tensors = verify_files([directory / MODEL.format(i) for i in (1, 2)], sample=True)
    _plan(record, tensors)
    if record["prompt"] != "Hello" or [s["sha256"] for s in record["steps"]] != HELLO:
        raise ValueError("Expected the verified eight-step Hello trace")
    reader = RouteStore(directory, cache, download_bytes=0)
    reader.require_ranges(record["store"])
    groups = []
    for name, typ, ids, rows in group_rows(record, tensors, reader):
        groups.append(dict(name=name, ids=ids, **describe(rows, typ)))
        del rows
        if len(groups) % 12 == 0:
            print(f"{len(groups)} tensors verified", flush=True)
    stats = reader.snapshot()
    summary = summarize(groups)
    if (stats["requests"] or stats["download_bytes"]
            or stats["ranges"] != [row for row in record["store"]["ranges"] if row[0] == 0]
            or summary["matrices"] != len(record["digests"])):
        raise ValueError("Incomplete offline comparison")
    by_type = {str(t): summarize([g for g in groups if g["typ"] == t])
               for t in sorted({g["typ"] for g in groups})}
    # One explicit mapping for all representations, including SHA pins for read_row.
    # Groups are laid out in order. Lengths locate the next group without decoding.
    digests = {(k, i): h for k, i, h in record["digests"]}
    index = [[g["name"], g["typ"], g["best_bytes"],
              [[i, digests[g["name"], i]] for i in g["ids"]]] for g in groups]
    mapping = json.dumps(index, separators=(",", ":")).encode("utf-8")
    summary["index_bytes"] = len(mapping)
    summary["best_with_index"] = len(mapping) + summary["best_bytes"]
    return dict(revision=REVISION, record_sha256=sha256(raw).hexdigest(), summary=summary,
                by_type=by_type, groups=groups, exact_bytes=True, download_bytes=0,
                optimization_accepted=False, full_shards_verified=False,
                scope="One group per tensor, ascending IDs. best_with_index includes the compact identity map.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    if (not output.parent.is_dir() or output.exists() or output.is_symlink()
            or any(output.resolve().is_relative_to(root.resolve()) for root in (args.directory, args.cache))):
        parser.error("Use a fresh report outside the source and cache")
    report = run(args.directory, args.cache, args.record)
    write_report(output, report)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
