"""Replay the two recorded Hello routes on CPU, without executing a model.

The preflight reads only the pinned GGUF header and known expert ranges. It
checks each original against the independent recording and the existing Zstd
entry, byte for byte. Timed runs use separate processes but share the OS file
cache, which may be warm. No inference, downloads or writes to the model cache.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.experts import expert_path, read_expert
from aim_lang.weights.gguf import read_index
from tools.qwen4.moe import ExpertStream, projection
from tools.qwen4.verify import MODEL, PARTS


# The only supported sample is dev3, revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda.
# Pin the ordered calls, not just the set of accessed weights.
ROUTES = (
    "279f4c18d8ae0ed8695d84f0540c95bafc077e5e15465d7252bece0d9e0b7f78",
    "44e46c999dda6014c049d9b6ec419fca4edc3a94bc048c87d3affc29b4e26518",
)
MANIFEST = "70c07eb80f9b286ef5fcc32d646da961f8bd1dc5244944a0206343f002cad0ca"


def canonical(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


def log_text(path):
    with path.open("rb") as f:
        raw = f.read((1 << 20) + 1)
    if len(raw) > 1 << 20:
        raise ValueError(f"Oversized log {path}")
    return raw.decode("utf-8-sig")


@dataclass
class Trace:
    gguf: Path
    tensors: dict
    routes: list
    digests: dict
    allowed: dict

    def read_range(self, offset, count):
        if (offset, count) not in self.allowed:
            raise ValueError("Unrecorded expert range")
        # A separate handle per read lets workers seek independently on Windows.
        with self.gguf.open("rb", buffering=0) as f:
            f.seek(offset)
            data = f.read(count)
        if len(data) != count:
            raise ValueError("Incomplete expert range")
        return data

    def rows(self):
        return sorted([name, i, self.tensors[name].typ, offset, length, self.digests[name, i]]
                      for (offset, length), (name, i) in self.allowed.items())


def recorded_trace(directory):
    gguf = directory / MODEL.format(1)
    size, length, expected, _ = PARTS[0]
    with gguf.open("rb", buffering=0) as f:
        if os.fstat(f.fileno()).st_size != size:
            raise ValueError("Incorrect GGUF size")
        header = f.read(length)
    if sha256(header).hexdigest() != expected:
        raise ValueError("Unknown GGUF header")
    tensors = {t.name: t for t in read_index(BytesIO(header), file_size=size)}

    # active.jsonl uses zero-based part numbers. Part 1 contains PLE rows only.
    ranges = {}
    for line in log_text(directory / "active.jsonl").splitlines():
        part, start, count, digest = json.loads(line)
        if part == 1 and count == 72:
            continue
        if part != 0 or (start, count) in ranges:
            raise ValueError("Unknown or duplicate active range")
        ranges[start, count] = digest
    manifest = json.loads(log_text(directory / "online-zstd/manifest.json"))
    known = {(k, i): h for k, i, h in manifest}
    if len(known) != len(manifest):
        raise ValueError("Duplicate expert in recorded manifest")

    trace = Trace(gguf, tensors, [], {}, {})
    for step, checksum in enumerate(ROUTES):
        events = json.loads(log_text(directory / f"reference-zstd/events-{step}.json"))
        route = []
        for event in events:
            if event["op"] != "MUL_MAT_ID":
                continue
            name, ids, stride = event["source"], event["indices"], event["stride"]
            tensor = tensors[name]
            if (event["type_id"] != tensor.typ or tuple(event["ne"][:3]) != tensor.shape
                    or event["size"] != tensor.size or len(ids) != 8 or len(set(ids)) != 8):
                raise ValueError("Unexpected projection layout or selection")
            for i in ids:
                loc = projection(tensor, i)
                if stride != loc[1] or loc not in ranges or known.get((name, i)) != ranges[loc]:
                    raise ValueError("Expert range missing or inconsistent with recorded digest")
                trace.allowed[loc] = name, i
                trace.digests[name, i] = ranges[loc]
            route.append((name, ids, stride))
        if len(route) != 120 or sha256(canonical(route)).hexdigest() != checksum:
            raise ValueError("Expert route differs from the original recording")
        trace.routes.append(route)
    if (known != trace.digests or ranges.keys() != trace.allowed.keys()
            or sha256(canonical(trace.rows())).hexdigest() != MANIFEST):
        raise ValueError("Expert manifest differs from the original recording")
    return trace


def check_bytes(trace, cache):
    """One bounded, untimed comparison of every distinct source/cache pair."""
    stored = original = 0
    for (offset, count), key in trace.allowed.items():
        digest = trace.digests[key]
        typ = trace.tensors[key[0]].typ
        raw = trace.read_range(offset, count)
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"GGUF data do not match trace at {key}")
        file = expert_path(cache, typ, digest, mode="zstd")
        if read_expert(file, typ, digest) != raw:
            raise ValueError(f"Cache bytes differ at {key}")
        stored += file.stat().st_size
        original += count
    return dict(distinct_projections=len(trace.allowed), gguf_bytes=original,
                cache_bytes=stored, exact_bytes=True)


def reuse_bound(trace, mib):
    """Best possible hit count for two passes with bypass and known future.

    Every key occurs once per pass at most. A hit requires keeping the whole
    projection across the boundary. All choices that fit can be kept until
    their last use, so choosing the shortest first maximizes the hit count.
    """
    first, second = trace.routes

    def sizes(route):
        result = {}
        for name, ids, stride in route:
            for i in ids:
                if (name, i) in result or stride <= 0:
                    raise ValueError("Bound requires distinct positive-sized projections per step")
                result[name, i] = stride
        return result

    a, b = sizes(first), sizes(second)
    common = a.keys() & b.keys()
    if any(a[k] != b[k] for k in common):
        raise ValueError("Projection size changed across steps")
    used = hits = 0
    for size in sorted(a[k] for k in common):
        if used + size > mib << 20:
            break
        used += size
        hits += 1
    return dict(memory_mib=mib, repeated=len(common), repeated_bytes=sum(a[k] for k in common),
                max_hits=hits, min_bytes_for_max_hits=used)


def peak_memory():
    if os.name == "nt":
        import ctypes as c

        class Counters(c.Structure):
            _fields_ = [("size", c.c_uint32), ("faults", c.c_uint32), ("peak", c.c_size_t),
                        ("other", c.c_size_t * 6), ("peak_commit", c.c_size_t)]

        dll = c.WinDLL("kernel32", use_last_error=True)
        dll.GetCurrentProcess.restype = c.c_void_p
        counters = Counters()
        if not dll.K32GetProcessMemoryInfo(c.c_void_p(dll.GetCurrentProcess()),
                                           c.byref(counters), c.sizeof(counters)):
            raise c.WinError(c.get_last_error())
        return dict(peak_rss_bytes=counters.peak, peak_commit_bytes=counters.peak_commit)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(peak_rss_bytes=peak if sys.platform == "darwin" else peak * 1024,
                peak_commit_bytes=None)


def replay(trace, cache, mode, workers, mib, policy):
    options = dict(mode=mode, digests=trace.digests, workers=workers,
                   memory_bytes=mib << 20, memory_policy=policy)
    if mode == "direct":
        options["read_range"] = trace.read_range
    else:
        options["cache_dir"] = cache
    steps = []
    initial_peak = peak_memory()
    start = perf_counter_ns()
    with ExpertStream(trace.tensors, **options) as stream:
        for route in trace.routes:
            elapsed = total = checked = 0
            blocks = []
            for start_block in range(0, len(route), 3):
                group = route[start_block:start_block + 3]
                # The first call schedules all three roles. Verify only after
                # collecting the triplet so verification cannot hide I/O.
                old = stream.stats()
                before = perf_counter_ns()
                batch = [stream.load(name, ids, stride) for name, ids, stride in group]
                load_ns = perf_counter_ns() - before
                elapsed += load_ns
                current = stream.stats()
                blocks.append(dict(layer=int(group[0][0].split(".")[1]), load_ns=load_ns,
                                   **{k: current[k] - old[k] for k in ("hits", "misses", "read_bytes")}))
                for (name, ids, stride), data in zip(group, batch, strict=True):
                    if set(data) != set(ids):
                        raise ValueError("Expert IDs differ from recorded route")
                    for i in ids:
                        if (len(data[i]) != stride
                                or sha256(data[i]).hexdigest() != trace.digests[name, i]):
                            raise ValueError(f"Incorrect bytes for {name} expert {i}")
                        total += stride
                        checked += 1
                del data, batch
            if stream.pending:
                raise ValueError("Incomplete projection triplet")
            steps.append(dict(load_ns=elapsed, bytes=total, checked=checked, blocks=blocks,
                              cumulative_stats=stream.stats(), **peak_memory()))
    wall = perf_counter_ns() - start
    return dict(mode=mode, memory_mib=mib, policy=policy, workers=workers, steps=steps,
                load_ns=sum(s["load_ns"] for s in steps), wall_with_checks_ns=wall,
                peak_before_replay_bytes=initial_peak["peak_rss_bytes"],
                peak_commit_before_replay_bytes=initial_peak["peak_commit_bytes"], **peak_memory(),
                all_sha256_verified=True)


def configurations(budgets, policies):
    for mib in dict.fromkeys(budgets):
        for policy in dict.fromkeys(policies if mib else ["lru"]):
            for mode in ("direct", "zstd"):
                yield mode, mib, policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Local dev3 dist/qwen4/run")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=1, help="Reverse configuration order on even rounds")
    parser.add_argument("--memory-mib", type=int, nargs="+", default=[0, 128])
    parser.add_argument("--policies", choices=("lru", "layers"), nargs="+", default=["lru"])
    parser.add_argument("--manifest", type=Path, help="Write verified projection records to a new file")
    parser.add_argument("--output", type=Path, help="Write the JSON report to a new file")
    parser.add_argument("--worker", choices=("direct", "zstd"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32 or min(args.memory_mib) < 0 or args.rounds < 1:
        parser.error("Use 1..32 workers, positive rounds and nonnegative memory budgets.")
    directory = args.directory.resolve(strict=True)
    trace = recorded_trace(directory)
    cache = directory / "cache"
    if args.worker:
        print(json.dumps(replay(trace, cache, args.worker, args.workers,
                                args.memory_mib[0], args.policies[0])))
        return
    targets = [p.resolve() for p in (args.manifest, args.output) if p]
    if len(set(targets)) != len(targets) or any(
            p.is_relative_to(directory) or p.exists() or not p.parent.is_dir() for p in targets):
        parser.error("Use new, distinct output paths outside the recording in existing directories.")
    proof = check_bytes(trace, cache)
    runs = []
    configs = list(configurations(args.memory_mib, args.policies))
    for number in range(1, args.rounds + 1):
        for mode, mib, policy in configs if number % 2 else reversed(configs):
            cmd = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), str(directory),
                   "--worker", mode, "--workers", str(args.workers), "--memory-mib", str(mib),
                   "--policies", policy]
            raw = subprocess.check_output(cmd)
            runs.append(dict(round=number, **json.loads(raw)))
    root = Path(__file__).resolve().parents[2]
    sources = [Path(__file__), root / "tools/qwen4/moe.py", root / "tools/qwen4/experts.py"]
    report = dict(benchmark="Qwen4 dev3 Hello, expert I/O only", inference=False,
                  code_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in sources},
                  bounds=[reuse_bound(trace, mib) for mib in dict.fromkeys(args.memory_mib)],
                  preflight=proof, manifest_sha256=MANIFEST, route_sha256=ROUTES,
                  manifest_columns=["tensor", "expert", "gguf_type", "offset", "size", "sha256"],
                  timing="One process per run. OS cache may be warm. load_ns includes stream "
                         "verification and prefetch. wall_with_checks_ns adds a second SHA-256 "
                         "per returned projection. Worker times overlap. RSS is process high-water mark.",
                  runs=runs)
    if args.manifest:
        with args.manifest.open("xb") as f:
            f.write(canonical(trace.rows()))
    text = json.dumps(report, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            print(text, file=f)
    else:
        print(text)


if __name__ == "__main__":
    main()
