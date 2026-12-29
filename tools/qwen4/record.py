"""Trace selected Qwen4 projections with an explicit optional range budget.

The pinned Hello recording is read-only. Network access is off unless
--download-mib is positive. Timing with networking is not a benchmark.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.collect_routes import collect
from tools.qwen4.atomic import write_report
from tools.qwen4.route_store import RouteStore
from tools.qwen4.trace_stats import trace_stats
from tools.qwen4.verify import SAMPLE


# CPU llama.cpp fd36a77cf, pinned Qwen4 GGUF, 4 threads. A mismatch stops
# collection before the next request. Never use the reference to select a token.
HELLO = SAMPLE + [
    "5fc34b306e349e717a5fd504412f9e9da6fe1e1367a7d4b6ebb728ed769f12f2",
    "81532fdc24d10c841c70225b20e8ec7465b3f58b0ac79371cb2fa1d44a800445",
    "4b13170877084689c01e6626a891f04135a459f131007acf89596c1c21d23d49",
    "3772bfcfd64df31a73a662d11268f6776bba3e944714e04959d8b6db9eca019b",
    "0bcb81048b3ff431819625d78092217883772833b52fa2b246aa182c835453ff",
    "383c7a9cb6c7a72323b3ebf709645b516b288c718c1345ddbb631553d8d80537",
]


def verify_against(report, baseline):
    for field in ("prompt", "routes", "tokens", "digests", "ple_digests"):
        if report[field] != baseline[field]:
            raise ValueError(f"Different {field} in replay")
    if any(report["store"][key] != baseline["store"][key] for key in ("ranges", "revision")):
        raise ValueError("Changed GGUF ranges or digests")
    for i, (new, old) in enumerate(zip(report["steps"], baseline["steps"], strict=True)):
        if any(new[k] != old[k] for k in ("input", "token", "ple_indices", "sha256")):
            raise ValueError(f"Changed input, token, PLE or logit bits at step {i}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--download-mib", type=int, default=0,
                        help="New requested payloads, excluding headers and retries")
    parser.add_argument("--memory-mib", type=int, default=0)
    parser.add_argument("--policy", choices=("lru", "layers", "adaptive"), default="layers")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--compare", type=Path, help="Local trace to reproduce offline")
    parser.add_argument("--pack", type=Path, help="One file of additional ranges, requires --compare")
    args = parser.parse_args()
    if args.pack and not args.compare:
        parser.error("--pack requires an offline reference trace")
    if (not 2 <= args.steps <= 128 or not 1 <= args.workers <= 32 or args.memory_mib < 0
            or args.download_mib < 0 or (args.compare and args.download_mib)):
        parser.error("Use 2..128 steps, 1..32 workers, nonnegative budgets and offline comparison")
    destination = args.output.resolve()
    if (args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()
            or destination.is_relative_to(args.directory.resolve())
            or destination.is_relative_to(args.cache.resolve())):
        parser.error("Use a new report outside the source directory and cache")
    baseline = None
    if args.compare:
        with args.compare.open("rb") as f:
            raw = f.read((64 << 20) + 1)
        if len(raw) > 64 << 20:
            parser.error("Comparison report is too large")
        baseline_sha = sha256(raw).hexdigest()
        baseline = json.loads(raw)
        if baseline["prompt"] != args.prompt or len(baseline["steps"]) != args.steps:
            parser.error("Expected the same prompt and step count as the comparison report")
    store = RouteStore(args.directory, args.cache, download_bytes=args.download_mib << 20)
    if baseline:
        store.require_ranges(baseline["store"])
    expected = HELLO if args.prompt == "Hello" else ()
    with ExitStack() as stack:
        if args.pack:
            from tools.qwen4.pack_ranges import PackedRanges
            store.packed = stack.enter_context(PackedRanges(args.pack, store))
        result = collect(args.directory, args.prompt, args.steps, store, workers=args.workers,
                         policy=args.policy, memory_bytes=args.memory_mib << 20, expected_logits=expected)
        if args.pack:
            result["pack"] = dict(bytes=store.packed.size, count=store.packed.count)
    from tools.qwen4.bench_experts import peak_memory
    result["process"] = peak_memory()
    result.update(prompt=args.prompt, store=store.snapshot(), optimization_accepted=False,
                  memory_mib=args.memory_mib, policy=args.policy, workers=args.workers,
                  reuse=trace_stats(result["routes"], args.memory_mib << 20))
    if baseline:
        verify_against(result, baseline)
        result["compared_sha256"] = baseline_sha
    write_report(args.output, result)
    print(json.dumps(dict(tokens=result["tokens"], hits=result["stream"]["hits"],
                          requests=result["store"]["requests"], bytes=result["store"]["download_bytes"],
                          comparison=bool(baseline))))


if __name__ == "__main__":
    main()
