"""Interleave two warm GPU sessions in one process. No memory comparison."""

import argparse
import ctypes
import gc
import json
from pathlib import Path
from statistics import median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4 import probe_smol_generation as smol
from tools.qwen4 import smol_direct
from tools.qwen4.smol_d3d11 import Head
from tools.qwen4.smol_resident import pin


PROMPTS = (19556, 28, 198, 2316)
ORDER = "AB" + "ABBABAAB"
# Each arm occupies each position twice, with every pair in both orders.
THREE = "ABC" + "ABC" + "BCA" + "CAB" + "CBA" + "ACB" + "BAC"


class _Separate(Head):
    """Borrow one live PrefetchHead's buffers for serialized plain Head calls."""

    def __init__(self, owner):
        self.owner = owner
        self.dll, self.handle = owner.dll, owner.handle
        self.calls = dict(lookup=0, project=0)

    def reset_sequence(self):
        self.owner.reset_sequence()


def _cpu():
    # GetSystemTimes includes idle time in the kernel counter.
    idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    return idle.value, kernel.value + user.value


def _load(start, end):
    if start is None or end is None or end[1] <= start[1]:
        return None
    return 100 * (1 - (end[0] - start[0]) / (end[1] - start[1]))


def benchmark(run, prompts, steps, *, three=False):
    """Compare two warm sessions with the same KV lengths on each input."""
    if (type(steps) is not int or not 2 <= steps <= 64 or not prompts or len(set(prompts)) != len(prompts)
            or any(type(p) is not int or not 0 <= p < smol.VOCAB for p in prompts)):
        raise ValueError("Invalid prompt IDs or length")
    arms, order = ("ABC", THREE) if three else ("AB", ORDER)
    skip = len(arms)
    rows = []
    for prompt in prompts:
        times = []
        for i, arm in enumerate(order):
            result = run(arm, prompt, steps)
            tokens, hashes, ns = (result[k] for k in ("tokens", "logits_sha256", "step_ns"))
            if (any(len(v) != steps for v in (tokens, hashes, ns))
                    or any(type(t) is not int or t <= 0 for t in ns)
                    or any(type(t) is not int or not 0 <= t < smol.VOCAB for t in tokens)
                    or any(not isinstance(h, str) or len(h) != 64 or h.strip("0123456789abcdef") for h in hashes)):
                raise ValueError("Invalid generation or timings")
            if not i:
                ref = list(tokens), list(hashes)
            elif (tokens, hashes) != ref:
                raise ValueError(f"Different tokens or logit bits at prompt {prompt}, run {i}")
            times.append(list(ns))
        row = dict(prompt_id=prompt, tokens=ref[0], logits_sha256=ref[1], step_ns=times)
        for arm in arms:
            measured = [t for a, t in zip(order[skip:], times[skip:]) if a == arm]
            row[arm] = dict(tokens_s=median(steps * 1e9 / sum(t) for t in measured),
                            decode_tokens_s=median((steps - 1) * 1e9 / sum(t[1:]) for t in measured))
        row["change_percent"] = {k: 100 * (row["B"][k] / a - 1) for k, a in row["A"].items()}
        if three:
            for other in "AB":
                row["C_vs_" + other] = {k: 100 * (row["C"][k] / v - 1) for k, v in row[other].items()}
        rows.append(row)
    extra = {}
    if three:
        extra["C_without_slowdown"] = sum(min(r["C_vs_A"].values()) >= 0 for r in rows)
    return dict(rows=rows, steps=steps, order=order, warmup_runs_per_prompt=skip,
                checked_runs=len(order) * len(rows), same_logits=True, same_tokens=True, **extra,
                without_slowdown=sum(min(r["change_percent"].values()) >= 0 for r in rows),
                optimization_accepted=False)


def probe(args, report):
    pin(args.model)
    graph, matrices, table, layout = smol_direct.body(args)
    head = smol_direct.head(args, table, 0, args.dll, report)
    plain = _Separate(head) if args.three else head
    if args.three:
        report["plain_calls"] = plain.calls
    del table
    report.update(layout=layout, d3d11=head.info, d3d11_calls=head.calls, placement={})
    with smol.gpu._profile_directory(args.output.parent) as tmp:
        a = smol._session(str(args.model), 0, tmp / "native")
        pin(args.model)
        b = smol._session(graph, 0, tmp / "variant", external=matrices)
        matrices.clear()
        del graph
        gc.collect()
        loads = report["system_cpu_percent_per_run"] = []

        def run(arm, prompt, steps):
            before = _cpu()
            result = smol._generate(a if arm == "A" else b, prompt, steps, shared_device=0, weights={},
                                    head=None if arm == "A" else plain if arm == "B" else head)
            loads.append(_load(before, _cpu()))
            return result

        reference = None
        for arm, session in (("A", a), ("B", b)):
            try:
                profiled = run(arm, PROMPTS[0], args.steps)
            finally:
                trace = session.end_profiling()
            placement = smol._placement(json.loads(Path(trace).read_text("utf8")), args.steps)
            if not placement["heavy_on_gpu"]:
                raise RuntimeError("Heavy CPU operation in the GPU profile")
            report["placement"][arm] = placement
            identity = (profiled["tokens"], profiled["logits_sha256"])
            if reference is not None and reference != identity:
                raise ValueError("Profiled generations differ")
            reference = identity
        gc.collect()
        results = benchmark(run, PROMPTS, args.steps, three=args.three)
        first = results["rows"][0]
        if (first["tokens"], first["logits_sha256"]) != reference:
            raise ValueError("Profile differs from warm sessions")
        runs = 1 + len(PROMPTS) * results["order"].count("B")
        expected = args.steps * runs
        if plain.calls != dict(lookup=expected, project=expected):
            raise ValueError("Missing or repeated shader calls")
        if args.prefetch:
            head.check_greedy(runs - int(args.three), args.steps)
        report.update(results, complete=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "dll", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    smol_direct.add_options(parser)
    parser.add_argument("--sha256", required=True, help="Local D3D11 library digest")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--three", action="store_true", help="Compare native, plain and prefetched heads")
    args = parser.parse_args(argv)
    if args.three:
        args.prefetch = True
    smol_direct.validate(parser, args, d3d11=True)
    if not (args.archive or args.mapped):
        parser.error("Supply an archive or mapped data")
    if (not 2 <= args.steps <= 64 or args.output.exists() or args.output.is_symlink()
            or not args.output.parent.is_dir()):
        parser.error("Choose 2 to 64 steps and a new report")
    report = dict(complete=False, started_ns=time.time_ns(), optimization_accepted=False,
                  ort=smol.ort.__version__, provider=smol.gpu.PROVIDER, device=0, settings=smol._settings(0, False),
                  model_sha256=smol.MODEL, scope="A native, B D3D11 table from verified data. "
                  "Two resident sessions. Two initial profile runs outside measured sequence. "
                  "No load or memory comparison. Equal KV capacity per pair.")
    if args.three:
        report["scope"] += (" B plain, C prefetch, same DML body and same D3D11 buffers. "
                            "Profiled A and B. change_percent and without_slowdown cover B vs A.")
    try:
        probe(args, report)
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"Interleave probe failed: {exc}", file=sys.stderr)
    report["finished_ns"] = time.time_ns()
    try:
        write_report(args.output, report)
    except (OSError, ValueError) as exc:
        print(f"Cannot save report: {exc}", file=sys.stderr)
        return 2
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
