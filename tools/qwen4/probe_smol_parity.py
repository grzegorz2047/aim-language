"""Check captured and uncaptured DirectML results, including the final written KV prefix."""

import argparse
import gc
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import probe_smol_generation as smol
from tools.qwen4.atomic import write_report
from tools.qwen4.probe_smol_context import CASES, IDS
from tools.qwen4.probe_smol_reference import StableIO
from tools.qwen4.smol_external_dml import verified
from tools.qwen4.smol_resident import pin


ARMS = ("native_control", "native_replay", "external_replay")
CAPACITIES = (7, 128, 256)
# (prefill, single-token calls, capacity, offset within the forced ID cycle)
# Cases retain their original indices. Within each capacity the last seven
# requests alternate A with changes to length, all IDs, then just history.
_VARIED = tuple((*case, 0) for case in CASES) + (
    (3, 1, 7, 3), (5, 2, 7, 0),
    (3, 1, 128, 3), (5, 2, 128, 0),
    (63, 1, 256, 0), (64, 1, 256, 0), (65, 1, 256, 0),
    (5, 2, 256, 0), (255, 1, 256, 3), (5, 2, 256, 0))
SUITE = _VARIED + tuple((5, 2, c, offset) for c in CAPACITIES for offset in (4, 0, 3, 0))


def _tokens(index):
    p, d, _, offset = SUITE[index]
    ids = np.asarray(IDS, "i8")[(np.arange(p+d)+offset) % len(IDS)]
    if index >= len(_VARIED) and offset == 3:
        ids[-1] = IDS[(p+d-1) % len(IDS)]
    return ids


def _cache(io, capacity, end):
    if len(io.cache) != len(smol.STATE):
        raise ValueError("Missing KV tensors")
    result = {}
    for name, value in zip(smol.STATE, io.cache, strict=True):
        a = value.numpy()
        if a.shape != (1, 3, capacity, 64) or a.dtype != np.float32 or not np.isfinite(a[:, :, :end]).all():
            raise ValueError(f"Bad KV tensor {name}")
        result[name] = dict(prefix=sha256(np.ascontiguousarray(a[:, :, :end])).hexdigest(),
                            last=sha256(np.ascontiguousarray(a[:, :, end-1])).hexdigest())
    return result


def _case(io, index):
    prefill, decode, capacity, _ = SUITE[index]
    total = prefill + decode
    if not 0 < total <= capacity:
        raise ValueError("Request exceeds KV capacity")
    io.reset()
    ids = _tokens(index)
    start, steps, poisoned = 0, [], 0
    sentinel = np.full((1, 1, smol.VOCAB), np.nan, "f4")
    for length in ([prefill] if prefill else []) + [1]*decode:
        end = start + length
        if not io.control and length == 1 and io.decode is not None:
            io.decode[2].update_inplace(sentinel)
            poisoned += 1
        scores = io.step(dict(input_ids=ids[None, start:end],
                              position_ids=np.arange(start, end, dtype="i8")[None, :],
                              attention_mask=(np.arange(capacity) < end).astype("i8")[None, :]))
        if (scores.shape != (1, length, smol.VOCAB) or scores.dtype != np.float32
                or not np.isfinite(scores).all() or np.any(scores.min(axis=2) == scores.max(axis=2))):
            raise ValueError(f"Invalid logit rows at position {start}")
        # Consume all rows before the next call reuses its output allocation.
        steps.append(dict(start=start, length=length, logits_sha256=sha256(np.ascontiguousarray(scores)).hexdigest(),
                          top1=scores[0].argmax(axis=1).tolist()))
        start = end
    return dict(steps=steps, kv=_cache(io, capacity, total), poisoned=poisoned)


def _arm(path, control):
    cases = [None]*len(SUITE)
    for capacity in CAPACITIES:
        # A graph ID is only valid for this session and its original allocations.
        io = StableIO(smol._session(path, 0, capture=True), capacity)
        io.control = control
        try:
            for i, spec in enumerate(SUITE):
                if spec[2] == capacity:
                    cases[i] = _case(io, i)
        finally:
            del io
            gc.collect()
    return cases


def _compare(left, right, pairs):
    counts = dict(calls=0, identical_calls=0, positions=0, identical_top1=0,
                  kv_tensors=0, identical_kv=0, identical_last_slots=0)
    first = None
    for i, j in pairs:
        if SUITE[i] != SUITE[j]:
            raise ValueError("Cannot compare different requests")
        a, b = left[i], right[j]
        for u, v in zip(a["steps"], b["steps"], strict=True):
            if u["start"] != v["start"] or u["length"] != v["length"]:
                raise ValueError("Different token boundaries")
            hit = u["logits_sha256"] == v["logits_sha256"]
            counts["calls"] += 1
            counts["identical_calls"] += int(hit)
            counts["positions"] += u["length"]
            counts["identical_top1"] += sum(x == y for x, y in zip(u["top1"], v["top1"], strict=True))
            if first is None and (not hit or u["top1"] != v["top1"]):
                first = dict(case=j, reference_case=i, kind="logits", start=u["start"], length=u["length"],
                             first_top1_change=next((u["start"]+k for k, (x, y) in enumerate(
                                 zip(u["top1"], v["top1"])) if x != y), None))
        for name in smol.STATE:
            ka, kb = a["kv"][name], b["kv"][name]
            counts["kv_tensors"] += 1
            counts["identical_kv"] += int(ka["prefix"] == kb["prefix"])
            counts["identical_last_slots"] += int(ka["last"] == kb["last"])
            if first is None and ka != kb:
                first = dict(case=j, reference_case=i, kind="kv", tensor=name, last_slot=ka["last"] != kb["last"])
    if not counts["calls"] or not counts["kv_tensors"]:
        raise ValueError("No calls or KV tensors to compare")
    return dict(**counts, first_drift=first, same_bits=first is None)


def probe(args, report):
    pin(args.model)
    with verified(args.external, args.external_sha256) as (external, layout):
        report["external"] = layout
        arms = report["arms"] = {}
        for arm in ARMS:
            arms[arm] = _arm(external if arm == "external_replay" else str(args.model), arm == "native_control")
    pin(args.model)
    resets, history = [], []
    for capacity in CAPACITIES:
        tail = [i for i, s in enumerate(SUITE) if s[2] == capacity][-7:]
        for start in (0, 2, 4):
            a, b, repeat = tail[start:start+3]
            if SUITE[a] != SUITE[repeat] or SUITE[a] == SUITE[b]:
                raise ValueError("Missing alternate context between repeated requests")
            resets.append((a, repeat))
        history.append((a, b))
    comparisons = report["comparisons"] = {}
    for a, b in ((ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[2])):
        for label, n in (("original_cases", len(CASES)), ("all_cases", len(SUITE))):
            comparisons[f"{b}_vs_{a}_{label}"] = _compare(arms[a], arms[b], [(i, i) for i in range(n)])
    for name in ARMS:
        comparisons[f"{name}_reset"] = _compare(arms[name], arms[name], resets)
    # A same-token control must distinguish two different histories. A stale
    # result shared by all three arms cannot serve as positive evidence.
    report["history_checks"] = []
    for arm, runs in arms.items():
        for i, j in history:
            a, b = runs[i], runs[j]
            report["history_checks"].append(dict(
                arm=arm, case=j, reference_case=i, kv_changed=a["kv"] != b["kv"],
                final_logits_changed=a["steps"][-1]["logits_sha256"] != b["steps"][-1]["logits_sha256"]))
    report["poisoned_calls"] = {name: sum(r["poisoned"] for r in results) for name, results in arms.items()}
    expected = sum(s[1] for s in SUITE) - len(CAPACITIES)
    if report["poisoned_calls"] != dict(native_control=0, native_replay=expected, external_replay=expected):
        raise ValueError("Missing output sentinel on a replay request")
    report["first_drift"] = next((dict(comparison=k, **r["first_drift"]) for k, r in comparisons.items()
                                  if not r["same_bits"]), None)
    if report["first_drift"] is None:
        report["first_drift"] = next((dict(kind="history", **r) for r in report["history_checks"]
                                      if not (r["kv_changed"] and r["final_logits_changed"])), None)
    report["same_bits"] = report["first_drift"] is None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "external", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--external-sha256", required=True)
    args = p.parse_args(argv)
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        p.error("Expected a new report in an existing directory")
    settings = smol._settings(0, False)
    settings["session_config"]["ep.dml.enable_graph_capture"] = "1"
    report = dict(complete=False, optimization_accepted=False, model_sha256=smol.MODEL,
                  ort=smol.ort.__version__, provider=smol.gpu.PROVIDER, device=0, settings=settings,
                  token_cycle=IDS, original_cases=len(CASES),
                  cases=[dict(prefill=p, decode=d, capacity=c, ids=_tokens(i).tolist())
                         for i, (p, d, c, _) in enumerate(SUITE)],
                  scope="Unprofiled DirectML parity. Replay requested only on single-token calls. "
                        "Control always requests ID -1. No performance or trace verification. "
                        "Compare full FP32 outputs, all top-1 IDs and written KV prefixes after each request.")
    try:
        probe(args, report)
        report["complete"] = True
        code = int(not report["same_bits"])
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"Parity probe failed: {exc}", file=sys.stderr)
        code = 2
    try:
        write_report(args.output, report)
    except (OSError, ValueError, OverflowError) as exc:
        print(f"Cannot save parity report: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
