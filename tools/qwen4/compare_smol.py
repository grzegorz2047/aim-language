"""Audit one A-B-B-A block of pinned SmolLM2 GPU generation reports."""

import argparse
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4.probe_smol_generation import MODEL, TOKENIZER, gpu


def compare(block):
    if [q["restored"] for q in block] != [False, True, True, False]:
        raise ValueError("Expected the original, two restores and the original again")
    ids = [q.get("run_id") for q in block]
    starts = [q.get("started_ns") for q in block]
    if (any(not isinstance(i, str) or not re.fullmatch("[0-9a-f]{32}", i) for i in ids)
            or len(set(ids)) != 4):
        raise ValueError("Expected four distinct run IDs")
    if (any(type(t) is not int or t <= 0 for t in starts)
            or any(t <= previous for previous, t in zip(starts, starts[1:]))):
        raise ValueError("Expected strictly chronological run starts")
    baseline = block[0]
    steps = baseline["steps"]
    if not 2 <= steps <= 64:
        raise ValueError("At least two steps are required to measure decode")
    runs = []
    for q in block:
        for key in ("gpu_ops", "cpu_shape"):
            counts = q["placement"].get(key)
            if (not isinstance(counts, dict) or (key == "gpu_ops" and not counts)
                    or any(type(n) is not int or n <= 0 for n in counts.values())
                    or counts != baseline["placement"][key]):
                raise ValueError(f"Missing or mismatched placement counts: {key}")
        if (q["model_sha256"] != MODEL or q["tokenizer_sha256"] != TOKENIZER
                or q["provider"] != gpu.PROVIDER or not q["complete"] or not q["shared_kv"]
                or q["full_prefix"] or not q["placement"]["heavy_on_gpu"]
                or not q["cpu_check"]["cpu_same_tokens"] or not q["same_tokens"] or not q["same_logits"]
                or len(q["runs"]) != 2 or any(q[k] != baseline[k] for k in (
                    "ort", "device", "settings", "steps", "prompt_ids_sha256", "input_id", "tokens"))):
            raise ValueError("Mismatched or unverified generation reports")
        if q["restored"]:
            p = q["packing"]
            if not p["exact"] or p["restored_sha256"] != MODEL or p["archive_sha256"] != block[1]["packing"]["archive_sha256"]:
                raise ValueError("Archives differ or do not restore the pinned model")
        for r in (q["profiled"], q["warmup"], *q["runs"]):
            if (r["tokens"] != q["cpu_check"]["cpu_cached_tokens"] or r["tokens"] != baseline["tokens"]
                    or r["logits_sha256"] != baseline["profiled"]["logits_sha256"]
                    or not all(len(r[k]) == steps for k in ("tokens", "logits_sha256", "step_ns"))
                    or not all(type(n) is int and n > 0 for n in r["step_ns"])):
                raise ValueError("Invalid timing, token drift or different logit bits")
        runs.append([r["step_ns"] for r in q["runs"]])

    def summary(indices):
        measured = [t for i in indices for t in runs[i]]
        speeds = [steps * 1e9 / sum(t) for t in measured]
        return dict(tokens_s=median(speeds), speeds=speeds,
                    decode_tokens_s=median((steps - 1) * 1e9 / sum(t[1:]) for t in measured),
                    first_step_ms=median(t[0] for t in measured) / 1e6,
                    load_verified_ms=median(block[i]["load_verified_ns"] for i in indices) / 1e6)

    a, b = summary((0, 3)), summary((1, 2))
    return dict(steps=steps, tokens=baseline["tokens"], model_sha256=MODEL,
                archive_sha256=block[1]["packing"]["archive_sha256"], original=a, restored=b,
                same_gpu_logits=True, cpu_tokens_match=True, checked_runs=16,
                optimization_accepted=False,
                scope="One ABBA block, identical ONNX bytes. Medians of four warm runs per arm. "
                      "File preparation is separate. This does not certify performance parity.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        if len({f.resolve() for f in args.reports}) != 4:
            raise ValueError("Expected four separate reports")
        result = compare([json.loads(f.read_text("utf8")) for f in args.reports])
        write_report(args.output, result)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError) as exc:
        print(f"Invalid comparison: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
