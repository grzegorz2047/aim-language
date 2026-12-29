"""Compare shared DirectML KV with a dynamic CPU cache at fixed token positions.

Every case starts with fresh buffers in the same two sessions. Inputs never
depend on predicted IDs. CPU comparisons use the final position. Paired GPU
comparisons also hash every position including the entire prefill.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import probe_smol_generation as smol
from tools.qwen4 import smol_direct
from tools.qwen4.atomic import write_report


IDS = (19556, 28, 198, 198, 57, 5248, 18948, 346, 2316, 11904, 260)
# (prefill length, single-token calls, capacity)
CASES = ((0, 200, 256), (5, 2, 7), (5, 2, 128), (5, 2, 256), (64, 2, 256), (200, 2, 256))


def _describe(scores, length):
    if scores.shape != (1, length, smol.VOCAB) or scores.dtype != np.float32:
        raise ValueError(f"Unexpected logits {scores.shape} {scores.dtype}")
    last = scores[0, -1].copy()
    finite = last[np.isfinite(last)]
    valid = len(finite) == last.size and last.min() != last.max()
    info = dict(sha256=sha256(last).hexdigest(), top1=int(last.argmax()) if valid else None,
                nans=int(np.isnan(last).sum()), infs=int(np.isinf(last).sum()),
                min=float(finite.min()) if finite.size else None, max=float(finite.max()) if finite.size else None)
    return last, info


def _compare(a, b):
    diff = int(np.count_nonzero(a.view("u4") != b.view("u4")))
    finite = np.isfinite(a).all() and np.isfinite(b).all()
    return dict(different=diff, max_abs=float(np.abs(a.astype("f8") - b).max()) if finite else None)


def _case(cpu, gpu, device, prefill, decode, capacity, *, head=None):
    if prefill + decode > capacity:
        raise BufferError("KV capacity is smaller than the requested context")
    if hasattr(head, "reset_sequence"):
        head.reset_sequence()
    shared = [ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 3, capacity, 64), "f4"), "dml", device)
              for _ in smol.STATE]
    past = [np.empty((1, 3, 0, 64), "f4") for _ in smol.STATE]
    inputs = np.resize(np.array(IDS, "i8"), prefill + decode)
    rows, saved = [], []
    start = 0
    for length in ([prefill] if prefill else []) + [1] * decode:
        end = start + length
        common = dict(input_ids=inputs[None, start:end], position_ids=np.arange(start, end, dtype="i8")[None, :])
        feed = dict(common, attention_mask=np.ones((1, end), "i8"))
        feed.update(("past_key_values." + k, v) for k, v in zip(smol.STATE, past, strict=True))
        logits, *past = cpu.run(smol.OUTPUTS, feed)
        if len(past) != len(smol.STATE) or any(
                v.shape != (1, 3, end, 64) or v.dtype != np.float32 or not np.isfinite(v).all() for v in past):
            raise ValueError(f"Invalid dynamic CPU cache at length {end}")
        expected, ref = _describe(logits, length)
        del logits, feed
        shared_feed = dict(common, attention_mask=(np.arange(capacity) < end).astype("i8")[None, :])
        scores = smol._shared_step(gpu, shared_feed, shared, head=head)
        actual, result = _describe(scores, length)
        rows.append(dict(position=end-1, input_length=length, cpu=ref, gpu=result,
                         gpu_all_sha256=sha256(np.ascontiguousarray(scores)).hexdigest(),
                         gpu_all_finite=bool(np.isfinite(scores).all()),
                         same_top1=ref["top1"] is not None and ref["top1"] == result["top1"],
                         **_compare(expected, actual)))
        del scores
        if prefill == 5:
            saved.append(actual)
        start = end
    return dict(prefill=prefill, decode=decode, capacity=capacity, steps=rows,
                same_top1=all(r["same_top1"] for r in rows),
                max_abs=max((r["max_abs"] for r in rows if r["max_abs"] is not None), default=None)), saved


def _probe(blob, device, report, *, variant=None, priority=False, external=None, head=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    cpu = ort.InferenceSession(blob, sess_options=options, providers=[smol.CPU],
                               enable_fallback=False, read_config_from_model=False)
    graph = str(variant) if isinstance(variant, Path) else variant
    gpu = smol._session(graph if graph is not None else blob, device, fp32=True,
                        priority=priority, external=external)
    if external is not None:
        external.clear()
    try:
        _case(cpu, gpu, device, 5, 2, 6)
    except BufferError:
        report["undersized_rejected"] = True
    else:
        raise RuntimeError("Insufficient KV capacity was accepted")
    reference = None
    for prefill, decode, capacity in CASES:
        case, saved = _case(cpu, gpu, device, prefill, decode, capacity, head=head)
        report["cases"].append(case)
        if not saved:
            continue
        if reference is None:
            reference = saved
        else:
            rows = [_compare(a, b) for a, b in zip(reference, saved, strict=True)]
            report["capacity_checks"].append(dict(reference=7, capacity=capacity, steps=rows,
                                                   same_bits=all(r["different"] == 0 for r in rows)))
    report["same_top1"] = all(case["same_top1"] for case in report["cases"])
    report["capacity_same_bits"] = all(c["same_bits"] for c in report["capacity_checks"])


def compare_cases(original, changed):
    """Compare final positions and all GPU logits at identical KV capacities."""
    checks, complete = [], []
    positions = 0
    for spec, a, b in zip(CASES, original, changed, strict=True):
        size = spec[1] + int(bool(spec[0]))
        for case in (a, b):
            if tuple(case[k] for k in ("prefill", "decode", "capacity")) != spec or len(case["steps"]) != size:
                raise ValueError("Inconsistent context comparison")
        for left, right in zip(a["steps"], b["steps"], strict=True):
            if any(left[k] != right[k] for k in ("position", "input_length", "cpu")):
                raise ValueError("Different context or CPU reference")
            checks.append(left["gpu"]["sha256"] == right["gpu"]["sha256"])
            complete.append(left["gpu_all_finite"] and right["gpu_all_finite"] and
                            left["gpu_all_sha256"] == right["gpu_all_sha256"])
            positions += left["input_length"]
    return dict(checked=len(checks), identical=sum(checks), positions=positions,
                full_calls_identical=sum(complete), same_bits=all(checks) and all(complete))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--shared", type=Path, help="Also test the prebuilt FP32 table-sharing graph")
    group.add_argument("--half-post", action="store_true", help="Also test scaled FP16 with post-MatMul scales")
    group.add_argument("--bf16-head", action="store_true", help="Also test the tied OpenCL high-16 table")
    group.add_argument("--d3d11-head", type=Path, help="Local D3D11 library for the tied high-16 table")
    parser.add_argument("--archive", type=Path, help="Read the high-16 variant from a verified AIMON archive")
    parser.add_argument("--priority", action="store_true", help="Use ORT priority order for both GPU sessions")
    parser.add_argument("--sha256", help="Digest of the prebuilt graph or D3D11 library")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    smol_direct.add_options(parser)
    args = parser.parse_args(argv)
    smol_direct.validate(parser, args, d3d11=args.d3d11_head)
    if (bool(args.shared or args.d3d11_head) != bool(args.sha256) or args.device < 0 or args.output.exists()
            or args.shared and args.sha256 == smol.MODEL
            or args.archive and not (args.bf16_head or args.d3d11_head)
            or args.output.is_symlink() or not args.output.parent.is_dir()):
        parser.error("Use a nonnegative device and a new report in an existing directory")
    report = dict(complete=False, model_sha256=smol.MODEL, provider=smol.gpu.PROVIDER, device=args.device,
                  ort=ort.__version__, settings=smol._settings(args.device, True), token_cycle=IDS,
                  cases=[], capacity_checks=[], optimization_accepted=False)
    if args.priority:
        report["settings"]["execution_order"] = "PRIORITY_BASED"
    try:
        blob = smol._read(args.model, 540345794, smol.MODEL)
        _probe(blob, args.device, report, priority=args.priority)
        if args.shared:
            digest = sha256()
            with args.shared.open("rb") as f:
                for data in iter(lambda: f.read(1 << 20), b""):
                    digest.update(data)
            if digest.hexdigest() != args.sha256:
                raise ValueError("Unexpected shared model SHA-256")
            variant = dict(sha256=args.sha256, cases=[], capacity_checks=[])
            _probe(blob, args.device, variant, variant=args.shared, priority=args.priority)
            report["shared"] = variant
        elif args.half_post:
            from tools.qwen4.smol_resident import build
            graph, matrices, layout = build(args.model, "half", args.device, external=True, post=True)
            variant = dict(layout=layout, cases=[], capacity_checks=[])
            _probe(blob, args.device, variant, variant=graph, priority=args.priority, external=matrices)
            report["half_post"] = variant
        elif args.bf16_head or args.d3d11_head:
            graph, matrices, table, layout = smol_direct.body(args)
            if args.d3d11_head:
                head = smol_direct.head(args, table, args.device, args.d3d11_head, report)
                api, key = "d3d11", "d3d11_head"
            else:
                from tools.qwen4.smol_bf16 import Head
                head = Head(table, args.device)
                api, key = "opencl", "bf16_head"
            del table
            layout[api] = head.info
            variant = dict(layout=layout, cases=[], capacity_checks=[])
            variant[api + "_calls"] = head.calls
            _probe(blob, args.device, variant, variant=graph, priority=args.priority, external=matrices, head=head)
            report[key] = variant
        if args.shared or args.half_post or args.bf16_head or args.d3d11_head:
            report["paired"] = compare_cases(report["cases"], variant["cases"])
            if args.bf16_head or args.d3d11_head:
                n = report["paired"]["checked"]
                if head.calls != dict(lookup=n, project=n):
                    raise ValueError("Incomplete GPU lookup or projection")
                if args.prefetch:
                    singles = sum(decode + int(prefill == 1) for prefill, decode, _ in CASES)
                    if (head.stats["combined"] != singles or head.stats["mismatches"]
                            or head.stats["hits"] + head.stats["misses"] != n
                            or head.stats["misses"] < len(CASES)):
                        raise ValueError("Forced-context GPU top-1 error")
        report["complete"] = True
        # Cross-capacity drift is a separate control from same-context parity.
        code = int(not (report["same_top1"] and (
            report["paired"]["same_bits"] if "paired" in report else report["capacity_same_bits"])))
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"Context probe failed: {exc}", file=sys.stderr)
        code = 2
    try:
        write_report(args.output, report)
    except Exception as exc:
        print(f"Cannot write report: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
