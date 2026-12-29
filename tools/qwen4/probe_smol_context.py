"""Compare shared DirectML KV with a dynamic CPU cache at fixed token positions.

Every case starts with fresh buffers in the same two sessions. Inputs never
depend on predicted IDs. Only the last position of each call is compared.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import probe_smol_generation as smol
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


def _case(cpu, gpu, device, prefill, decode, capacity):
    if prefill + decode > capacity:
        raise BufferError("KV capacity is smaller than the requested context")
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
        actual, result = _describe(smol._shared_step(gpu, shared_feed, shared), length)
        rows.append(dict(position=end-1, input_length=length, cpu=ref, gpu=result,
                         same_top1=ref["top1"] is not None and ref["top1"] == result["top1"],
                         **_compare(expected, actual)))
        if prefill == 5:
            saved.append(actual)
        start = end
    return dict(prefill=prefill, decode=decode, capacity=capacity, steps=rows,
                same_top1=all(r["same_top1"] for r in rows),
                max_abs=max((r["max_abs"] for r in rows if r["max_abs"] is not None), default=None)), saved


def _probe(blob, device, report):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    cpu = ort.InferenceSession(blob, sess_options=options, providers=[smol.CPU],
                               enable_fallback=False, read_config_from_model=False)
    gpu = smol._session(blob, device, fp32=True)
    try:
        _case(cpu, gpu, device, 5, 2, 6)
    except BufferError:
        report["undersized_rejected"] = True
    else:
        raise RuntimeError("Insufficient KV capacity was accepted")
    reference = None
    for prefill, decode, capacity in CASES:
        case, saved = _case(cpu, gpu, device, prefill, decode, capacity)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.device < 0 or args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()):
        parser.error("Use a nonnegative device and a new report in an existing directory")
    report = dict(complete=False, model_sha256=smol.MODEL, provider=smol.gpu.PROVIDER, device=args.device,
                  ort=ort.__version__, settings=smol._settings(args.device, True), token_cycle=IDS,
                  cases=[], capacity_checks=[], optimization_accepted=False)
    try:
        _probe(smol._read(args.model, 540345794, smol.MODEL), args.device, report)
        report["complete"] = True
        code = int(not (report["same_top1"] and report["capacity_same_bits"]))
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"Context probe failed: {exc}", file=sys.stderr)
        code = 2
    write_report(args.output, report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
