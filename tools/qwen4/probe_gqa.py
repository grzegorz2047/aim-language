"""Isolate SmolLM2's 9:3 GroupQueryAttention with synthetic FP32 Q=0.

The expected causal output is a prefix mean of V, repeated for each group of
three query heads. A softmax reduction can round differently from this mean.
The varying case uses distinct nonzero K to detect missing writes to the KV cache.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper, TensorProto as T
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import bench_onnx_gpu25 as gpu
from tools.qwen4 import dml_options as dml
from tools.qwen4.atomic import write_report


_OP = "GroupQueryAttention"
_CASES = ("empty", "prefix", "omitted", "shared")


def graph(rank, past):
    """Rank 2 matches the exported mask subgraph. Rank 1 is the vector control."""
    if rank not in (1, 2):
        raise ValueError("Expected seqlens_k rank 1 or 2")
    port = helper.make_tensor_value_info
    inputs = [port("query", T.FLOAT, ["B", "S", 576]), port("key", T.FLOAT, ["B", "S", 192]),
              port("value", T.FLOAT, ["B", "S", 192])]
    if past:
        inputs.extend(port(k, T.FLOAT, ["B", 3, "P", 64]) for k in ("past_key", "past_value"))
    inputs.extend([port("seqlens_k", T.INT32, ["B", 1] if rank == 2 else ["B"]),
                   port("total_sequence_length", T.INT32, [])])
    outputs = [port("output", T.FLOAT, ["B", "S", 576])]
    outputs.extend(port(k, T.FLOAT, ["B", 3, "T", 64]) for k in ("present_key", "present_value"))
    node = helper.make_node(_OP, ["query", "key", "value", "past_key" if past else "",
                                 "past_value" if past else "", "seqlens_k", "total_sequence_length", "", ""],
                            [o.name for o in outputs], domain="com.microsoft", name=_OP,
                            num_heads=9, kv_num_heads=3, scale=.125, local_window_size=-1, softcap=0.,
                            do_rotary=0, rotary_interleaved=0)
    model = helper.make_model(helper.make_graph([node], "gqa", inputs, outputs), ir_version=9,
                              opset_imports=[helper.make_opsetid("", 14), helper.make_opsetid("com.microsoft", 1)])
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _cpu(blob):
    opt = ort.SessionOptions()
    opt.enable_mem_pattern = False
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    return ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"],
                                enable_fallback=False, read_config_from_model=False)


def _bound(session, state, feed, n):
    binding = session.io_binding()
    for name, value in feed.items():
        binding.bind_cpu_input(name, value)
    binding.bind_output("output", "cpu")
    for role, buffer in state.items():
        binding.bind_ortvalue_input("past_" + role, buffer)
        binding.bind_ortvalue_output("present_" + role, buffer)
    session.run_with_iobinding(binding)
    y, pk, pv = binding.copy_outputs_to_cpu()
    shape = (1, 3, int(feed["total_sequence_length"]), 64)
    if pk.shape != shape or pv.shape != shape:
        raise ValueError("Shared KV capacity changed")
    # Inspect the live prefix only. The next step uses the same bound storage.
    return y, pk[:, :, :n], pv[:, :, :n]


def sequence(session, rank, cache, varying, steps, *, device=None):
    """Return each run and its oracle. The next step always takes this session's own KV."""
    if cache not in _CASES or rank not in (1, 2) or not 1 <= steps <= 64:
        raise ValueError("Invalid GQA case")
    start = int(cache == "prefix")
    length = steps + start
    heads = np.arange(1, 4, dtype="f4").reshape(1, 3, 1, 1)
    values = np.broadcast_to(heads, (1, 3, length, 64)).copy()
    keys = np.zeros_like(values)
    if varying:
        positions = np.arange(length, dtype="f4")[None, None, :, None]
        lanes = np.arange(64, dtype="f4") / 64
        values *= 2 * positions + 1
        values += lanes
        keys[:] = -(heads + 4 * positions + lanes)
    means = values.cumsum(axis=2, dtype="f8") / np.arange(1, length + 1)[None, None, :, None]
    means = means.astype("f4").repeat(3, axis=1).transpose(0, 2, 1, 3).reshape(1, length, 576)
    pk = keys[:, :, :start].copy()
    pv = values[:, :, :start].copy()
    if cache == "shared":
        capacity = max(16, steps)
        backend, index = ("cpu", 0) if device is None else ("dml", device)
        state = {role: ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 3, capacity, 64), "f4"), backend, index)
                 for role in ("key", "value")}
    runs = []
    for pos in range(start, length):
        # Without past inputs run each causal prefix from scratch.
        first = 0 if cache == "omitted" else pos
        n = pos + 1
        k, v = (a[:, :, first:n].transpose(0, 2, 1, 3).reshape(1, n - first, 192).copy()
                for a in (keys, values))
        feed = dict(query=np.zeros((1, n - first, 576), "f4"), key=k, value=v,
                    seqlens_k=np.array([pos], "i4").reshape((1,) * rank),
                    total_sequence_length=np.array(n, "i4"))
        if cache == "shared":
            feed["total_sequence_length"] = np.array(capacity, "i4")
            y, pk, pv = _bound(session, state, feed, n)
        else:
            if cache != "omitted":
                feed.update(past_key=pk, past_value=pv)
            y, pk, pv = session.run(None, feed)
        expected = means[:, first:n], keys[:, :, :n], values[:, :, :n]
        for name, a, ref in zip(("output", "key", "value"), (y, pk, pv), expected, strict=True):
            if a.shape != ref.shape or a.dtype != np.float32:
                raise ValueError(f"{name} pos={pos} returned {a.shape} {a.dtype}")
        runs.append((pos, (y.copy(), pk.copy(), pv.copy()), expected))
    return runs


def _different(a, b):
    return int(np.count_nonzero(a.view("u4") != b.view("u4")))


def _error(a, ref):
    finite = np.isfinite(a)
    return float(np.max(np.abs(a[finite].astype("f8") - ref[finite]))) if finite.any() else None


def _scalar(a):
    return float(a) if np.isfinite(a) else None


def compare(reference, measured):
    rows = []
    for (pos, cpu, expected), (other, actual, _) in zip(reference, measured, strict=True):
        if pos != other:
            raise ValueError("Mismatched GQA positions")
        row = dict(pos=pos)
        for name, a, b, truth in zip(("output", "key", "value"), actual, cpu, expected, strict=True):
            row[name] = dict(different_cpu=_different(a, b), different_math=_different(a, truth),
                             cpu_different_math=_different(b, truth), elements=a.size,
                             nan=int(np.isnan(a).sum()), inf=int(np.isinf(a).sum()),
                             cpu_nonfinite=int((~np.isfinite(b)).sum()), max_abs_math=_error(a, truth))
        y, ref, mean = (a[0][-1, -64:] for a in (actual[0], cpu[0], expected[0]))
        row["last_query_head"] = dict(index=8, kv_head=2, first_lane=_scalar(y[0]),
                                      cpu=_scalar(ref[0]), mean=float(mean[0]),
                                      different_cpu=_different(y, ref), max_abs_math=_error(y, mean))
        rows.append(row)
    if not rows:
        raise ValueError("Missing GQA measurements")
    def good(row):
        for name in ("output", "key", "value"):
            part = row[name]
            if part["different_cpu"] or part["nan"] or part["inf"] or part["cpu_nonfinite"]:
                return False
            if name != "output" and part["different_math"]:
                return False
        return True
    first = next((r["pos"] for r in rows if not good(r)), None)
    return dict(exact_cpu_and_kv=first is None, first_difference=first, results=rows)


def placement(events, steps):
    runs = [e for e in events if e.get("cat") == "Session" and e["name"] == "model_run"]
    nodes = [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    compute = [n for n in nodes if not n["args"].get("op_name", "").startswith("Memcpy")]
    if (len(runs) != steps or len(compute) != steps or any(
            n["args"].get("provider") != gpu.PROVIDER or n["args"].get("op_name") != _OP for n in compute)):
        raise RuntimeError("Expected exactly one DirectML GroupQueryAttention per step")
    for run, node in zip(sorted(runs, key=lambda e: e["ts"]), sorted(compute, key=lambda e: e["ts"])):
        if not (run["ts"] <= node["ts"] <= node["ts"] + node["dur"] <= run["ts"] + run["dur"]):
            raise RuntimeError("GQA outside its expected model_run")
    return dict(dml_gqa=len(compute), copies=len(nodes) - len(compute),
                kernels=sorted({n["name"] for n in compute}))


def _profile(blob, args, device, no_meta, directory):
    with gpu._profile_directory(directory) as tmp:
        s = dml._session(blob, device, "true" if no_meta else "false", True, tmp / "trace")
        try:
            runs = sequence(s, *args, device=device)
        finally:
            try:
                trace = s.end_profiling()
            finally:
                del s
        proof = placement(json.loads(Path(trace).read_text("utf8")), len(runs))
    return runs, proof


def probe(device, steps, directory):
    report = dict(ort=ort.__version__, provider=gpu.PROVIDER, device=device, steps=steps,
                  optimization_accepted=False, graph_optimization="ORT_DISABLE_ALL",
                  disable_graph_fusion=True, synthetic=True, cases=[], shared_capacity=max(16, steps),
                  scope="Q=0. Constant K=0, V=head+1. Varying K=-(head+1+4*position+lane/64), "
                        "V=(head+1)*(2*position+1)+lane/64. "
                        "Prefix seeds one token. Omitted recomputes full prefixes. "
                        "Shared binds past and present to the same OrtValue per role and checks live KV. "
                        "Bitwise CPU control and independent mathematical means.")
    report["metacommand_control"] = dml.metacommand_control(graph(2, True), device)
    for rank in (2, 1):
        for cache in _CASES:
            blob = graph(rank, cache != "omitted")
            for varying in (False, True):
                args = rank, cache, varying, steps
                reference = sequence(_cpu(blob), *args)
                for no_meta in (False, True):
                    case = dict(seqlens_rank=rank, cache=cache, varying=varying, disable_metacommands=no_meta)
                    report["cases"].append(case)
                    try:
                        measured, proof = _profile(blob, args, device, no_meta, directory)
                        case.update(placement=proof, **compare(reference, measured))
                    except Exception as exc:
                        case.update(error=dict(type=type(exc).__name__, message=str(exc)))
    report["complete"] = all("error" not in c for c in report["cases"])
    report["all_exact_cpu_and_kv"] = all(c.get("exact_cpu_and_kv", False) for c in report["cases"])
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--steps", type=int, default=9)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if (not 9 <= args.steps <= 64 or args.device < 0 or args.output.exists() or args.output.is_symlink()
            or not args.output.parent.is_dir()):
        p.error("Expected 9..64 steps, a nonnegative device and a new report path")
    try:
        report = probe(args.device, args.steps, args.output.parent)
    except Exception as exc:
        report = dict(complete=False, optimization_accepted=False,
                      error=dict(type=type(exc).__name__, message=str(exc)))
    try:
        write_report(args.output, report)
    except Exception as exc:
        print(f"Cannot write report: {exc}", file=sys.stderr)
        return 2
    if not report["complete"]:
        return 2
    return 0 if report["all_exact_cpu_and_kv"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
