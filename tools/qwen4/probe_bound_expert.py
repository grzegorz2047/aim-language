"""DirectML control: bind verified GGUF weights once as ONNX external constants.

Exit 1 indicates a mismatch, instability or a slower series. Exit 2 indicates
execution failure. Completed comparisons remain in the report with complete=false.
"""

import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import bench_onnx_gpu25 as gpu
from tools.qwen4 import external_expert, probe_expert_gpu as expert
from tools.qwen4.atomic import write_report
from tools.qwen4.bench_experts import recorded_trace
from tools.qwen4.moe import projection


def weights(trace, layer, lib):
    """First router choice from step 0, with two independent FP32 decoders."""
    original, candidate, proof = {}, {}, {}
    idx = None
    for role, (name, ids, stride) in zip(expert.ROLES, trace.routes[0][3*layer:3*layer+3], strict=True):
        if name != f"blk.{layer}.ffn_{role}_exps.weight" or (idx is not None and idx != ids[0]):
            raise ValueError("Unexpected projection order")
        idx = ids[0]
        t = trace.tensors[name]
        offset, size = projection(t, idx)
        data = trace.read_range(offset, size)
        digest = sha256(data).hexdigest()
        if size != stride or digest != trace.digests[name, idx]:
            raise ValueError("Wrong quantized bytes")
        part = dict(shape=list(t.shape[:2][::-1]), typ=t.typ, size=size, sha256=digest)
        original[role] = expert.ggml_matrix(lib, data, part)
        candidate[role] = expert.dequantize(data, part)
        if not expert._equal(original[role], candidate[role]):
            raise ValueError("AIM and GGML decompression disagree")
        proof[role] = dict(**part, fp32_sha256=sha256(candidate[role]).hexdigest())
    return original, candidate, idx, proof


def columns(blob, batch):
    if batch == 1:
        return blob
    model = onnx.load_model_from_string(blob)
    for port in (*model.graph.input, *model.graph.output):
        port.type.tensor_type.shape.dim[1].dim_value = batch
    return model.SerializeToString()


def create(blob, constants, device, profile=None):
    if gpu.PROVIDER not in ort.get_available_providers():
        raise RuntimeError("DirectML missing")
    opt = ort.SessionOptions()
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.enable_mem_pattern = False
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if profile:
        opt.enable_profiling = True
        opt.profile_file_prefix = str(profile)
    held = external_expert.bind(opt, constants) if constants is not None else None
    s = ort.InferenceSession(blob, sess_options=opt, providers=[(gpu.PROVIDER, {"device_id": str(device)})],
                             enable_fallback=False, read_config_from_model=False)
    s.disable_fallback()
    if s.get_providers()[:1] != [gpu.PROVIDER]:
        raise RuntimeError("Unexpected provider")
    return s, held


def step(s, x):
    start = perf_counter_ns()
    y, = s.run(None, {"x": x})
    ns = perf_counter_ns() - start
    if y.dtype != np.float32 or y.shape != x.shape or not np.isfinite(y).all():
        raise ValueError("Invalid output")
    return y, ns


def profile(config, samples, directory):
    with gpu._profile_directory(directory) as tmp:
        s, held = create(*config, profile=tmp / "profile")
        try:
            out = np.stack([step(s, x)[0] for x in samples])
        finally:
            try:
                path = s.end_profiling()
            finally:
                del s, held
        return out, gpu._gpu_kernels(json.loads(Path(path).read_text("utf-8")), len(samples))


def compare(configs, samples, directory):
    (ref, k1), (candidate, k2) = [profile(c, samples, directory) for c in configs]
    changed = int(np.count_nonzero(ref.view("u4") != candidate.view("u4")))
    result = dict(kernels=[k1, k2], reference_sha256=sha256(ref).hexdigest(),
                  candidate_sha256=sha256(candidate).hexdigest(), compared=ref.size,
                  different=changed, measured_runs=0, series=[], status="mismatch")
    if changed:
        return result
    for order in ((0, 1), (1, 0), (0, 1), (1, 0)):
        sessions, setup = {}, [0, 0]
        try:
            for i in order:
                start = perf_counter_ns()
                sessions[i] = create(*configs[i])
                setup[i] = perf_counter_ns() - start
            pairs = []
            for j in range(-1, len(samples)):
                index = max(0, j)
                pair = [0, 0]
                for i in order if j % 2 == 0 else order[::-1]:
                    y, pair[i] = step(sessions[i][0], samples[index])
                    if not expert._equal(y, ref[index]):
                        result.update(status="unstable", first_failure=dict(session=i, run=j,
                                      series=len(result["series"]), sample=index))
                        return result
                if j >= 0:
                    pairs.append(pair)
                    result["measured_runs"] += 1
        finally:
            sessions.clear()
        a, b = map(median, zip(*pairs))
        result["series"].append(dict(setup_ns=setup, pairs_ns=pairs, ratio=b/a,
                                     original_ns=a, bound_ns=b))
    ratios = [r["ratio"] for r in result["series"]]
    result["status"] = ("no_warm_regression" if max(ratios) <= 1 else
                        "slower" if min(ratios) > 1 else "inconclusive")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    if (args.output.exists() or not args.output.parent.is_dir()
            or args.output.resolve().is_relative_to(args.directory.resolve())):
        parser.error("Use a new report outside the source directory.")
    runs = []
    report = dict(ort=ort.__version__, provider=gpu.PROVIDER, device=args.device,
                  synthetic_inputs=True, optimization_accepted=False, runs=runs, complete=False,
                  scope="Single SwiGLU. Warm run with host I/O, excludes graph build, decode and session setup.")
    layer = batch = None
    try:
        trace = recorded_trace(args.directory)
        libdir = expert.build_engine.library_dir()
        expert.build_engine.verify_runtime(libdir)
        lib = ctypes.CDLL(str(libdir / "ggml-base.dll"))
        for layer in (0, 8, 15):
            batch = None
            original, candidate, idx, proof = weights(trace, layer, lib)
            for batch in (1, 16):
                ref = columns(expert.graph(original, True), batch)
                small = columns(external_expert.external_graph(candidate), batch)
                samples = np.random.default_rng(expert.SEED).uniform(-.25, .25, (16, 2048, batch)).astype("f4")
                result = compare([(ref, None, args.device), (small, candidate, args.device)],
                                 samples, args.output.parent)
                runs.append(dict(layer=layer, expert=idx, batch=batch, proof=proof,
                                 inputs_sha256=sha256(samples).hexdigest(), embedded_bytes=len(ref),
                                 template_bytes=len(small), fp32_bytes=sum(w.nbytes for w in candidate.values()),
                                 **result))
                print(layer, idx, batch, result["status"], result["different"], flush=True)
        code = int(any(r["status"] != "no_warm_regression" for r in runs))
        report["complete"] = True
    except Exception as exc:
        report["error"] = dict(layer=layer, batch=batch, type=type(exc).__name__, message=str(exc))
        print(f"Bound expert probe failed: {exc}", file=sys.stderr)
        code = 2
    try:
        write_report(args.output, report)
    except Exception as exc:
        print(f"Cannot save bound expert report: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
