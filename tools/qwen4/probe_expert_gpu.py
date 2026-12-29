"""Offline Qwen4 GGUF expert probe. Synthetic FP32 SwiGLU, not LLM inference."""

import argparse
import ctypes
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aim_moe25 import ExpertStream, projection
from aim_quant24 import _split
from tools import bench_onnx_gpu25 as gpu
from tools.qwen4 import build_engine, verify


TRACE = "reference-zstd/events-0.json"
PINS = {
    TRACE: "8dc961b3cdf82b0807ae5f53a495d39a86f9242fb6cec28130f8433f62c2907f",
    "active.jsonl": "8f6ff26e7db86059c8d3794680b085a887f5c75c7edff9245aa19e96a22e8d15",
}
ROLES = ("gate", "up", "down")
MODES = ("embedded", "ready_fp32", "direct", "memory", "resident")
WIDTH = {12: 144, 13: 176}
SEED = 2505


def _pinned(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unknown trace file {path}")
    return data


def source(directory):
    """Only ranges recorded for the first expert selected for Hello, shard zero."""
    paths = [directory / verify.MODEL.format(i) for i in (1, 2)]
    tensors = verify.verify_files(paths, sample=True)
    trace = json.loads(_pinned(directory / TRACE, PINS[TRACE]))
    manifest = _pinned(directory / "active.jsonl", PINS["active.jsonl"])
    known = {(o, n): d for shard, o, n, d in map(json.loads, manifest.splitlines()) if shard == 0}
    routes = {e["source"]: e for e in trace if e["op"] == "MUL_MAT_ID"}
    indices = routes["blk.0.ffn_gate_exps.weight"]["indices"]
    index = indices[0]
    parts = {}
    for role in ROLES:
        name = f"blk.0.ffn_{role}_exps.weight"
        tensor = tensors[name]
        offset, size = projection(tensor, index)
        if (routes[name]["indices"] != indices or routes[name]["stride"] != size
                or tensor.typ not in WIDTH or (offset, size) not in known):
            raise ValueError(f"Unverified projection {name}")
        parts[role] = dict(name=name, typ=tensor.typ, shape=list(tensor.shape[:2][::-1]),
                           offset=offset, size=size, sha256=known[offset, size])
    return paths[0], tensors, dict(
        model="unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL",
        revision="e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda", shard=paths[0].name,
        header_sha256=verify.PARTS[0][2], full_shard_verified=False, trace_sha256=PINS,
        block=0, prompt="Hello", step=0, selected=indices, index=index, projections=parts)


def read_part(file, allowed, offset, size):
    # One worker, sequential invocations. No reads in unconfirmed sparse regions.
    if (offset, size) not in allowed:
        raise ValueError("Unverified GGUF range.")
    file.seek(offset)
    data = file.read(size)
    if len(data) != size:
        raise ValueError("Short GGUF range.")
    return data


def _layout(raw, part):
    rows, cols = part["shape"]
    typ = part["typ"]
    if (typ not in WIDTH or min(rows, cols) <= 0 or cols % 256
            or len(raw) != rows * cols // 256 * WIDTH[typ]):
        raise ValueError("Invalid Q4_K or Q5_K projection layout.")
    return rows, cols, typ


def dequantize(raw, part):
    """GGUF ne[0] varies fastest. Reuse AIM's K-block unpacking, then d*scale*q - dmin*min."""
    rows, cols, typ = _layout(raw, part)
    blocks = rows * cols // 256
    meta, codes = _split(raw, typ, blocks)
    header = meta.T.copy()
    d = header[:, :4].view("<f2").astype(np.float32)
    a, b, c = header[:, 4:8], header[:, 8:12], header[:, 12:16]
    scale = np.hstack((a & 63, (c & 15) | ((a >> 6) << 4)))
    minimum = np.hstack((b & 63, (c >> 4) | ((b >> 6) << 4)))
    out = np.empty((blocks, 8, 32), dtype=np.float32)
    np.multiply(codes.transpose(2, 0, 1), (d[:, :1] * scale)[:, :, None], out=out)
    out -= (d[:, 1:] * minimum)[:, :, None]
    return out.reshape(rows, cols)


def ggml_matrix(lib, raw, part):
    """Independent reference from the pinned GGML library, without the AIM unpacker."""
    rows, cols, typ = _layout(raw, part)
    decode = getattr(lib, f"dequantize_row_q{typ - 8}_K")
    decode.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int64]
    decode.restype = None
    out = np.empty((rows, cols), dtype=np.float32)
    decode(raw, out.ctypes.data, out.size)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite GGML weights.")
    return out


def graph(weights, embedded):
    """Keep the same SwiGLU expression for any subset of embedded weights."""
    if isinstance(embedded, bool):
        embedded = ROLES if embedded else ()
    if set(embedded) - set(ROLES):
        raise ValueError("Unknown embedded projection")
    port = helper.make_tensor_value_info
    width = weights["gate"].shape[1]
    inputs = [port("x", T.FLOAT, [width, 1])]
    initial = []
    for key in ROLES:
        if key in embedded:
            initial.append(numpy_helper.from_array(weights[key], key))
        else:
            inputs.append(port(key, T.FLOAT, weights[key].shape))
    nodes = [
        helper.make_node("MatMul", ["gate", "x"], ["g"]),
        helper.make_node("MatMul", ["up", "x"], ["u"]),
        helper.make_node("Sigmoid", ["g"], ["s"]),
        helper.make_node("Mul", ["g", "s"], ["activated"]),
        helper.make_node("Mul", ["activated", "u"], ["hidden"]),
        helper.make_node("MatMul", ["down", "hidden"], ["output"]),
    ]
    g = helper.make_graph(nodes, "expert", inputs, [port("output", T.FLOAT, [width, 1])], initial)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def load(stream, info):
    i = info["index"]
    return {role: stream.load(p["name"], [i], p["size"])[i]
            for role, p in info["projections"].items()}


def _session(blob, device, tmp=None, *, disable_optimizations=False):
    if device is not None:
        return gpu.session(blob, device, tmp, disable_optimizations=disable_optimizations)
    opt = ort.SessionOptions()
    if disable_optimizations:
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    return ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"])


def _profile(blob, device, feed, directory, *, disable_optimizations=False):
    with gpu._profile_directory(directory) as tmp:
        s = _session(blob, device, tmp / "trace", disable_optimizations=disable_optimizations)
        try:
            s.run(None, feed)
        finally:
            try:
                path = s.end_profiling()
            finally:
                del s
        return gpu._gpu_kernels(json.loads(Path(path).read_text("utf8")), 1)


def _equal(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(a.view(np.uint32), b.view(np.uint32)))


def update_errors(stats, reference, output):
    """Finite FP32 only. Even a single bit disqualifies a variant."""
    def ordered(a):
        bits = a.view(np.uint32).astype(np.int64)
        return np.where(bits >= 0x80000000, -(bits & 0x7fffffff), bits)

    ref = reference.astype(np.float64)
    absolute = np.abs(output.astype(np.float64) - ref)
    # Relative error is undefined at zero. Count these cases separately.
    relative = np.divide(absolute, np.abs(ref), out=np.zeros_like(ref), where=ref != 0)
    ulps = np.abs(ordered(reference) - ordered(output))
    for label, distances, cast in (("max_absolute", absolute, float),
                                    ("max_relative_nonzero", relative, float),
                                    ("max_ulp", ulps, int)):
        i = distances.argmax()
        value = cast(distances.flat[i])
        if label not in stats or value > stats[label]:
            stats[label] = value
            stats[label + "_pair"] = [float(ref.flat[i]), float(output.flat[i])]
    n = np.count_nonzero((ref == 0) & (output != 0))
    stats["nonzero_for_zero"] = stats.get("nonzero_for_zero", 0) + int(n)


def process_bytes():
    """Whole process, including the other sessions. These are not GPU allocation counters."""
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak_ws", ctypes.c_size_t), ("ws", ctypes.c_size_t),
                    ("quota", ctypes.c_size_t * 4), ("commit", ctypes.c_size_t),
                    ("peak_commit", ctypes.c_size_t), ("private", ctypes.c_size_t)]

    dll = ctypes.WinDLL("kernel32", use_last_error=True)
    dll.GetCurrentProcess.restype = ctypes.c_void_p
    c = Counters()
    c.cb = ctypes.sizeof(c)
    if not dll.K32GetProcessMemoryInfo(ctypes.c_void_p(dll.GetCurrentProcess()), ctypes.byref(c), c.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return dict(working_set=c.ws, private=c.private, peak_working_set=c.peak_ws, peak_commit=c.peak_commit)


def build_resident(create, info, original, reference, embedded, device, *, disable_optimizations=False):
    """First access only. Reconstruct the embedded graph with no use of GGML as data source."""
    start = perf_counter_ns()
    with create() as stream:
        raw = load(stream, info)
    loaded = perf_counter_ns()
    weights = {k: dequantize(raw[k], part) for k, part in info["projections"].items()}
    decoded = perf_counter_ns()
    blob = graph(weights, True)
    built = perf_counter_ns()
    if blob != embedded or any(raw[k] != original[k] or not _equal(reference[k], weights[k])
                               for k in ROLES):
        raise ValueError("Reconstructed resident graph is not identical to the GGML reference.")
    digest = sha256(blob).hexdigest()
    checked = perf_counter_ns()
    session = _session(blob, device, disable_optimizations=disable_optimizations)
    ready = perf_counter_ns()
    return session, dict(graph_sha256=digest, identical_to_embedded=True,
                         gguf_bytes=sum(map(len, raw.values())), graph_bytes=len(blob),
                         fp32_weight_bytes=sum(a.nbytes for a in weights.values()),
                         stream_stats=stream.stats(), stream_ns=loaded-start, dequant_ns=decoded-loaded,
                         build_ns=built-decoded, verify_ns=checked-built, session_ns=ready-checked,
                         setup_ns=ready-start)


def trial(session, x, mode, streams, parts, reference, original):
    start = perf_counter_ns()
    if mode in streams:
        raw = load(streams[mode], parts)
        loaded = perf_counter_ns()
        weights = {k: dequantize(raw[k], part) for k, part in parts["projections"].items()}
        ready = perf_counter_ns()
    else:
        loaded = ready = start
        weights = reference if mode == "ready_fp32" else {}
    out, = session.run(None, {"x": x, **weights})
    end = perf_counter_ns()
    # These independent comparisons are outside the timed interval. ExpertStream
    # still validates SHA-256 on every direct read, inside stream_ns.
    if mode in streams and any(raw[k] != original[k] or not _equal(reference[k], weights[k])
                               for k in ROLES):
        raise ValueError(f"Changed projection in {mode}.")
    if out.dtype != np.float32 or out.shape != x.shape or not np.isfinite(out).all():
        raise ValueError("Invalid output.")
    return out, dict(stream_ns=loaded-start, dequant_ns=ready-loaded,
                     ort_host_io_ns=end-ready, total_ns=end-start, check_ns=perf_counter_ns()-end)


def fp64_reference(weights, samples):
    """Evaluate the same finite inputs and decoded FP32 weights in double precision."""
    x = samples[:, :, 0].astype(np.float64).T
    gate = weights["gate"].astype(np.float64) @ x
    up = weights["up"].astype(np.float64) @ x
    # Stable sigmoid for large negative activations.
    e = np.exp(-np.abs(gate))
    sigmoid = np.where(gate >= 0, 1 / (1 + e), e / (1 + e))
    return (weights["down"].astype(np.float64) @ (gate * sigmoid * up)).T[:, :, None]


def fp64_errors(ref, out):
    delta = ref - out
    rms_reference = float(np.sqrt(np.mean(ref ** 2)))
    rms_error = float(np.sqrt(np.mean(delta ** 2)))
    return dict(max_abs=float(np.max(np.abs(delta))), rms_reference=rms_reference,
                rms_error=rms_error, relative_rms=rms_error / rms_reference if rms_reference else None)


def hybrid_checks(weights, samples, directory, device, *, disable_optimizations=False):
    """Vary only which projections are constants. Do not expose intermediate outputs."""
    def run(blob, feed):
        session = _session(blob, device, disable_optimizations=disable_optimizations)
        try:
            values = np.stack([session.run(None, dict(x=x, **feed))[0] for x in samples])
        finally:
            del session
        if values.shape != samples.shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError("Invalid hybrid output")
        return values

    reference64 = fp64_reference(weights, samples)
    results = []
    all_fixed = (1 << len(ROLES)) - 1
    for mask in range(all_fixed, -1, -1):
        fixed = tuple(k for i, k in enumerate(ROLES) if mask & (1 << i))
        feed = {k: weights[k] for k in ROLES if k not in fixed}
        blob = graph(weights, fixed)
        kernels = None
        if device is not None:
            kernels = _profile(blob, device, dict(x=samples[0], **feed), directory,
                               disable_optimizations=disable_optimizations)
        values = run(blob, feed)
        if mask == all_fixed:
            reference = values
        errors = {}
        update_errors(errors, reference, values)
        different = np.count_nonzero(values.view("u4") != reference.view("u4"))
        results.append(dict(fixed=fixed, dynamic=list(feed), kernels=kernels,
                            vs_fp64=fp64_errors(reference64, values),
                            fixed_weight_bytes=sum(weights[k].nbytes for k in fixed),
                            input_weight_bytes=sum(w.nbytes for w in feed.values()),
                            graph_sha256=sha256(blob).hexdigest(), output_sha256=sha256(values).hexdigest(),
                            compared=values.size, different=int(different), errors=errors))
        if mask in (all_fixed, 0):
            repeated = run(blob, feed)
            changed = np.count_nonzero(repeated.view("u4") != values.view("u4"))
            results[-1]["repeat"] = dict(different=int(changed), output_sha256=sha256(repeated).hexdigest())
    return results


def evaluate(file, tensors, info, directory, device, *, disable_optimizations=False, hybrid=False):
    parts, idx = info["projections"], info["index"]
    expected = {(p["offset"], p["size"]): p["sha256"] for p in parts.values()}
    reader = partial(read_part, file, expected)
    libdir = build_engine.library_dir()
    build_engine.verify_runtime(libdir)
    lib = ctypes.CDLL(str(libdir / "ggml-base.dll"))
    raw, weights = {}, {}
    for name, part in parts.items():
        value = raw[name] = reader(part["offset"], part["size"])
        if sha256(value).hexdigest() != part["sha256"]:
            raise ValueError(f"Bad GGUF digest for {name}.")
        ref = weights[name] = ggml_matrix(lib, value, part)
        if not _equal(ref, dequantize(value, part)):
            raise ValueError(f"GGML and AIM FP32 bits differ for {name}.")
        part["fp32_sha256"] = sha256(ref).hexdigest()

    blobs = {k: graph(weights, k == "embedded") for k in ("embedded", "dynamic")}
    rng = np.random.default_rng(SEED)
    samples = rng.uniform(-0.25, 0.25, (16, weights["gate"].shape[1], 1)).astype("f4")
    report = dict(source=info, seed=SEED, inputs_sha256=sha256(samples).hexdigest(),
                  graph_optimization_level=("ORT_DISABLE_ALL" if disable_optimizations
                                            else ort.SessionOptions().graph_optimization_level.name),
                  synthetic_inputs=True, scope="single FP32 SwiGLU, dequantized GGUF, no router or LLM",
                  provider=gpu.PROVIDER if device is not None else "CPUExecutionProvider",
                  device=device, ort=ort.__version__, ggml=build_engine.REVISION,
                  ggml_base_sha256=build_engine.DLLS["ggml-base.dll"],
                  fp32_weights_bitwise_equal=True, weights_bytes=sum(a.nbytes for a in weights.values()),
                  graphs={k: sha256(v).hexdigest() for k, v in blobs.items()},
                  timing="warm, ns, stream includes direct SHA-256, ORT includes host I/O, checks outside total",
                  optimization_accepted=False, kernels={}, series=[])
    if device is not None:
        for key, blob in blobs.items():
            feed = {"x": samples[0]}
            if key == "dynamic":
                feed.update(weights)
            report["kernels"][key] = _profile(blob, device, feed, directory,
                                              disable_optimizations=disable_optimizations)
        report["kernel_note"] = (
            "The same kernel labels can hide different fused arithmetic and weight layouts."
            if report["kernels"]["embedded"] == report["kernels"]["dynamic"] else
            "Kernel labels differ between embedded and dynamic weights. Profiles do not isolate the cause.")
    sessions = {}
    for key, blob in blobs.items():
        start = perf_counter_ns()
        sessions[key] = _session(blob, device, disable_optimizations=disable_optimizations)
        report[key+"_session_ns"] = perf_counter_ns()-start
    create = partial(ExpertStream, tensors, read_range=reader, workers=1, mode="direct",
                     digests={(p["name"], idx): p["sha256"] for p in parts.values()})
    capacity = sum(p["size"] for p in parts.values())
    resident = report["resident"] = dict(
        scope="One extra session holding embedded FP32 weights. No cross-expert eviction.",
        memory_note="Logical sizes overlap. Process snapshots include all sessions and OS effects, not VRAM.",
        cold_note="First access in this process after preflight. File and driver caches may already be warm.",
        profiling="Same bytes and provider configuration as embedded, no extra profiling session.",
        calls=0, sessions_created=0)
    with create() as direct, create(memory_bytes=capacity) as memory:
        streams = dict(direct=direct, memory=memory)
        output_differences = {k: 0 for k in MODES[1:]}
        errors = report["errors_vs_embedded_including_warmup"] = {k: {} for k in MODES[1:]}
        output_hashes = {k: sha256() for k in MODES}
        def measure(x, order):
            result, times = {}, {}
            for key in order:
                cold = key == "resident" and key not in sessions
                if cold:
                    resident["process_before"] = process_bytes()
                    start_cold = perf_counter_ns()
                    sessions[key], setup = build_resident(
                        create, info, raw, weights, blobs["embedded"], device,
                        disable_optimizations=disable_optimizations)
                    resident["sessions_created"] += 1
                    resident["setup"] = setup
                    report["graphs"][key] = setup["graph_sha256"]
                s = sessions[key if key in ("embedded", "resident") else "dynamic"]
                result[key], times[key] = trial(s, x, key, streams, info, weights, raw)
                if key == "resident":
                    resident["calls"] += 1
                if cold:
                    resident["cold_through_first_result_ns"] = perf_counter_ns()-start_cold
                    resident["process_after_first"] = process_bytes()
            start = perf_counter_ns()
            for key, output in result.items():
                output_hashes[key].update(output)
            for key in output_differences:
                update_errors(errors[key], result["embedded"], result[key])
                output_differences[key] += int(np.count_nonzero(
                    result[key].view("u4") != result["embedded"].view("u4")))
            if not all(_equal(result[key], result["ready_fp32"]) for key in streams):
                raise ValueError("Dynamic graph changes output depending on source of identical weights.")
            return dict(modes=times, output_check_ns=perf_counter_ns()-start)

        report["warmup"] = measure(samples[0], MODES)
        report["after_warmup"] = {k: v.stats() for k, v in streams.items()}
        for series in range(4):
            records = []
            for i, x in enumerate(samples):
                j = (series+i) % len(MODES)
                order = MODES[j:] + MODES[:j]
                records.append(measure(x, order if series % 2 == 0 else order[::-1]))
            summary = {k: {field: median(row["modes"][k][field] for row in records)
                           for field in records[0]["modes"][k]} for k in MODES}
            report["series"].append(dict(medians=summary, samples=records))
        report["stream_stats_including_warmup"] = {k: v.stats() for k, v in streams.items()}
        resident["process_after_reuse"] = process_bytes()
        if memory.stats()["hits"] != 3 * len(samples) * 4 or direct.stats()["hits"]:
            raise ValueError("Unexpected LRU hit counts.")
    del sessions["resident"]
    resident["process_after_release"] = process_bytes()
    report["output_elements_per_mode_including_warmup"] = (4 * len(samples) + 1) * samples.shape[1]
    report["output_sha256_including_warmup"] = {k: h.hexdigest() for k, h in output_hashes.items()}
    report["bitwise_equal_to_embedded"] = {k: n == 0 for k, n in output_differences.items()}
    report["different_elements_vs_embedded_including_warmup"] = output_differences
    report["status"] = "mismatch" if any(output_differences.values()) else "bitwise_equal"
    if hybrid:
        sessions.clear()
        variants = hybrid_checks(weights, samples, directory, device,
                                 disable_optimizations=disable_optimizations)
        report["hybrid_per_unique_input"] = variants
        if any(v["different"] or v.get("repeat", {}).get("different") for v in variants):
            report["status"] = "mismatch"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Local verified sparse Hello sample from dev3")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--hybrid", action="store_true",
                        help="Also test all 8 choices of embedded gate, up and down projections.")
    parser.add_argument("--disable-optimizations", action="store_true",
                        help="Set ORT_DISABLE_ALL for all profiling and measurement sessions.")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--device", type=int, default=0, help="DirectML device index")
    choice.add_argument("--cpu-check", action="store_true", help="CPU correctness rehearsal only")
    args = parser.parse_args(argv)
    if args.report.exists() or args.report.is_symlink() or not args.report.parent.is_dir():
        parser.error("Choose a new report in an existing directory.")
    try:
        path, tensors, info = source(args.directory)
        with path.open("rb", buffering=0) as file:
            result = evaluate(file, tensors, info, args.report.parent, None if args.cpu_check else args.device,
                              disable_optimizations=args.disable_optimizations, hybrid=args.hybrid)
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
    except Exception as exc:
        parser.error(str(exc))
    print(result["provider"], result["status"], "expert", info["index"], args.report)
    return 0 if result["status"] == "bitwise_equal" else 1


if __name__ == "__main__":
    raise SystemExit(main())
