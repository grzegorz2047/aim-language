"""Separate numerical effects of DirectML fusion, metacommands and weight placement.

A diagnostic only. Every configuration runs in a separate process. Each
inference is profiled, including independent repeat sessions. No timing claims.
Exit 1 indicates different bits. Exit 2 indicates execution failure. Completed
workers remain in the report with complete=false if a later worker fails.
"""

import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import dml_options as dml
from tools.qwen4 import probe_expert_gpu as expert
from tools.qwen4.atomic import write_report


def inputs(directory):
    path, _, info = expert.source(directory)
    libdir = expert.build_engine.library_dir()
    expert.build_engine.verify_runtime(libdir)
    lib = ctypes.CDLL(str(libdir / "ggml-base.dll"))
    weights = {}
    with path.open("rb", buffering=0) as f:
        for role, part in info["projections"].items():
            f.seek(part["offset"])
            data = f.read(part["size"])
            if sha256(data).hexdigest() != part["sha256"]:
                raise ValueError(f"Unverified {role} projection")
            w = expert.dequantize(data, part)
            if not expert._equal(expert.ggml_matrix(lib, data, part), w):
                raise ValueError(f"GGML and AIM disagree on {role}")
            weights[role] = w
            part["fp32_sha256"] = sha256(w).hexdigest()
    return info, weights


def graph(w, batch, transpose, fixed):
    rows, cols = w.shape
    if transpose:
        weight, xshape, yshape = np.ascontiguousarray(w.T), (batch, cols), (batch, rows)
        args = ["x", "w"]
    else:
        weight, xshape, yshape = w, (cols, batch), (rows, batch)
        args = ["w", "x"]
    port = helper.make_tensor_value_info
    inputs = [port("x", T.FLOAT, xshape)]
    constants = []
    if fixed:
        constants.append(numpy_helper.from_array(weight, "w"))
    else:
        inputs.append(port("w", T.FLOAT, weight.shape))
    node = helper.make_node("MatMul", args, ["y"])
    g = helper.make_graph([node], "projection", inputs, [port("y", T.FLOAT, yshape)], constants)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model.SerializeToString(), weight, yshape


def projection(w, x, batch, transpose, fixed, run):
    """x has one vector per row. Only reshape the result after the isolated op."""
    if len(x) % batch or w.shape[1] != x.shape[1]:
        raise ValueError("Invalid input shape or incomplete batch")
    blob, weight, yshape = graph(w, batch, transpose, fixed)
    feeds = []
    for i in range(0, len(x), batch):
        chunk = x[i:i+batch]
        feed = {"x": np.ascontiguousarray(chunk if transpose else chunk.T)}
        if not fixed:
            feed["w"] = weight
        feeds.append(feed)
    results, kernels = run(blob, feeds, output_shape=yshape)
    if not transpose:
        results = results.transpose(0, 2, 1)
    return np.ascontiguousarray(results.reshape(len(x), w.shape[0])), kernels


def cases(w):
    rows, cols = w.shape
    rng = np.random.default_rng(expert.SEED)
    values = rng.integers(-8, 9, size=w.shape).astype("f4")
    integers = rng.integers(-8, 9, size=(16, cols)).astype("f4")
    values[0] = integers[0] = 8
    if cols * 64 >= 2**24:
        raise ValueError("Integer sums could exceed exact FP32 range")
    yield "integers", values, integers, (integers.astype("i8") @ values.astype("i8").T).astype("f8")
    index = np.linspace(0, cols-1, 16, dtype=int)
    unit = np.zeros((16, cols), "f4")
    unit[np.arange(16), index] = 1
    yield "unit", w, unit, w[:, index].T.astype("f8")
    x = np.random.default_rng(expert.SEED).uniform(-.25, .25, (16, cols)).astype("f4")
    yield "real_weights", w, x, x.astype("f8") @ w.astype("f8").T


def differences(a, b):
    if a.shape != b.shape or a.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError("Incompatible FP32 results")
    return int(np.count_nonzero(a.view("u4") != b.view("u4")))


def run_matrix(weights, run):
    variants = []
    for role, w in weights.items():
        for case, matrix, x, ref in cases(w):
            for transpose in (False, True):
                for batch in (1, 16):
                    for fixed in (True, False):
                        args = matrix, x, batch, transpose, fixed, run
                        out, kernels = projection(*args)
                        repeat, _ = projection(*args)
                        if fixed:
                            matched = out
                            if not transpose and batch == 1:
                                original = out
                        variants.append(dict(role=role, case=case, transpose=transpose, batch=batch,
                            fixed=fixed, kernels=kernels, compared=out.size, sha256=sha256(out).hexdigest(),
                            vs_fp64=expert.fp64_errors(ref, out), changed_vs_paired_fixed=differences(out, matched),
                            changed_vs_original=differences(out, original), repeat_changed=differences(out, repeat),
                            exact_control_mismatches=(int(np.count_nonzero(out != ref))
                                                      if case != "real_weights" else None)))
    return variants


def repeat_batches(weights, run, repeats=8):
    """Keep inputs and one session unchanged for each group of repeats."""
    rows = []
    for role, w in weights.items():
        x = np.random.default_rng(expert.SEED).uniform(-.25, .25, (16, w.shape[1])).astype("f4")
        for fixed in (True, False):
            for transpose in (False, True):
                samples, kernels = projection(w, np.tile(x, (repeats, 1)), 16, transpose, fixed, run)
                groups = samples.reshape(repeats, 16, w.shape[0])
                rows.append(dict(role=role, fixed=fixed, transpose=transpose, kernels=kernels,
                                 compared=groups[0].size, digests=[sha256(y).hexdigest() for y in groups],
                                 changed_vs_first=[differences(groups[0], y) for y in groups[1:]]))
    return rows


def run_swiglu(weights, run, fusion_off):
    x = np.random.default_rng(expert.SEED).uniform(-.25, .25, (16, weights["gate"].shape[1], 1)).astype("f4")
    ref = expert.fp64_reference(weights, x)
    variants = []
    for fixed in (True, False):
        blob = expert.graph(weights, fixed)
        feeds = [dict(x=v, **({} if fixed else weights)) for v in x]
        out, kernels = run(blob, feeds)
        again, repeat_kernels = run(blob, feeds)
        if fixed:
            reference = out
        for labels in (kernels, repeat_kernels):
            fused = any(k.startswith("DmlFusedNode_") for k in labels)
            if fusion_off == fused:
                raise RuntimeError(f"Missing evidence for the requested fusion state: {labels}")
            if fusion_off and not all(any(k.startswith(op+"_") for k in labels)
                                      for op in ("MatMul", "Sigmoid", "Mul")):
                raise RuntimeError("Cannot confirm separate SwiGLU operators")
        variants.append(dict(fixed=fixed, kernels=kernels, compared=out.size,
                            sha256=sha256(out).hexdigest(), vs_fp64=expert.fp64_errors(ref, out),
                            changed_vs_paired_fixed=differences(out, reference),
                            repeat_changed=differences(out, again)))
    return variants


def worker(directory, output_dir, device, mask, *, stability=False):
    info, weights = inputs(directory)
    meta_off, fusion_off = bool(mask & 1), bool(mask & 2)
    control = dml.metacommand_control(expert.graph(weights, True), device)

    def run(blob, feeds, **kwargs):
        return dml.evaluate_graph(blob, feeds, device, output_dir, disable_metacommands=meta_off,
                                  disable_graph_fusion=fusion_off, **kwargs)

    return dict(source=info, disable_metacommands=meta_off, disable_graph_fusion=fusion_off,
                parser_control=control, projection=[] if stability else run_matrix(weights, run),
                batches=repeat_batches(weights, run),
                swiglu=run_swiglu(weights, run, fusion_off))


def _check_batches(result, first, unstable):
    """Match fixed/input pairs locally, then compare identical configurations across workers."""
    config = result["disable_metacommands"], result["disable_graph_fusion"]
    batches = result["batches"]
    pairs = {(b["role"], b["transpose"], b["fixed"]): b["digests"] for b in batches}
    previous = {key for switches, key in first if switches == config}
    if not pairs or len(pairs) != len(batches) or (previous and previous != pairs.keys()):
        raise ValueError("Missing or duplicate batch configuration")
    for batch in batches:
        key = batch["role"], batch["transpose"], batch["fixed"]
        digests = pairs[key]
        if not digests or len(digests) != len(batch["changed_vs_first"]) + 1:
            raise ValueError("Incomplete batch digests")
        batch["matches_paired_fixed"] = digests == pairs[key[0], key[1], True]
        baseline = first.setdefault((config, key), digests)
        batch["matches_first_process"] = digests == baseline
        if (not batch["matches_first_process"] or len(set(digests)) != 1
                or any(batch["changed_vs_first"])):
            unstable.add((config, key))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stability", action="store_true",
                        help="Repeat the batch and whole expert checks in five processes per configuration.")
    parser.add_argument("--mask", type=int, choices=range(4), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.output.exists() or not args.output.parent.is_dir()
            or args.output.resolve().is_relative_to(args.directory.resolve())):
        parser.error("Use a new report outside the source directory.")
    if args.mask is not None:
        try:
            print(json.dumps(worker(args.directory, args.output.parent, args.device, args.mask,
                                    stability=args.stability), allow_nan=False))
        except Exception as exc:
            print(f"MatMul worker failed: {exc}", file=sys.stderr)
            return 2
        return 0
    runs, first, unstable = [], {}, set()
    report = dict(ort=ort.__version__, provider=dml.gpu.PROVIDER, device=args.device,
                  stability=args.stability, complete=False,
                  graph_optimization="ORT_DISABLE_ALL", synthetic_inputs=True, runs=runs,
                  scope="One GGUF expert, independent sessions, correctness only",
                  optimization_accepted=False)
    try:
        for i in range(20 if args.stability else 4):
            trial, mask = divmod(i, 4)
            if trial % 2:
                mask = 3 - mask
            cmd = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                   str(args.directory), "--device", str(args.device), "--output", str(args.output),
                   "--mask", str(mask)]
            if args.stability:
                cmd.append("--stability")
            result = dict(trial=trial, **json.loads(subprocess.check_output(cmd)))
            expected = bool(mask & 1), bool(mask & 2)
            if (result["disable_metacommands"], result["disable_graph_fusion"]) != expected:
                raise ValueError("Worker returned the wrong DirectML configuration")
            _check_batches(result, first, unstable)
            if not runs:
                original = result["swiglu"][0]["sha256"]
            for s in result["swiglu"]:
                s["matches_original"] = s["sha256"] == original
            runs.append(result)
            print(result["disable_metacommands"], result["disable_graph_fusion"],
                  result["swiglu"][1]["changed_vs_paired_fixed"])
        different = any(not b["matches_paired_fixed"] for r in runs for b in r["batches"])
        code = int(bool(unstable) or different or any(
            s["changed_vs_paired_fixed"] or s["repeat_changed"] or s.get("changed_vs_original")
            or s.get("exact_control_mismatches") or not s.get("matches_original", True)
            for r in runs for s in r["projection"] + r["swiglu"]))
        report["complete"] = True
    except Exception as exc:
        report["error"] = dict(trial=trial, mask=mask, type=type(exc).__name__, message=str(exc))
        print(f"MatMul probe failed: {exc}", file=sys.stderr)
        code = 2
    report["processes"] = len(runs)
    if report["complete"]:
        report["batch_stability"] = dict(configurations=len(first), repeatable=len(first) - len(unstable),
                                         nonrepeatable=len(unstable))
    try:
        write_report(args.output, report)
    except Exception as exc:
        print(f"Cannot save MatMul report: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
