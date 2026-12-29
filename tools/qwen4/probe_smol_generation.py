"""Greedy decoding of a pinned SmolLM2-135M-Instruct ONNX export on DirectML.

One profiled session checks placement. A separate session first warms every
cache length, then repeats the same generation twice with fresh empty KV.
No tokenizer runtime, sampling, chat template or AIM graph transformations.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
import time
from time import perf_counter_ns
from uuid import uuid4

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import bench_onnx_gpu25 as gpu
from tools.qwen4 import dml_options as dml
from tools.qwen4.atomic import write_report


MODEL = "1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71"
TOKENIZER = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
CPU = "CPUExecutionProvider"
VOCAB = 49152
STATE = [f"{i}.{role}" for i in range(30) for role in ("key", "value")]
OUTPUTS = ["logits"] + ["present." + name for name in STATE]


def _read(path, size, expected):
    with path.open("rb") as f:
        if os.fstat(f.fileno()).st_size != size:
            raise ValueError(f"Unexpected size of {path.name}")
        data = f.read(size)
    if len(data) != size or sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 of {path.name}")
    return data


def _settings(device, fp32, no_meta=False):
    provider = {"device_id": str(device)}
    config = {}
    if fp32:
        provider[dml._META] = "false"
        config = {dml._FUSION: "1", "ep.dml.enable_graph_capture": "0"}
    if no_meta:
        provider[dml._META] = "true"
    return dict(fp32=fp32, graph_optimization="ORT_DISABLE_ALL" if fp32 else "default",
                dml_options=provider, session_config=config, cpu_enabled=True,
                enable_fallback=False, read_config_from_model=False, enable_mem_pattern=False,
                execution_mode="ORT_SEQUENTIAL", intra_op_num_threads=1, inter_op_num_threads=1)


def _session(blob, device, profile=None, *, fp32=False, no_meta=False, external=None, priority=False,
             fixed_kv=None, capture=False):
    if gpu.PROVIDER not in ort.get_available_providers():
        raise RuntimeError("DirectML is unavailable")
    opt = ort.SessionOptions()
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if priority:
        opt.execution_order = ort.ExecutionOrder.PRIORITY_BASED
    opt.enable_mem_pattern = False
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    if external:
        opt.add_external_initializers(list(external), list(external.values()))
    settings = _settings(device, fp32, no_meta)
    if fixed_kv is not None:
        if type(fixed_kv) is not int or not 1 <= fixed_kv <= 8192:
            raise ValueError("Invalid fixed KV capacity")
        for dim, size in (("batch_size", 1), ("past_sequence_length", fixed_kv),
                          ("total_sequence_length", fixed_kv)):
            opt.add_free_dimension_override_by_name(dim, size)
    if capture:
        if fp32:
            raise ValueError("The diagnostic configuration explicitly disables graph capture")
        settings["session_config"]["ep.dml.enable_graph_capture"] = "1"
    if fp32:
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    for key, value in settings["session_config"].items():
        opt.add_session_config_entry(key, value)
    if profile:
        opt.enable_profiling = True
        opt.profile_file_prefix = str(profile)
    # Explicit CPU placement is allowed and audited. Disable automatic reruns
    # with a different provider when DirectML initialization or execution fails.
    session = ort.InferenceSession(blob, sess_options=opt, enable_fallback=False,
                                   read_config_from_model=False,
                                   providers=[(gpu.PROVIDER, settings["dml_options"]), CPU])
    session.disable_fallback()
    if session.get_providers()[:1] != [gpu.PROVIDER]:
        raise RuntimeError("DirectML was not selected")
    return session


def _invalid(label, pos, a):
    finite = a[np.isfinite(a)]
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (None, None)
    return ValueError(f"Invalid {label} pos={pos} shape={a.shape} dtype={a.dtype} "
                      f"nans={np.isnan(a).sum()} infs={np.isinf(a).sum()} "
                      f"min_finite={lo} max_finite={hi}")


def _shared_step(session, feed, cache, *, binding=None, head=None):
    # GQA must see the *same* DML allocation on both ports. Binding a new
    # output of the same size did not preserve the old keys on Arc 130V.
    if binding is None:
        binding = session.io_binding()
    if head is not None:
        feed = dict(feed)
        feed["inputs_embeds"] = head.lookup(feed.pop("input_ids"))
    for key, value in feed.items():
        binding.bind_cpu_input(key, value)
    binding.bind_output("logits" if head is None else "hidden", "cpu")
    for name, value in zip(STATE, cache, strict=True):
        binding.bind_ortvalue_input("past_key_values." + name, value)
        binding.bind_ortvalue_output("present." + name, value)
    session.run_with_iobinding(binding)
    out = binding.get_outputs()[0].numpy()
    return out if head is None else head.project(out)


def _generate(session, prompt, steps, *, full_prefix=False, capture=None, shared_device=None, weights=None,
              head=None, prompt_tail=()):
    shared = shared_device is not None
    if prompt_tail and (not shared or len(prompt_tail) >= steps
                        or any(type(t) is not int or not 0 <= t < VOCAB for t in prompt_tail)):
        raise ValueError("Invalid forced prompt or missing shared KV")
    if (weights is not None or head is not None) and not shared:
        raise ValueError("Resident inputs require DirectML binding")
    if hasattr(head, "reset_sequence"):
        head.reset_sequence()
    binding = None
    if shared:
        if full_prefix:
            raise ValueError("Shared KV and full prefix are mutually exclusive")
        cache = [ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 3, steps, 64), "f4"),
                                                  "dml", shared_device) for _ in STATE]
    else:
        cache = [np.empty((1, 3, 0, 64), "f4") for _ in STATE]
    tokens, logits, step_ns = [], [], []
    token = prompt
    for pos in range(steps):
        start = perf_counter_ns()
        length = pos + 1 if full_prefix else 1
        prefix = [prompt, *tokens] if full_prefix else [token]
        feed = dict(input_ids=np.array([prefix], "i8"), position_ids=np.arange(pos + 1 - length, pos + 1, dtype="i8")[None, :],
                    attention_mask=np.ones((1, pos + 1), "i8"))
        if shared:
            feed["attention_mask"] = (np.arange(steps) <= pos).astype("i8")[None, :]
            if weights is not None and binding is None:
                binding = session.io_binding()
                for key, value in weights.items():
                    binding.bind_ortvalue_input(key, value)
            scores = _shared_step(session, feed, cache, binding=binding, head=head)
            present = []
        else:
            feed.update(("past_key_values." + name, v) for name, v in zip(STATE, cache, strict=True))
            scores, *present = session.run(OUTPUTS, feed)
        if (scores.shape != (1, length, VOCAB) or scores.dtype != np.float32
                or not np.isfinite(scores).all() or scores.min() == scores.max()):
            bad = "on device" if shared else next((name for name, v in zip(STATE, present)
                                                   if not np.isfinite(v).all()), None)
            raise _invalid(f"next-token logits (first nonfinite KV={bad})", pos, scores)
        last = scores[0, -1]
        if last.min() == last.max():
            raise _invalid("final-position logits", pos, last)
        token = int(last.argmax())
        step_ns.append(perf_counter_ns() - start)
        if not shared and len(present) != len(STATE):
            raise ValueError(f"Invalid KV cache pos={pos} outputs={len(present)}")
        for key, v in zip(STATE, present):
            if v.shape != (1, 3, pos + 1, 64) or v.dtype != np.float32 or not np.isfinite(v).all():
                raise _invalid("KV cache " + key, pos, v)
        if not full_prefix and not shared:
            cache = present
        if capture is not None:
            capture.append(last.copy())
        tokens.append(token)
        logits.append(sha256(scores.tobytes()).hexdigest())
        # Keep each prediction in the trace, even while feeding prompt text.
        if pos < len(prompt_tail):
            token = prompt_tail[pos]
    return dict(tokens=tokens, logits_sha256=logits, step_ns=step_ns,
                tokens_s=1e9 * steps / sum(step_ns),
                decode_tokens_s=1e9 * (steps - 1) / sum(step_ns[1:]) if steps > 1 else None)


def _placement(events, steps):
    runs = [e for e in events if e.get("cat") == "Session" and e["name"] == "model_run"]
    kernels = [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    if len(runs) != steps or not kernels:
        raise RuntimeError("Missing profiled model runs or kernels")
    cpu_shape, cpu_copy, cpu_compute, dml = Counter(), Counter(), Counter(), Counter()
    per_step, compute_steps = [], []
    for run in runs:
        on_gpu = compute = 0
        for node in kernels:
            if not (run["ts"] <= node["ts"] and node["ts"] + node["dur"] <= run["ts"] + run["dur"]):
                continue
            provider = node["args"].get("provider")
            op = node["args"].get("op_name") or node["name"].removesuffix("_kernel_time")
            if provider == gpu.PROVIDER:
                dml[op] += 1
                on_gpu += 1
                if any(word in op for word in ("MatMul", "Gemm", "Attention", "DmlFusedNode")):
                    compute += 1
            elif provider != CPU:
                raise RuntimeError(f"Unknown profiled provider {provider}")
            elif op.startswith("Memcpy"):
                cpu_copy[op] += 1
            elif op in ("Shape", "Size") or (op in ("Gather", "Cast") and "/attn_mask_reformat/" in node["name"]):
                cpu_shape[op] += 1
            else:
                cpu_compute[op] += 1
        per_step.append(on_gpu)
        compute_steps.append(compute)
    if sum(sum(c.values()) for c in (cpu_shape, cpu_copy, cpu_compute, dml)) != len(kernels):
        raise RuntimeError("Kernel outside its expected model_run")
    heavy = {k: v for k, v in cpu_compute.items() if any(
        word in k for word in ("MatMul", "Gemm", "Attention"))}
    return dict(gpu_kernels_per_step=per_step, gpu_compute_or_fused_per_step=compute_steps,
                gpu_ops=dict(dml), cpu_shape=dict(cpu_shape),
                cpu_copies=dict(cpu_copy), cpu_compute=dict(cpu_compute), cpu_heavy=heavy,
                gpu_every_step=all(per_step), heavy_on_gpu=all(compute_steps) and not cpu_compute)


def probe(path, device, steps, directory, *, fp32=False, no_meta=False, diagnostics=None, archive=None,
          full_prefix=False, cpu_check=False, shared_kv=False):
    tokenizer = _read(path.parent.parent / "tokenizer.json", 2104556, TOKENIZER)
    vocab = json.loads(tokenizer)["model"]["vocab"]
    pieces = {i: word for word, i in vocab.items()}
    prompt = vocab["Hello"]
    if diagnostics is not None:
        diagnostics["prompt_ids_sha256"] = sha256(np.array([prompt], "<i8")).hexdigest()
        load_start = perf_counter_ns()
    if archive:
        from io import BytesIO
        from tools.qwen4.inline_pack import restore
        with archive.open("rb") as stream, BytesIO() as sink:
            started = perf_counter_ns()
            packed = restore(stream, sink, expected_sha256=MODEL, max_bytes=540345794)
            blob = sink.getvalue()
            packed["restore_ns"] = perf_counter_ns() - started
        if not packed["exact"] or len(blob) != 540345794 or sha256(blob).hexdigest() != MODEL:
            raise ValueError("Restored file does not match the pinned original")
        if diagnostics is not None:
            diagnostics["packing"] = packed
    else:
        blob = _read(path, 540345794, MODEL)
    if diagnostics is not None:
        diagnostics["load_verified_ns"] = perf_counter_ns() - load_start
    check = {}
    generation = dict(full_prefix=full_prefix, shared_device=device if shared_kv else None)
    if cpu_check:
        opt = ort.SessionOptions()
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        cpu = ort.InferenceSession(blob, sess_options=opt, providers=[CPU],
                                   enable_fallback=False, read_config_from_model=False)
        oracle = []
        try:
            control = _generate(cpu, prompt, steps, capture=oracle)
        finally:
            del cpu
        check["cpu_cached_tokens"] = control["tokens"]
    with gpu._profile_directory(directory) as tmp:
        session = _session(blob, device, tmp / "smol", fp32=fp32, no_meta=no_meta)
        error = None
        captured = []
        try:
            profiled = _generate(session, prompt, steps, capture=captured, **generation)
        except ValueError as exc:
            error = exc
        finally:
            try:
                trace = session.end_profiling()
            finally:
                del session
        events = json.loads(Path(trace).read_text("utf8"))
        if cpu_check:
            check["max_abs_per_step"] = []
            for expected, actual in zip(oracle, captured):
                check["max_abs_per_step"].append(float(np.max(np.abs(expected - actual))))
                if expected.argmax() != actual.argmax():
                    break  # Future prefixes may diverge.
            check["cpu_same_tokens"] = [int(x.argmax()) for x in captured] == control["tokens"]
            if diagnostics is not None:
                diagnostics["cpu_check"] = check
        if error is not None:
            if diagnostics is not None:
                counts = Counter((e["args"].get("provider"), e["args"].get("op_name"))
                                 for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"))
                diagnostics["failed_profile"] = {f"{provider}/{op}": n for (provider, op), n in counts.items()}
            raise error
        placement = _placement(events, steps)
    session = _session(blob, device, fp32=fp32, no_meta=no_meta)
    try:
        warmup = _generate(session, prompt, steps, **generation)
        runs = [_generate(session, prompt, steps, **generation) for _ in range(2)]
    finally:
        del session
    repeated = [warmup, *runs]
    return dict(prompt="Hello", input_id=prompt, tokens=profiled["tokens"],
                vocab_pieces=[pieces[t] for t in profiled["tokens"]], placement=placement,
                same_tokens=all(r["tokens"] == profiled["tokens"] for r in repeated),
                same_logits=all(r["logits_sha256"] == profiled["logits_sha256"] for r in repeated),
                profiled=profiled, warmup=warmup, runs=runs,
                tokens_s=median(r["tokens_s"] for r in runs),
                decode_tokens_s=median(r["decode_tokens_s"] for r in runs) if steps > 1 else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--archive", type=Path, help="Restore ONNX in RAM from this AIM archive instead")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--full-prefix", action="store_true", help="Recompute all positions with empty past every step")
    cache.add_argument("--shared-kv", action="store_true", help="Bind each KV input/output to one DML buffer")
    parser.add_argument("--cpu-check", action="store_true", help="Check tokens against a separate CPU KV run")
    parser.add_argument("--fp32", action="store_true",
                        help="Disable ORT optimizations and DirectML graph fusion.")
    parser.add_argument("--no-meta", action="store_true", help="Disable DirectML metacommands")
    args = parser.parse_args(argv)
    if (args.device < 0 or not 1 <= args.steps <= 64 or args.output.exists()
            or args.output.is_symlink() or not args.output.parent.is_dir()):
        parser.error("Use a nonnegative device, 1..64 steps and a new report in an existing directory")
    report = dict(complete=False, run_id=uuid4().hex, started_ns=time.time_ns(),
                  model=str(args.model), model_sha256=MODEL, tokenizer_sha256=TOKENIZER,
                  ort=ort.__version__, provider=gpu.PROVIDER, device=args.device, steps=args.steps,
                  settings=_settings(args.device, args.fp32, args.no_meta),
                  restored=args.archive is not None, full_prefix=args.full_prefix, shared_kv=args.shared_kv,
                  optimization_accepted=False,
                  timing="Identical ONNX graph. Median of two warm greedy runs, excluding file preparation. "
                  "Includes host inputs, binding or KV transfers and argmax. Excludes session setup, "
                  "initial KV allocation, cache validation and hashing. "
                  "decode_tokens_s also excludes the first token. Fixed step count, including after EOS.")
    try:
        report.update(probe(args.model, args.device, args.steps, args.output.parent, fp32=args.fp32,
                            no_meta=args.no_meta, diagnostics=report, archive=args.archive,
                            full_prefix=args.full_prefix, cpu_check=args.cpu_check, shared_kv=args.shared_kv))
        report["complete"] = True
        code = int(not (report["same_tokens"] and report["same_logits"] and report["placement"]["heavy_on_gpu"]
                        and (not args.cpu_check or report["cpu_check"]["cpu_same_tokens"])))
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"Generation failed: {exc}", file=sys.stderr)
        code = 2
    try:
        write_report(args.output, report)
    except Exception as exc:
        print(f"Cannot write report: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
