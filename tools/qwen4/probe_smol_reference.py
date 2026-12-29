"""Screen original SmolLM2 DirectML configurations with a single native prefill."""

import argparse
from contextlib import ExitStack
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys
import time
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import probe_smol_generation as smol
from tools.qwen4.atomic import write_report
from tools.qwen4.ram_windows import snapshot
from tools.qwen4.smol_dispatch import _interval
from tools.qwen4.smol_resident import pin


MODES = ("default", "fixed", "capture", "fixed-capture")
LENGTHS = (1, 32, 200)
CAPACITY = 256
SENTENCE = (" The train left Paris in the morning. At noon it reached a small station by a river."
            " A passenger unfolded a map and pointed to the next stop.")


def prompts(tokenizer):
    source = tokenizer.encode("Hello" + SENTENCE * 12, add_special_tokens=False).ids
    result = {}
    for length in LENGTHS:
        ids = source[:length]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        if len(ids) != length or tokenizer.encode(text, add_special_tokens=False).ids != ids:
            raise ValueError(f"Unstable prompt of length {length}")
        result[length] = text
    return result


def percentile(values, p):
    return sorted(values)[math.ceil(len(values)*p) - 1]


class StableIO:
    """Keep the exact same DML allocations for every recorded one-token call.

    Full multi-token prefill and reference runs use ID -1. Only decode uses
    replay ID 0, with input values updated at the original device addresses.
    """

    def __init__(self, session, capacity):
        self.session = session
        self.capacity = capacity
        self.cache = None
        self.decode = None
        self.control = False

    @staticmethod
    def _gpu(data):
        return smol.ort.OrtValue.ortvalue_from_numpy(data, "dml", 0)

    def reset(self):
        zero = np.zeros((1, 3, self.capacity, 64), "f4")
        if self.cache is None:
            self.cache = [self._gpu(zero) for _ in smol.STATE]
        else:
            for entry in self.cache:
                entry.update_inplace(zero)

    def _bind(self, feed):
        binding = self.session.io_binding()
        inputs = {k: self._gpu(v) for k, v in feed.items()}
        for key, value in inputs.items():
            binding.bind_ortvalue_input(key, value)
        out = self._gpu(np.zeros((1, feed["input_ids"].size, smol.VOCAB), "f4"))
        binding.bind_ortvalue_output("logits", out)
        for name, value in zip(smol.STATE, self.cache, strict=True):
            binding.bind_ortvalue_input("past_key_values." + name, value)
            binding.bind_ortvalue_output("present." + name, value)
        return binding, inputs, out

    def step(self, feed):
        # update_inplace must refresh every captured input, even on a reused binding.
        if self.cache is None or feed.keys() != {"input_ids", "position_ids", "attention_mask"}:
            raise ValueError("Reset KV and supply every DML input before a step")
        n = feed["input_ids"].size
        if not 1 <= n <= self.capacity or any(
                v.dtype != np.int64 or not v.flags.c_contiguous
                or v.shape != (1, self.capacity if k == "attention_mask" else n)
                for k, v in feed.items()):
            raise ValueError("Unexpected DML input shape, layout or type")
        single = feed["input_ids"].size == 1
        if single and self.decode is not None:
            binding, inputs, out = self.decode
            for k, v in feed.items():
                inputs[k].update_inplace(v)
        else:
            binding, inputs, out = self._bind(feed)
            if single:
                self.decode = binding, inputs, out
        options = smol.ort.RunOptions()
        options.add_run_config_entry("gpu_graph_id", "0" if single and not self.control else "-1")
        self.session.run_with_iobinding(binding, options)
        return out.numpy()


def generate(session, tokenizer, prompt, length, steps, *, start=None, io=None, stages=None):
    """Stop the first-token clock when decoded text is available to the caller."""
    clock = time.perf_counter_ns
    if start is None:
        start = clock()
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if len(ids) != length or length + steps - 1 > CAPACITY or length < 1 or steps < 2:
        raise ValueError("Invalid prompt or KV capacity")
    if io is not None:
        io.reset()
    else:
        cache = [smol.ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 3, CAPACITY, 64), "f4"), "dml", 0)
                 for _ in smol.STATE]
        binding = session.io_binding()
    index = np.arange(CAPACITY)
    predictions, outputs, times = [], [], []
    before = start
    for i in range(steps):
        pos = length + i
        first = 0 if i == 0 else pos - 1
        feed = dict(input_ids=np.array([ids if not i else [predictions[-1]]], "i8"),
                    position_ids=np.arange(first, pos, dtype="i8")[None, :],
                    attention_mask=(index < pos).astype("i8")[None, :])
        y = io.step(feed) if io is not None else smol._shared_step(session, feed, cache, binding=binding)
        if stages is not None and i in (0, 1):
            stages["prefill" if i == 0 else "first_decode"] = snapshot()
        if y.shape != (1, pos - first, smol.VOCAB) or y.dtype != np.float32:
            raise ValueError("Unexpected logits")
        last = y[0, -1]
        if not np.isfinite(last).all() or last.min() == last.max():
            raise ValueError("Invalid final-position scores")
        predictions.append(int(last.argmax()))
        tokenizer.decode(predictions, skip_special_tokens=False)
        # Keep the CPU output alive. Hashing and checking the complete prefill
        # are outside the latency measurement for every arm.
        outputs.append(y)
        now = clock()
        times.append(now - before)
        before = now
    if min(times) <= 0 or not np.isfinite(outputs[0]).all():
        raise ValueError("Invalid timing or prefill")
    if any(np.shares_memory(x, y) for i, x in enumerate(outputs) for y in outputs[:i]):
        raise ValueError("Logits aliased across steps")
    hashes = [sha256(np.ascontiguousarray(y)).hexdigest() for y in outputs]
    return dict(run_id=uuid.uuid4().hex, prompt_ids=ids, tokens=predictions, logits_sha256=hashes,
                step_ns=times, metrics=dict(ttft_ns=times[0], elapsed_ns=sum(times),
                    decode_tokens_s=(steps-1)*1e9/sum(times[1:]), p50_step_ns=median(times[1:]),
                    p95_step_ns=percentile(times[1:], .95)))


def identity(run):
    return run["prompt_ids"], run["tokens"], run["logits_sha256"]


def audit_profile(events, controls):
    """Compare explicit uncaptured controls with the same bound replay steps."""
    runs = sorted((e for e in events if e.get("cat") == "Session" and e["name"] == "model_run"),
                  key=lambda e: e["ts"])
    nodes = [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    for event in runs + nodes:
        _interval(event)
    if (len(runs) != len(controls) or any(t["dur"] <= 0 for t in runs)
            or any(a["ts"] + a["dur"] > b["ts"] for a, b in zip(runs, runs[1:]))):
        raise ValueError("Missing or repeated profile steps")
    selectors, counts = [], []
    for run, control in zip(runs, controls):
        begin = run["ts"]
        end = begin + run["dur"]
        kernels = [e for e in nodes if begin <= e["ts"] and e["ts"] + e["dur"] <= end]
        counts.append(len(kernels))
        if kernels:
            selectors.extend([run, *kernels])
        elif control:
            raise ValueError("Missing GPU trace in an uncaptured step")
    recorded = sum(n > 0 for n in counts)
    if not recorded or sum(counts) != len(nodes):
        raise ValueError("No recording or control calls to audit")
    placement = smol._placement(selectors, recorded)
    if not placement["heavy_on_gpu"]:
        raise ValueError("Missing GPU computation or unexpected CPU placement")
    placement.update(node_counts=counts, controls=controls, runs_without_nodes=len(runs)-recorded)
    return placement


def replay_observed(placement):
    """Require a recording followed by node-free replays and intact -1 controls."""
    pairs = list(zip(placement["node_counts"], placement["controls"], strict=True))
    counts = [n for n, control in pairs if not control]
    return (len(counts) >= 3 and counts[0] > 0 and not any(counts[1:])
            and any(control for _, control in pairs) and all(n > 0 for n, control in pairs if control))


def check_control(report, path):
    """Compare every prediction and full prefill/decode hash to a native screen."""
    from tools.qwen4.compare_smol_reference import _screen
    data = path.read_bytes()
    native = json.loads(data)
    if (native.get("source_kind", "native") != "native" or native.get("mode") != report["mode"]
            or native.get("ort") != report["ort"] or native.get("steps") != report["steps"]
            or native.get("repeats") != report["repeats"] or native.get("first") != report["first"]):
        raise ValueError("Incompatible original control")
    _screen(native, native, set(), False)
    def outcomes(q):
        yield identity(q["first_request"])
        for case in q["cases"]:
            for run in [case["warmup"], *case["runs"]]:
                yield identity(run)
    results = list(outcomes(report))
    if results != list(outcomes(native)):
        raise ValueError("Candidate differs from original predictions or logit bits")
    return dict(control_sha256=sha256(data).hexdigest(), matched_runs=len(results), same_bits=True)


def measure(args, report):
    with ExitStack() as stack:
        _measure(args, report, stack)


def _measure(args, report, stack):
    from tokenizers import Tokenizer
    external_path = None
    if args.external:
        from tools.qwen4.smol_external_dml import verified
    verification_start = time.perf_counter_ns()
    if args.model:
        pin(args.model)
    elif args.external:
        external_path, report["layout"] = stack.enter_context(verified(args.external, args.external_sha256))
    if args.model or args.external:
        report["model_verification_ns"] = time.perf_counter_ns() - verification_start
        report["scope"] += " Model digest timed separately before the first request."
    else:
        report["scope"] += " Archive or mapped verification is part of model loading."
    data = smol._read(args.tokenizer, 2104556, smol.TOKENIZER)
    texts = prompts(Tokenizer.from_str(data.decode("utf8")))
    fixed = args.mode.startswith("fixed")
    capture = args.mode.endswith("capture")
    stable = capture or args.stable_io
    report.update(fixed_kv=CAPACITY if fixed else None, capture_requested=capture, stable_io=stable,
                  capture_verified=False, settings=smol._settings(0, False))
    if capture:
        report["settings"]["session_config"]["ep.dml.enable_graph_capture"] = "1"
    opts = dict(fixed_kv=report["fixed_kv"], capture=capture)
    stages = None
    if args.memory_stages:
        stages = report["memory_stages"] = {}
        report["scope"] += " Diagnostic samples interrupt startup. Exclude these timings from comparisons."

    def open_session(profile=None):
        if args.model:
            return smol._session(str(args.model), 0, profile, **opts)
        if external_path is not None:
            if stages is not None and profile is None:
                stages["weights"] = snapshot()
            return smol._session(external_path, 0, profile, **opts)
        if args.mapped:
            from tools.qwen4.smol_mapped_dml import build
            blob, weights, layout = build(args.mapped, args.mapped_sha256)
        else:
            from tools.qwen4.smol_resident import build
            blob, weights, layout = build(None, "bound", 0, archive=args.archive, external=True)
        if report.setdefault("layout", layout) != layout:
            raise ValueError("Archive or graph changed during the screen")
        if stages is not None and profile is None:
            stages["weights"] = snapshot()
        return smol._session(blob, 0, profile, external=weights, **opts)

    initial = snapshot()
    if stages is not None:
        stages["initial"] = initial
    start = time.perf_counter_ns()
    tokenizer = Tokenizer.from_str(data.decode("utf8"))
    session = open_session()
    if stages is not None:
        stages["session"] = snapshot()
    io = StableIO(session, CAPACITY) if stable else None
    if io is not None:
        io.control = args.no_replay
    cold = generate(session, tokenizer, texts[args.first], args.first, args.steps, start=start, io=io,
                    stages=stages)
    if stages is not None:
        stages["first_request"] = snapshot()
    report["first_request"] = cold
    if args.model:
        pin(args.model)
    if fixed:
        dims = {t.name: t.shape for t in session.get_inputs()}
        if (dims["attention_mask"] != [1, CAPACITY] or
                any(dims["past_key_values."+name] != [1, 3, CAPACITY, 64] for name in smol.STATE)):
            raise ValueError("ORT did not apply fixed KV dimensions")
    cases = report["cases"] = []
    for length in LENGTHS:
        warm = generate(session, tokenizer, texts[length], length, args.steps, io=io)
        runs = [generate(session, tokenizer, texts[length], length, args.steps, io=io) for _ in range(args.repeats)]
        if (any(identity(run) != identity(warm) for run in runs)
                or length == args.first and identity(warm) != identity(cold)):
            raise ValueError(f"Original outputs changed at length {length}")
        cases.append(dict(length=length, warmup=warm, runs=runs,
                          medians={k: median(r["metrics"][k] for r in runs) for k in warm["metrics"]}))
    report["after_requests"] = snapshot()
    del session, io
    gc.collect()
    # Audit separately. Profiling changes execution costs, and drivers may
    # run differently with tracing. A requested capture is not proof of replay.
    with smol.gpu._profile_directory(args.output.parent) as tmp:
        audit = open_session(tmp / "control")
        io = StableIO(audit, CAPACITY) if stable else None
        controls = []
        try:
            for case in cases:
                n = case["length"]
                for disable in ((True, False) if capture and not args.no_replay else (True,)):
                    if io is not None:
                        io.control = disable
                    other = generate(audit, tokenizer, texts[n], n, args.steps, io=io)
                    controls.extend([disable or (i == 0 and n > 1) for i in range(args.steps)])
                    if identity(other) != identity(case["warmup"]):
                        raise ValueError(f"Profiled outputs changed at length {n}, control={disable}")
        finally:
            trace = audit.end_profiling()
        events = json.loads(Path(trace).read_text("utf8"))
        placement = report["placement"] = audit_profile(events, controls)
        report["capture_verified"] = capture and replay_observed(placement)
        if capture and not args.no_replay and not report["capture_verified"]:
            raise ValueError("No consistent replay signature in the guarded capture session")
    if args.model:
        pin(args.model)
    if args.reference:
        report["paired"] = check_control(report, args.reference)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--archive", type=Path, help="Screen a separate resident FP32 AIMON candidate")
    source.add_argument("--mapped", type=Path, help="Reattach the mapped FP32 table to the DirectML graph")
    source.add_argument("--external", type=Path, help="Let ORT load a staged FP32 directory directly")
    p.add_argument("--external-sha256")
    p.add_argument("--mapped-sha256")
    p.add_argument("--reference", type=Path, help="Matching original screen for the alternative path")
    p.add_argument("--no-replay", action="store_true", help="Request graph capture but use ID -1 throughout")
    p.add_argument("--memory-stages", action="store_true", help="Diagnose memory separately from timed screens")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--stable-io", action="store_true", help="Bind inputs and outputs on DML, implicit with capture")
    p.add_argument("--first", type=int, choices=LENGTHS, default=32)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if (bool(args.mapped) != bool(args.mapped_sha256)
            or bool(args.external) != bool(args.external_sha256)
            or bool(args.archive or args.mapped or args.external or args.no_replay) != bool(args.reference)
            or args.reference and not args.mode.endswith("capture")):
        p.error("Supply trusted mapped/external digests. Alternative paths require --reference and a capture mode.")
    if (args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()
            or not 2 <= args.steps <= 56 or not 1 <= args.repeats <= 10):
        p.error("Need 2..56 steps, 1..10 repeats and a new output file")
    report = dict(complete=False, mode=args.mode, ort=smol.ort.__version__, provider=smol.gpu.PROVIDER,
                  source_kind=("external" if args.external else "mapped" if args.mapped
                               else "resident-archive" if args.archive else "native"),
                  no_replay=args.no_replay,
                  device=0, model_sha256=smol.MODEL, tokenizer_sha256=smol.TOKENIZER, capacity=CAPACITY,
                  steps=args.steps, repeats=args.repeats, first=args.first, optimization_accepted=False,
                  scope="Screen only. First request includes tokenizer construction and model load. "
                        "All runs include encoding, fresh KV, native prefill and text decoding. "
                        "No process startup, console output or promotion.")
    try:
        measure(args, report)
        report["complete"] = True
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"Reference probe failed: {exc}", file=sys.stderr)
    try:
        write_report(args.output, report)
    except (OSError, ValueError) as exc:
        print(f"Cannot save report: {exc}", file=sys.stderr)
        return 2
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
