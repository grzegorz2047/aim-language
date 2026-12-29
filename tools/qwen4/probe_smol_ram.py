"""Run one SmolLM2 GPU variant per Windows process, including warm memory samples."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
import time
import uuid

import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4 import probe_smol_generation as smol
from tools.qwen4 import smol_direct
from tools.qwen4.ram_windows import snapshot
from tools.qwen4.smol_dispatch import summarize
from tools.qwen4.smol_resident import MODES, build, pin


def prepare(args):
    if args.mode == "native":
        pin(args.model)
        return str(args.model), {}, dict(sha256=smol.MODEL)
    if args.mode == "shared":
        h = sha256()
        with args.model.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != args.sha256 or args.sha256 == smol.MODEL:
            raise ValueError("Unexpected shared-table ONNX SHA-256")
        return str(args.model), {}, dict(sha256=h.hexdigest())
    return build(args.model, args.mode, args.device, archive=args.archive,
                 external=not args.feed, post=args.post)


def clocks():
    return time.perf_counter_ns()


def order(events):
    """Host dispatch order in the first step, not GPU buffer lifetimes."""
    run = min((e for e in events if e.get("cat") == "Session" and e["name"] == "model_run"),
              key=lambda e: e["ts"])
    nodes = sorted((e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")
                    and e["args"].get("provider") == smol.gpu.PROVIDER
                    and run["ts"] <= e["ts"] and e["ts"] + e["dur"] <= run["ts"] + run["dur"]),
                   key=lambda e: e["ts"])
    products, casts = 0, []
    for event in nodes:
        op = event["args"].get("op_name")
        if op == "MatMul":
            products += 1
        if op == "Cast" and "aim/" in event["name"] and ".rows.cast" not in event["name"]:
            casts.append(dict(matmuls_before=products, name=event["name"].removesuffix("_kernel_time")))
    return dict(matmuls=products, weight_casts=len(casts),
                before_first_matmul=sum(x["matmuls_before"] == 0 for x in casts), casts=casts)


def probe(args, report):
    if args.mapped:
        # A standalone image only needs its trusted digest. If supplied,
        # the reference ONNX is checked separately from loading the image.
        if args.model:
            pin(args.model)
        report["reference_file_checked"] = bool(args.model)
    snapshot()  # Initialize Windows counters before measuring.
    memory = report["memory"] = {"start": snapshot()}
    start = clocks()
    head = None
    if args.mode in ("bf16-head", "d3d11-head"):
        source, matrices, table, report["layout"] = smol_direct.body(args)
        if args.mode == "d3d11-head":
            api = "d3d11"
            head = smol_direct.head(args, table, args.device, args.dll, report)
        else:
            from tools.qwen4.smol_bf16 import Head
            api = "opencl"
            head = Head(table, args.device)
        del table
        report["layout"][api] = head.info
        report[api + "_calls"] = head.calls
    else:
        source, matrices, report["layout"] = prepare(args)
    report["prepare_ns"] = clocks() - start
    memory["prepared"] = snapshot()
    with smol.gpu._profile_directory(args.output.parent) as tmp:
        start = clocks()
        session = smol._session(source, args.device, tmp / "smol", fp32=args.fp32,
                                external=None if args.feed else matrices, priority=args.priority)
        if not args.feed:
            matrices.clear()
        del source
        gc.collect()
        report["session_ns"] = clocks() - start
        memory["session"] = snapshot()
        def run():
            return smol._generate(session, 19556, args.steps, shared_device=args.device, weights=matrices,
                                  head=head)
        try:
            report["profiled"] = run()
            memory["first"] = snapshot()
        finally:
            trace = session.end_profiling()
        events = json.loads(Path(trace).read_text("utf8"))
        report["placement"] = smol._placement(events, args.steps)
        report["dispatch"] = summarize(events, args.steps)
        report["first_step_order"] = order(events)
        del events
        gc.collect()
        report["warmup"] = run()
        memory["warm"] = snapshot()
        runs = report["runs"] = [run() for _ in range(args.repeats)]
        memory["final"] = snapshot()
        del session
    if args.prefetch:
        head.check_greedy(args.repeats + 2, args.steps)
    report["tokens_s"] = median(r["tokens_s"] for r in runs)
    report["decode_tokens_s"] = median(r["decode_tokens_s"] for r in runs)
    report["same_logits"] = all(r["logits_sha256"] == report["profiled"]["logits_sha256"]
                                for r in [report["warmup"], *runs])
    report["same_tokens"] = all(r["tokens"] == report["profiled"]["tokens"] for r in [report["warmup"], *runs])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("native", "shared", "bf16-head", "d3d11-head", *MODES))
    p.add_argument("--model", type=Path, help="Pinned model or shared graph. Optional preflight with --mapped.")
    p.add_argument("--dll", type=Path, help="Local D3D11 projection library for d3d11-head")
    p.add_argument("--sha256", help="Expected digest for the prebuilt shared-table graph or D3D11 library")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", type=Path, help="Read verified AIMON blocks in place of original ONNX")
    p.add_argument("--post", action="store_true", help="Move eligible power-of-two scales after MatMul")
    p.add_argument("--feed", action="store_true", help="Bind matrices as explicit DML inputs instead of initializers")
    p.add_argument("--fp32", action="store_true", help="Disable ORT optimizations and DML graph fusion")
    p.add_argument("--priority", action="store_true", help="Request ORT priority-based execution order")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    smol_direct.add_options(p)
    args = p.parse_args(argv)
    smol_direct.validate(p, args, d3d11=args.mode == "d3d11-head")
    if (not (args.model or args.mapped)
            or args.mode in ("native", "shared") and (args.feed or args.archive or args.post)
            or args.mode in ("bf16-head", "d3d11-head") and (args.feed or args.post)
            or (args.mode == "d3d11-head") != bool(args.dll)
            or (args.mode in ("shared", "d3d11-head")) != bool(args.sha256)
            or args.mode == "shared" and args.sha256 == smol.MODEL
            or not 2 <= args.steps <= 64 or not 1 <= args.repeats <= 10 or args.device < 0
            or args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()):
        p.error("Invalid graph options, measurement bounds or destination")
    report = dict(complete=False, run_id=uuid.uuid4().hex, started_ns=time.time_ns(),
                  ort=ort.__version__, provider=smol.gpu.PROVIDER, mode=args.mode,
                  steps=args.steps, repeats=args.repeats, prompt_id=19556, device=args.device,
                  settings=smol._settings(args.device, args.fp32), post=args.post, feed=args.feed,
                  archive=bool(args.archive), optimization_accepted=False,
                  scope="Single GPU session with shared KV. Profile, warmup, timed greedy runs. "
                        "Memory gauges overlap. No automatic release decision.")
    if args.priority:
        report["settings"]["execution_order"] = "PRIORITY_BASED"
    try:
        probe(args, report)
        if args.mode in ("bf16-head", "d3d11-head"):
            expected = (args.repeats + 2) * args.steps
            api = "opencl" if args.mode == "bf16-head" else "d3d11"
            if report[api + "_calls"] != dict(lookup=expected, project=expected):
                raise ValueError("Incomplete GPU lookup or projection")
        code = int(not (report["placement"]["heavy_on_gpu"] and report["same_tokens"] and report["same_logits"]))
        report["complete"] = True
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        print(f"Probe failed: {exc}", file=sys.stderr)
        code = 2
    report["finished_ns"] = time.time_ns()
    try:
        write_report(args.output, report)
    except (OSError, ValueError) as exc:
        print(f"Cannot save report: {exc}", file=sys.stderr)
        code = 2
    return code


if __name__ == "__main__":
    sys.exit(main())
