"""Summarize profiled ORT host dispatches for SmolLM2 without running a graph."""

from bisect import bisect_right
from collections import defaultdict
from math import isfinite
from statistics import median


_GROUPS = ("lookup", "lookup_transpose", "table_transpose", "lookup_cast", "lookup_scale",
           "head_matmul", "head_cast", "head_scale", "weight_cast", "weight_scale", "other")
_TABLE = ([49152, 576], [576, 49152])


def _shape(args, key):
    shapes = args.get(key)
    if isinstance(shapes, list) and shapes and isinstance(shapes[0], dict):
        sizes = next(iter(shapes[0].values()), None)
        if isinstance(sizes, list):
            return sizes
    return []


def _group(op, name, args):
    # Identify only visible operations. A fused DML region cannot be split by
    # assigning all of its time to a component such as the final projection.
    name = name.lower()
    aim = "aim/" in name
    table = "embed_tokens" in name
    head = "lm_head" in name or "logits" in name or "embed_tokens.weight_transposed" in name
    if op in ("Gather", "GatherND"):
        if name.endswith(".selected_scale"):
            return "lookup_scale"
        if table or name.endswith("aim/lookup/read") or _shape(args, "input_type_shape") in _TABLE:
            return "lookup"
    if op == "Transpose":
        if head or _shape(args, "input_type_shape") in _TABLE:
            return "table_transpose"
        # The resident rewrite creates only one Transpose, on gathered rows.
        if aim:
            return "lookup_transpose"
    if op in ("MatMul", "FusedMatMul", "Gemm"):
        if head or _shape(args, "output_type_shape")[-1:] == [49152]:
            return "head_matmul"
    if aim and op in ("Cast", "Mul"):
        suffix = "cast" if op == "Cast" else "scale"
        if ".rows" in name:
            return "lookup_" + suffix
        if head:
            return "head_" + suffix
        if op == "Mul" or name.endswith(".cast"):
            return "weight_" + suffix
    return "other"


class _Series:
    def __init__(self, steps):
        self.calls = [0] * steps
        self.us = [0] * steps
        self.examples = set()

    def add(self, i, duration, name=None):
        self.calls[i] += 1
        self.us[i] += duration
        if name and len(self.examples) < 3:
            self.examples.add(name)

    def report(self):
        calls, times = self.calls[1:], self.us[1:]
        return dict(first_calls=self.calls[0], first_us=self.us[0], calls=sum(calls),
                    total_us=sum(times), median_us_per_step=median(times),
                    us_per_step=times, calls_per_step=calls, examples=sorted(self.examples))


def _interval(event):
    ts, dur = event["ts"], event["dur"]
    if any(type(n) not in (int, float) or not isfinite(n) or n < 0 for n in (ts, dur)):
        raise ValueError("Invalid host profile interval")
    return ts, ts + dur


def summarize(events, steps):
    """Split the first model_run from the later steps of one profiled run.

    ORT trace durations are in microseconds. DML groups partition the same
    events as dml_ops. A zero count means no matching dispatch was visible.
    """
    runs = sorted(_interval(e) for e in events
                  if e.get("cat") == "Session" and e.get("name") == "model_run")
    if type(steps) is not int or steps < 2 or len(runs) != steps:
        raise ValueError("Expected at least two profiled steps and one model_run per step")
    if any(end <= start or (i and runs[i-1][1] > start) for i, (start, end) in enumerate(runs)):
        raise ValueError("Empty or overlapping model_run intervals")
    starts = [ts for ts, _ in runs]
    dml, cpu = defaultdict(lambda: _Series(steps)), defaultdict(lambda: _Series(steps))
    groups = {k: _Series(steps) for k in _GROUPS}
    dml_total, cpu_total, wall = _Series(steps), _Series(steps), _Series(steps)
    for i, (start, end) in enumerate(runs):
        wall.add(i, end - start)
    for event in events:
        if event.get("cat") != "Node" or not event["name"].endswith("_kernel_time"):
            continue
        start, end = _interval(event)
        i = bisect_right(starts, start) - 1
        if i < 0 or end > runs[i][1]:
            raise ValueError("Kernel outside model_run")
        args, dur = event["args"], event["dur"]
        name = event["name"].removesuffix("_kernel_time")
        op = args.get("op_name") or name
        if args.get("provider") == "DmlExecutionProvider":
            dml[op].add(i, dur, name)
            dml_total.add(i, dur)
            groups[_group(op, name, args)].add(i, dur, name)
        elif args.get("provider") == "CPUExecutionProvider":
            cpu[op].add(i, dur, name)
            cpu_total.add(i, dur)
        else:
            raise ValueError("Unknown kernel provider")
    if any(not (a or b) for a, b in zip(dml_total.calls, cpu_total.calls)):
        raise ValueError("Missing kernel events for a profiled step")
    return dict(steps=steps, later_steps=steps-1, model_run=wall.report(),
                dml_total=dml_total.report(), cpu_total=cpu_total.report(),
                dml_ops={op: s.report() for op, s in dml.items()},
                cpu_ops={op: s.report() for op, s in cpu.items()},
                dml_groups={group: s.report() for group, s in groups.items()},
                scope="ORT host dispatch durations in microseconds, including possible waits. "
                      "GPU execution time is unknown. First step separate. All arrays, totals and "
                      "medians exclude it. Groups and operators count the same DML events. "
                      "Fused or unrecognized nodes remain in other.")
