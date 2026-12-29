"""Audit role and neighborhood invariance on ONNX main-graph metadata only."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.aimonnx_patterns import _windows
from tools.qwen4.aimonnx_roles import _read, _Topology
from tools.qwen4.atomic import write_report


SEED = 250607
TRIALS = 4


def _rename(nodes, shapes, rng):
    # Rename all edges consistently, including graph boundaries. Preserve the
    # empty string, which denotes an absent optional input or output.
    ids = set(shapes)
    for node in nodes:
        ids.update(node.input)
        ids.update(node.output)
    ids.discard("")
    prefix = f"v{rng.getrandbits(64):016x}_"
    while any(v.startswith(prefix) for v in ids):
        prefix += "_"
    labels = list(range(len(ids) + len(nodes)))
    rng.shuffle(labels)
    mapping = {v: prefix+str(labels.pop()) for v in sorted(ids)}
    mapping[""] = ""
    renamed = []
    for node in nodes:
        copy = deepcopy(node)
        copy.name = prefix+str(labels.pop())
        copy.input[:] = [mapping[v] for v in node.input]
        copy.output[:] = [mapping[v] for v in node.output]
        renamed.append(copy)
    return renamed, {mapping[v]: dims for v, dims in shapes.items()}


def _order(nodes, rng):
    """Random Kahn traversal. Use a different first choice whenever possible."""
    producer = {v: i for i, n in enumerate(nodes) for v in n.output if v}
    children = [[] for _ in nodes]
    degree = []
    for i, n in enumerate(nodes):
        parents = {producer[v] for v in n.input if v in producer}
        for parent in parents:
            if parent >= i:
                raise ValueError("Expected topologically ordered input")
            children[parent].append(i)
        degree.append(len(parents))
    ready = [i for i, count in enumerate(degree) if count == 0]
    order = []
    moved = False
    while ready:
        choices = len(ready)
        if not moved and choices > 1:
            k = ready.index(len(order))
            ready[k], ready[-1] = ready[-1], ready[k]
            choices -= 1
            moved = True
        k = rng.randrange(choices)
        i = ready[k]
        ready[k] = ready[-1]
        ready.pop()
        order.append(i)
        for j in children[i]:
            degree[j] -= 1
            if not degree[j]:
                ready.append(j)
    return order


def _keys(nodes, shapes, original):
    # Compare complete signatures, bindings and multiplicities, not digests
    # or summary counts. Serialization distance may legitimately change.
    roles = Counter()
    topology = _Topology(nodes, shapes)

    def mapped(item):
        return tuple(sorted((k, original[i]) for k, i in item["bindings"].items()))

    for f in topology.scan():
        bindings = mapped(f)
        members = tuple(sorted((original[n["index"]], n["domain"], n["op"]) for n in f["nodes"]))
        roles[f["role"], f["status"], f["evidence"], bindings, members] += 1
    for group in topology.grouped:
        # Compare exactly what the grouped report claims, without expanding
        # an entire table into a quadratic list of hypothetical pairings.
        ends = tuple(tuple(sorted((mapped(item), item["matches"]) for item in group[k]))
                     for k in ("lookups", "projections"))
        roles[group["role"], group["status"], group["evidence"], "grouped", ends] += group["matches"]
    roots = {}
    for signature, occurrence in _windows(nodes, shapes):
        root = original[occurrence["root"]]
        if root in roots:
            raise ValueError("Duplicate window root")
        roots[root] = signature, tuple(sorted(original[j] for j in occurrence["nodes"]))
    return roles, roots


def _compare(reference, observed):
    roles, roots = reference
    actual, windows = observed
    lost = sum((roles-actual).values())
    added = sum((actual-roles).values())
    changed = sorted(k for k in roots.keys() | windows.keys() if roots.get(k) != windows.get(k))
    return dict(changed_roles=max(lost, added), lost_roles=lost, added_roles=added,
                changed_windows=len(changed), example_changed_roots=changed[:8])


def audit(path, *, seed=SEED, trials=TRIALS):
    """Perform separate renaming, ordering and combined perturbations in memory."""
    if type(seed) is not int or type(trials) is not int or not 1 <= trials <= 100:
        raise ValueError("Expected an integer seed and 1 to 100 trials")
    nodes, shapes = _read(path)
    rng = random.Random(seed)
    identity = list(range(len(nodes)))
    reference = _keys(nodes, shapes, identity)
    roles, roots = reference
    runs = []
    for t in range(trials):
        renamed, weights = _rename(nodes, shapes, rng)
        order = _order(nodes, rng)
        moved = sum(i != j for i, j in enumerate(order))
        runs.append(dict(trial=t, variant="rename", moved=0,
                         **_compare(reference, _keys(renamed, weights, identity))))
        if moved:
            for kind, source, dims in (("shuffle", nodes, shapes), ("both", renamed, weights)):
                observed = _keys([source[i] for i in order], dims, order)
                runs.append(dict(trial=t, variant=kind, moved=moved, **_compare(reference, observed)))
    changed_roles = sum(r["changed_roles"] for r in runs)
    changed_windows = sum(r["changed_windows"] for r in runs)
    order_tested = any(r["moved"] for r in runs)
    invariant = None
    if changed_roles or changed_windows:
        invariant = False
    elif order_tested and (roles or roots):
        invariant = True
    return dict(schema="aimonnx-roles-audit-v1", diagnostic_only=True, optimization_accepted=False,
                seed=seed, trials=trials, node_count=len(nodes), role_count=sum(roles.values()),
                uncertain_roles=sum(n for k, n in roles.items() if k[1] == "hypothesis"),
                window_count=len(roots), order_tested=order_tested, invariant=invariant,
                changed_roles=changed_roles, changed_windows=changed_windows, runs=runs,
                scope="Explicit main-graph edges only. Grouped ties compare endpoint counts and totals, "
                      "without individual pair assignments. Changes sum over variants, counting the larger "
                      "of lost and added role instances per comparison and unequal windows by root. "
                      "A null result means no alternate order or no findings. Stable hypotheses and "
                      "coarse windows still require review. No numeric or semantic equivalence follows.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--trials", type=int, default=TRIALS)
    args = parser.parse_args(argv)
    try:
        report = audit(args.path, seed=args.seed, trials=args.trials)
        write_report(args.output, report)
    except Exception as exc:
        print(f"AIMONNX metadata audit failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in report.items() if k not in ("runs", "scope")}))
    return 1 if report["invariant"] is False else 0


if __name__ == "__main__":
    sys.exit(main())
