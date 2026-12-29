"""Find repeated, possibly interleaved ONNX neighborhoods for human review.

A candidate contains one result-producing operation and its immediate producers.
IDs join edges but never label a pattern. This is intentionally a *coarse*
signature. Missing attributes, opsets and tensor values preclude substitution.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from google.protobuf.message import DecodeError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.aimonnx_roles import _read
from tools.qwen4.atomic import write_report


def _label(node):
    # Only the small numeric attributes selected by the metadata reader.
    # Keep explicit defaults distinct from missing values, even on square weights.
    attrs = tuple(sorted((a.name, a.SerializeToString(deterministic=True).hex()) for a in node.attribute))
    return node.domain, node.op_type, node.overload, tuple(bool(v) for v in node.output), attrs


def _windows(nodes, shapes):
    producer = {}
    for i, node in enumerate(nodes):
        for port, value in enumerate(node.output):
            if value:
                if value in producer or value in shapes:
                    raise ValueError("Ambiguous producer")
                producer[value] = i, port

    for i, node in enumerate(nodes):
        if not node.op_type or not any(node.output):
            continue
        parents = {}
        for value in node.input:
            if value in producer:
                j, _ = producer[value]
                if j >= i:
                    raise ValueError("Graph is not in topological order")
                parents.setdefault(j, len(parents))
        if not parents:
            continue
        # Canonical parent order follows input ports, not node serialization.
        external = {}

        def operand(value):
            if not value:
                return ("missing",)
            if value in producer:
                source, port = producer[value]
                if source in parents:
                    return ("parent", parents[source], port)
            slot = external.setdefault(value, len(external))
            if value in shapes:
                return "initializer", slot, shapes[value]
            return "boundary", slot

        body = tuple((_label(nodes[j]), tuple(map(operand, nodes[j].input))) for j in (*parents, i))
        members = sorted([*parents, i])
        yield body, dict(root=i, nodes=members, interleaved=i-members[0]+1 != len(members))


def inspect(path):
    nodes, shapes = _read(path)
    groups = defaultdict(list)
    for key, occurrence in _windows(nodes, shapes):
        groups[key].append(occurrence)
    repeated = []
    for key, occurrences in groups.items():
        if len(occurrences) < 2:
            continue
        encoded = json.dumps(key, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        repeated.append(dict(signature=sha256(encoded).hexdigest(),
                             operators=[term[0][1] for term in key],
                             domains=[term[0][0] for term in key],
                             occurrences=occurrences,
                             count=len(occurrences),
                             interleaved=sum(c["interleaved"] for c in occurrences)))
    repeated.sort(key=lambda r: (-r["count"], r["signature"]))
    return dict(schema="aimonnx-neighborhoods-1", node_count=len(nodes),
                diagnostic_only=True, optimization_accepted=False,
                repeated_groups=len(repeated), repeated_roots=sum(r["count"] for r in repeated),
                interleaved_roots=sum(r["interleaved"] for r in repeated), groups=repeated,
                scope="One-hop main-graph motifs by operator, domain, ports, input reuse and initializer shape. "
                      "May overlap. Selected numeric attributes only. Opsets, boundary types and semantics unverified. "
                      "Never merge weights or rewrite the graph from this report.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        report = inspect(args.model)
        write_report(args.output, report)
    except (OSError, ValueError, TypeError, ArithmeticError, KeyError, DecodeError) as exc:
        print(f"Cannot analyze neighborhoods: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in ("node_count", "repeated_groups", "repeated_roots",
                                           "interleaved_roots")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
