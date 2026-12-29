"""Find recurring bounded upstream regions in ONNX main-graph metadata."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from onnx import AttributeProto as A, GraphProto as G, ModelProto as M, ValueInfoProto as V

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.aimonnx_attrs import read_attributes
from tools.qwen4.aimonnx_captures import capture_counts
from tools.qwen4.aimonnx_patterns import _label
from tools.qwen4.aimonnx_roles import _read, _selected, _Topology
from tools.qwen4.atomic import write_report
from tools.qwen4.dense_hf import _fields, _snapshot


MAX_NODES, MAX_PORTS = 64, 256
MAX_GROUPS, MAX_EXAMPLES = 100, 3
MAX_DETAILS = 8


def _signature(key):
    return sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()


def _differences(reference, variant):
    """Categories of differences between canonical keys, not a graph edit script."""
    left, inputs = reference
    right, other_inputs = variant
    changes = set()
    if len(left) != len(right):
        changes.add("operator")
    if inputs != other_inputs:
        changes.add("shape_or_alias")
    for (a, ports), (b, other_ports) in zip(left, right):
        if a[:3] != b[:3]:
            changes.add("operator")
        if a[4] != b[4]:
            changes.add("attributes")
        if a[3] != b[3] or len(ports) != len(other_ports):
            changes.add("connection_or_port")
        for x, y in zip(ports, other_ports):
            if x != y:
                changes.add("shape_or_alias" if x and y and x[0] == y[0] == "input"
                            else "connection_or_port")
    return sorted(changes)


def _outputs(path, stamp):
    # The role reader intentionally ignores graph ports. Read only their IDs.
    with path.open("rb") as f:
        if _snapshot(os.fstat(f.fileno())) != stamp:
            raise ValueError("ONNX file changed during analysis")
        graph, = [(a, b) for k, w, _, a, b in _fields(f, 0, stamp[-1])
                  if k == M.GRAPH_FIELD_NUMBER and w == 2]
        outputs = set()
        for k, w, _, a, b in _fields(f, *graph):
            if k == G.OUTPUT_FIELD_NUMBER and w == 2:
                raw = _selected(f, _fields(f, a, b), (V.NAME_FIELD_NUMBER,))
                outputs.add(V.FromString(raw).name)
        if _snapshot(os.fstat(f.fileno())) != stamp:
            raise ValueError("ONNX file changed during analysis")
        return outputs


def _value_example(encoded, count):
    attr = A.FromString(bytes.fromhex(encoded))
    # Avoid JSON floating-point conversions, including loss of signed zero.
    if attr.type == A.INT:
        return dict(integer=attr.i, count=count)
    if attr.type == A.INTS:
        return dict(integers=list(attr.ints), count=count)
    return dict(protobuf_hex=encoded, count=count)


def _attribute_check(regions, attributes, nodes):
    """Compare corresponding slots only within one structural signature."""
    values, omitted = defaultdict(Counter), Counter()
    total = 0
    for ids in regions:
        if not total:
            ops = [nodes[i].op_type for i in ids]
        total += 1
        for local, index in enumerate(ids):
            numeric, skipped = attributes[index]
            for name, encoded in numeric:
                values[local, name][encoded] += 1
            for name in skipped:
                omitted[local, name] += 1
    differences, presence = [], []
    changed = missing = 0
    for (node, name), counts in sorted(values.items()):
        absent = total - sum(counts.values()) - omitted[node, name]
        if absent:
            # Defaults depend on operator versions. Explicit vs implicit
            # representation alone does not establish a numeric difference.
            missing += 1
            if len(presence) < MAX_DETAILS:
                presence.append(dict(node=node, op=ops[node], name=name, absent=absent,
                                     explicit=sum(counts.values())))
        if len(counts) < 2:
            continue
        changed += 1
        if len(differences) < MAX_DETAILS:
            ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            differences.append(dict(node=node, op=ops[node], name=name, variants=len(counts),
                                    examples=[_value_example(k, n) for k, n in ordered[:MAX_EXAMPLES]]))
    skipped = [dict(node=node, op=ops[node], name=name, count=count)
               for (node, name), count in sorted(omitted.items())[:MAX_DETAILS]]
    return dict(same=False if changed else None if omitted or missing else True,
                changed_fields=changed, differences=differences,
                presence_changes=missing, presence=presence,
                omitted_fields=len(omitted), omitted=skipped)


class _Regions:
    def __init__(self, nodes, shapes, outputs, depth, attributes, captures):
        self.nodes, self.shapes, self.outputs, self.depth = nodes, shapes, outputs, depth
        if len(attributes) != len(nodes):
            raise ValueError("ONNX node and attribute counts differ")
        self.attributes, self.captures = attributes, captures
        topology = _Topology(nodes, shapes)
        self.producer = topology.producer
        self.ports = {v: p for n in nodes for p, v in enumerate(n.output) if v}
        self.uses = Counter(v for n in nodes for v in n.input if v)
        self.captured = Counter()
        self.captured_by = Counter()
        for uses in captures.values():
            self.captured.update(uses)
            self.captured_by.update(uses.keys())
        for i, n in enumerate(nodes):
            if any(self.producer.get(v, -1) >= i for v in n.input):
                raise ValueError("Graph is not in topological order")
        self.roles = defaultdict(list)
        for role in topology.scan():
            self.roles[min(role["bindings"].values())].append(role)
        self.grouped_pairs = sum(group["matches"] for group in topology.grouped)

    def region(self, root, depth=None):
        # Breadth first, breaking ties by operand position. A shared producer
        # has one canonical slot even if reached at several different depths.
        depth = self.depth if depth is None else depth
        ids = {root: 0}
        frontier = [root]
        ports = metadata = 0
        for distance in range(depth+1):
            if not frontier:
                return None  # The requested radius was not reached.
            following = []
            for i in frontier:
                node = self.nodes[i]
                ports += len(node.input) + len(node.output)
                metadata += len(node.op_type) + len(node.domain) + len(node.overload)
                metadata += sum(a.ByteSize() for a in node.attribute)
                if ports > MAX_PORTS or metadata > 16384:
                    return False
                if distance < depth:
                    for v in node.input:
                        parent = self.producer.get(v)
                        if parent is not None and parent not in ids:
                            if len(ids) == MAX_NODES:
                                return False
                            ids[parent] = len(ids)
                            following.append(parent)
            frontier = following
        external = {}

        def edge(v):
            if not v:
                return None
            src = self.producer.get(v)
            if src in ids:
                return ("node", ids[src], self.ports[v])
            return ("input", external.setdefault(v, len(external)))

        body = tuple((_label(self.nodes[i]), tuple(map(edge, self.nodes[i].input))) for i in ids)
        interface = tuple(self.shapes.get(v) for v in external)
        return (body, interface), ids

    def _refine(self, roots, size):
        """Only extend repeated pairs of hops. Keep singletons and explicit exclusions."""
        variants = {}
        short = oversized = 0
        for root in roots:
            deeper = self.region(root, 3)
            if not deeper:
                oversized += int(deeper is False)
                short += int(deeper is None)
                continue
            key, _ = deeper
            sig = _signature(key)
            if sig not in variants:
                variants[sig] = [root]
                continue
            example = variants[sig]
            if key != self.region(example[0], 3)[0]:
                raise ValueError("Refinement signatures collide")
            example.append(root)
        examples = []
        reference = None
        for sig, members in sorted(variants.items(), key=lambda item: (-len(item[1]), item[0]))[:MAX_EXAMPLES]:
            root = members[0]
            key, ids = self.region(root, 3)
            if reference is None:
                reference = key
            extra = [dict(domain=self.nodes[i].domain, op=self.nodes[i].op_type)
                     for i in list(ids)[size:]]
            attrs = _attribute_check((self.region(i, 3)[1] for i in members), self.attributes, self.nodes)
            examples.append(dict(signature=sig, count=len(members), root=root, extra=extra,
                                 attribute_check=attrs,
                                 differences=_differences(reference, key)))
        covered = len(roots) - short - oversized
        same_structure = covered == len(roots) and len(variants) == 1
        return dict(variants=len(variants), split=len(variants) > 1, too_short=short,
                    covered=covered, same_structure=same_structure,
                    all_same=examples[0]["attribute_check"]["same"] if same_structure else False,
                    oversized=oversized, omitted_variants=len(variants)-len(examples), examples=examples)

    def example(self, ids):
        local = Counter(v for i in ids for v in self.nodes[i].input if v)
        hidden, internal, owners = [], Counter(), Counter()
        for i in ids:
            if i in self.captures:
                uses = self.captures[i]
                internal.update(uses)
                owners.update(uses.keys())
                hidden.append(dict(node=ids[i], values=len(uses), reads=sum(uses.values()),
                                   external_values=sum(self.producer.get(v) not in ids for v in uses)))
        outputs, roles = [], []
        for i in ids:
            for p, v in enumerate(self.nodes[i].output):
                if not v:
                    continue
                nested = self.captured[v]-internal[v]
                outside = self.uses[v]-local[v]+nested
                if ids[i] == 0 or outside or v in self.outputs:
                    outputs.append(dict(node=ids[i], port=p, outside_uses=outside, graph_output=v in self.outputs))
                    if nested:
                        outputs[-1].update(subgraph_uses=nested, captured_by=self.captured_by[v]-owners[v])
            for r in self.roles.get(i, ()):
                if all(k in ids for k in r["bindings"].values()):
                    roles.append(dict(role=r["role"], status=r["status"],
                                      bindings={k: ids[j] for k, j in r["bindings"].items()}))
        return dict(root=next(iter(ids)), nodes=list(ids), outputs=outputs, roles=roles,
                    hidden_inputs=hidden)

    def report(self):
        # Retain only root IDs in the first pass. Compare the complete keys on
        # the second pass before counting a match, keeping few examples.
        buckets = defaultdict(list)
        skipped = 0
        for i, node in enumerate(self.nodes):
            if not any(node.output):
                continue
            region = self.region(i)
            if not region:
                skipped += int(region is False)
                continue
            key, ids = region
            digest = _signature(key)
            buckets[len(ids), digest].append(i)
        repeated = [(size, sig, roots) for (size, sig), roots in buckets.items() if len(roots) >= 2]
        repeated.sort(key=lambda t: (-t[0]*len(t[2]), t[1]))
        groups, used = [], set()
        disjoint = 0
        for size, signature, roots in repeated:
            seen, count, examples = set(), 0, []
            reference = None
            for root in roots:
                key, ids = self.region(root)
                if reference is None:
                    reference = key
                elif key != reference:
                    raise ValueError("Region signatures collide")
                if seen.isdisjoint(ids):
                    count += 1
                    seen.update(ids)
                if used.isdisjoint(ids):
                    disjoint += 1
                    used.update(ids)
                if len(groups) < MAX_GROUPS and len(examples) < MAX_EXAMPLES:
                    examples.append(self.example(ids))
            if len(groups) < MAX_GROUPS:
                body, interface = reference
                steps = [dict(domain=label[0], op=label[1], overload=label[2], outputs=list(label[3]),
                              attributes=dict(label[4]), inputs=[list(v) if v else None for v in edges])
                         for label, edges in body]
                attrs = _attribute_check((self.region(i)[1] for i in roots), self.attributes, self.nodes)
                groups.append(dict(signature=signature, size=size, count=len(roots), disjoint=count,
                                   attribute_check=attrs,
                                   inputs=[list(v) if v is not None else None for v in interface],
                                   steps=steps, examples=examples))
                if self.depth == 2:
                    groups[-1]["depth3"] = self._refine(roots, size)
        return dict(schema="aimonnx-regions-v2", diagnostic_only=True, optimization_accepted=False,
                    depth=self.depth, node_count=len(self.nodes), skipped_oversize=skipped,
                    subgraph_uses=sum(self.captured.values()),
                    attribute_differences_shown=sum(g["attribute_check"]["same"] is False for g in groups),
                    attribute_omissions_shown=sum(bool(g["attribute_check"]["omitted_fields"]) for g in groups),
                    attribute_unknown_shown=sum(g["attribute_check"]["same"] is None for g in groups),
                    grouped_pairs_in_graph=self.grouped_pairs,
                    repeated_groups=len(repeated), repeated_roots=sum(len(t[2]) for t in repeated),
                    disjoint_occurrences=disjoint, disjoint_nodes=len(used),
                    split_groups_shown=(sum(g["depth3"]["split"] for g in groups) if self.depth == 2 else None),
                    omitted_groups=len(repeated)-len(groups), groups=groups,
                    scope="Explicit main-graph edges at the requested upstream radius. Step 0 is the root. "
                          "Depth 2 tests listed groups at depth 3, including singleton variants. "
                          "Depth 3 differences compare each shown variant with the first example. "
                          "Structural keys retain v1's selected attributes. Attribute checks compare small "
                          "explicit numeric fields by local node. All_same requires one structural variant "
                          "covering every root and matching attributes. Null indicates omitted fields or "
                          "implicit defaults. Initializer values are never compared. Subgraph uses count "
                          "static captures including branch outputs. Examples distinguish captures by "
                          "outside consumers from hidden inputs of contained nodes. Neither affects grouping. "
                          "Input slots hold initializer shapes or null for boundary values. Attributes are "
                          "selected ONNX fields encoded in hex. Examples list original node indices in local "
                          "order, local outputs including side uses, and contained individual roles. "
                          "Grouped pairs are counted for the graph only, not assigned to examples. External consumers "
                          "and roles do not define signatures. Greedy counts per group and across groups "
                          "are separate lower bounds. No semantic, execution or RAM savings claim.")


def inspect(path, *, depth=3):
    if type(depth) is not int or depth not in (2, 3):
        raise ValueError("Expected depth 2 or 3")
    path = Path(path)
    stamp = _snapshot(path.stat())
    nodes, shapes = _read(path)
    attributes = read_attributes(path, stamp)
    captures = capture_counts(path, stamp)
    return _Regions(nodes, shapes, _outputs(path, stamp), depth, attributes, captures).report()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--depth", type=int, choices=(2, 3), default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = inspect(args.model, depth=args.depth)
        write_report(args.output, report)
    except Exception as exc:
        print(f"AIMONNX region inspection failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in report.items() if k not in ("groups", "scope")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
