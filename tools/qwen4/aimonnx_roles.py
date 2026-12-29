"""Describe selected LLM motifs in an ONNX main graph, without running it.

Value IDs are used only to join edges. No node labels, weight payloads,
external files or model-specific layer numbers participate in recognition.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys

from onnx import AttributeProto as A, GraphProto as G, ModelProto as M, NodeProto as N, TensorProto as T
from onnx.helper import get_attribute_value

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report
from tools.qwen4.dense_hf import _fields, _metadata, _snapshot


_STD = ("", "ai.onnx")
_MS = "com.microsoft"
_PAIR_LIMIT = 16  # Per table and orientation. Never select an arbitrary prefix.
_MASK_BITS = 512
_ATTRS = {
    ("", "Transpose"): {"perm": A.INTS},
    ("", "Gemm"): {"alpha": A.FLOAT, "beta": A.FLOAT, "transA": A.INT, "transB": A.INT},
    ("", "Gather"): {"axis": A.INT},
    ("", "ReduceMean"): {"axes": A.INTS, "keepdims": A.INT},
    ("", "RMSNormalization"): {"axis": A.INT},
    ("", "SimplifiedLayerNormalization"): {"axis": A.INT},
    (_MS, "MatMulNBits"): {"K": A.INT, "N": A.INT},
    (_MS, "SimplifiedLayerNormalization"): {"axis": A.INT},
    (_MS, "SkipSimplifiedLayerNormalization"): {"axis": A.INT},
}
_VALUE = {A.INT: A.I_FIELD_NUMBER, A.FLOAT: A.F_FIELD_NUMBER, A.INTS: A.INTS_FIELD_NUMBER}


def _selected(f, fields, keep):
    parts = [(p, q) for k, _, p, _, q in fields if k in keep]
    if sum(q-p for p, q in parts) > 1 << 20:
        raise ValueError("Oversized ONNX metadata")
    return b"".join(_metadata(f, p, q) for p, q in parts)


def _attributes(f, fields, node):
    """Read only the scalar/list fields used by a supported operator."""
    domain = "" if node.domain in _STD else node.domain
    wanted = _ATTRS.get((domain, node.op_type))
    if node.overload or not wanted:
        return
    seen = set()
    for k, _, _, p, q in fields:
        if k != N.ATTRIBUTE_FIELD_NUMBER:
            continue
        parts = list(_fields(f, p, q))
        attr = A.FromString(_selected(f, parts, (A.NAME_FIELD_NUMBER, A.TYPE_FIELD_NUMBER)))
        if attr.name not in wanted:
            continue
        if attr.type != wanted[attr.name] or attr.name in seen:
            raise ValueError("Unexpected or duplicate ONNX role attribute")
        seen.add(attr.name)
        attr.MergeFromString(_selected(f, parts, (_VALUE[attr.type],)))
        if attr.type != A.INTS and not (attr.HasField("i") or attr.HasField("f")):
            raise ValueError("Missing ONNX role attribute value")
        node.attribute.add().CopyFrom(attr)


def _read(path):
    """Skip inline weights and Constant payloads as well as external_data."""
    nodes, shapes = [], {}
    with Path(path).open("rb") as f:
        stamp = _snapshot(os.fstat(f.fileno()))
        graphs = [(p, q) for k, w, _, p, q in _fields(f, 0, stamp[-1])
                  if k == M.GRAPH_FIELD_NUMBER and w == 2]
        if len(graphs) != 1:
            raise ValueError("Expected one ONNX main graph")
        for field, wire, _, start, end in _fields(f, *graphs[0]):
            if field not in (G.NODE_FIELD_NUMBER, G.INITIALIZER_FIELD_NUMBER):
                continue
            if wire != 2:
                raise ValueError("Malformed ONNX message")
            fields = list(_fields(f, start, end))
            if field == G.INITIALIZER_FIELD_NUMBER:
                t = T.FromString(_selected(f, fields, (T.NAME_FIELD_NUMBER, T.DIMS_FIELD_NUMBER)))
                if not t.name or t.name in shapes:
                    raise ValueError("Missing or repeated initializer ID")
                shapes[t.name] = tuple(t.dims)
            else:
                node = N.FromString(_selected(f, fields, (N.INPUT_FIELD_NUMBER, N.OUTPUT_FIELD_NUMBER,
                                                         N.OP_TYPE_FIELD_NUMBER, N.DOMAIN_FIELD_NUMBER,
                                                         N.OVERLOAD_FIELD_NUMBER)))
                _attributes(f, fields, node)
                nodes.append(node)
        if _snapshot(os.fstat(f.fileno())) != stamp:
            raise ValueError("Model changed during inspection")
    return nodes, shapes


def _attr(node, key, default):
    return next((get_attribute_value(a) for a in node.attribute if a.name == key), default)


def _op(node):
    if node.domain in _STD and not node.overload:
        return node.op_type
    return None


def _both(node):
    if len(node.input) == 2 and all(node.input):
        yield node.input[0], node.input[1]
        yield node.input[1], node.input[0]


@dataclass(frozen=True)
class _Projection:
    index: int
    source: str
    weight: str
    shape: tuple
    transposed: bool
    transpose: int | None


class _Topology:
    def __init__(self, nodes, shapes):
        self.nodes, self.shapes = nodes, shapes
        self.findings, self.producer, self.projections = [], {}, {}
        self.grouped = []
        self.users = defaultdict(list)
        for i, n in enumerate(nodes):
            for value in n.output:
                if value:
                    if value in shapes or value in self.producer:
                        raise ValueError("Ambiguous producer of an ONNX value")
                    self.producer[value] = i
            for value in set(n.input):
                if value:
                    self.users[value].append(i)
        for i, n in enumerate(nodes):
            if n.output and n.output[0] and (p := self._projection(i, n)):
                self.projections[n.output[0]] = p

    def _via(self, value, op, arity):
        i = self.producer.get(value)
        if i is not None:
            n = self.nodes[i]
            if _op(n) == op and len(n.input) == arity and all(n.input) and n.output[0] == value:
                return i
        return None

    def _projection(self, i, node):
        if len(node.input) < 2 or not all(node.input[:2]):
            return None
        x, w = node.input[:2]
        if node.domain == _MS and node.op_type == "MatMulNBits" and not node.overload:
            dims = (_attr(node, "K", 0), _attr(node, "N", 0))
            if min(dims) > 0 and w in self.shapes and len(node.input) >= 3 and node.input[2]:
                return _Projection(i, x, w, dims, False, None)
            return None
        if _op(node) == "Gemm" and len(node.input) <= 3 and _attr(node, "transA", 0) == 0:
            alpha, beta = _attr(node, "alpha", 1.), _attr(node, "beta", 1.)
            trans_b = _attr(node, "transB", 0)
            if not math.isfinite(alpha) or not alpha or not math.isfinite(beta) or trans_b not in (0, 1):
                return None
            if len(node.input) == 3 and node.input[2] and beta and node.input[2] not in self.shapes:
                return None  # An additional dynamic summand may be an independent branch.
            transposed = trans_b == 1
        elif _op(node) == "MatMul" and len(node.input) == 2:
            transposed = False
        else:
            return None
        t = self._via(w, "Transpose", 1)
        if t is not None:
            if _attr(self.nodes[t], "perm", [1, 0]) != [1, 0]:
                return None
            w, transposed = self.nodes[t].input[0], not transposed
        shape = self.shapes.get(w, ())
        if len(shape) == 2 and min(shape) > 0:
            return _Projection(i, x, w, shape[::-1] if transposed else shape, transposed, t)
        return None

    def _reach(self, sources, targets, *, reverse=False):
        """Bound each edge to one chunk of reachability bits, even for a dense table."""
        for start in range(0, len(sources), _MASK_BITS):
            bits, allowed = {}, defaultdict(int)
            for j, (table, value, _) in enumerate(sources[start:start+_MASK_BITS]):
                bits[value] = bits.get(value, 0) | (1 << j)
                allowed[table] |= 1 << j
            for n in reversed(self.nodes) if reverse else self.nodes:
                inputs, outputs = (n.output, n.input) if reverse else (n.input, n.output)
                mask = 0
                for v in inputs:
                    mask |= bits.get(v, 0)
                if mask:
                    for v in outputs:
                        if v:
                            bits[v] = bits.get(v, 0) | mask
            for i, (table, value, _) in enumerate(targets):
                matches = bits.get(value, 0) & allowed.get(table, 0)
                if matches:
                    yield i, start, matches

    def _tied(self, lookups):
        ends = []
        for p in self.projections.values():
            table = p.weight, p.transposed
            if table in lookups and _op(self.nodes[p.index]) in ("MatMul", "Gemm"):
                binding = dict(projection=p.index)
                if p.transpose is not None:
                    binding["transpose"] = p.transpose
                ends.append((table, p.source, binding))
        if not ends:
            return
        tables = {t for t, _, _ in ends}
        starts = [(t, self.nodes[b.get("reorder", b["gather"])].output[0], b)
                  for t, bindings in lookups.items() if t in tables for b in bindings]
        if any(self.producer.get(v, -1) >= i for i, n in enumerate(self.nodes) for v in n.input):
            raise ValueError("Expected topologically ordered ONNX nodes")
        # Count distinct reachable endpoints, not paths through residual branches.
        totals, per_end, pairs = Counter(), Counter(), defaultdict(list)
        for i, start, mask in self._reach(starts, ends):
            table, _, projection = ends[i]
            totals[table] += mask.bit_count()
            per_end[i] += mask.bit_count()
            if totals[table] > _PAIR_LIMIT:
                pairs.pop(table, None)
                continue
            while mask:
                bit = mask & -mask
                pairs[table].append((starts[start+bit.bit_length()-1][2], projection))
                mask ^= bit

        grouped = {t for t, count in totals.items() if count > _PAIR_LIMIT}
        endpoints = defaultdict(lambda: dict(lookups=[], projections=[]))
        if grouped:
            # Reverse propagation supplies lookup degrees without retaining
            # a potentially quadratic incidence matrix or enumerating all pairs.
            dense_ends = []
            for i, (table, value, binding) in enumerate(ends):
                if table in grouped and per_end[i]:
                    dense_ends.append((table, value, binding))
                    endpoints[table]["projections"].append(dict(bindings=binding, matches=per_end[i]))
            per_start = Counter()
            for i, _, mask in self._reach(dense_ends, starts, reverse=True):
                per_start[i] += mask.bit_count()
            for i, (table, _, binding) in enumerate(starts):
                if per_start[i]:
                    endpoints[table]["lookups"].append(dict(bindings=binding, matches=per_start[i]))

        for table, count in totals.items():
            layout = ("Gather rows and transposed projection" if table[1] else
                      "Gather columns, reorder [1,2,0] and direct projection")
            evidence = (layout + " share one initializer. Lookup reaches projection data input. "
                        "Token and logits semantics unverified.")
            if table in grouped:
                self.grouped.append(dict(role="tied_embedding_projection", status="hypothesis",
                                         evidence=evidence, matches=count, **endpoints[table]))
            else:
                for lookup, projection in pairs[table]:
                    self._emit("tied_embedding_projection", "hypothesis", evidence, **lookup, **projection)

    def _emit(self, role, status, evidence, **bindings):
        nodes = [dict(index=i, op=self.nodes[i].op_type, domain=self.nodes[i].domain)
                 for i in sorted(set(bindings.values()))]
        self.findings.append(dict(role=role, status=status, evidence=evidence, bindings=bindings, nodes=nodes))

    def _activation(self, i, node):
        for x, s in _both(node):
            sig = self._via(s, "Sigmoid", 1)
            if sig is None or self.nodes[sig].input[0] != x:
                continue
            self._emit("silu", "pattern", "Mul(x, Sigmoid(x)) with identical x edges.", sigmoid=sig, silu=i)
            gate = self.projections.get(x)
            if gate is None:
                continue
            for j in self.users[node.output[0]]:
                product = self.nodes[j]
                if _op(product) != "Mul" or not product.output:
                    continue
                for a, b in _both(product):
                    up = self.projections.get(b)
                    if (a != node.output[0] or not up or up.index == gate.index
                            or up.source != gate.source or up.shape != gate.shape):
                        continue
                    for k in self.users[product.output[0]]:
                        n = self.nodes[k]
                        down = self.projections.get(n.output[0]) if n.output else None
                        if down and down.source == product.output[0] and down.shape == gate.shape[::-1]:
                            self._emit("gated_mlp", "pattern",
                                       "Two projections of the same input, SiLU(gate) * up, then projection back.",
                                       gate=gate.index, sigmoid=sig, silu=i, up=up.index, product=j, down=k)

    def _rms(self, i, node):
        # A scalar's value and the sign of epsilon are unknown without data.
        for normalized, scale in _both(node):
            div = self._via(normalized, "Div", 2)
            if div is None or len(self.shapes.get(scale, ())) != 1:
                continue
            x, denominator = self.nodes[div].input
            root = self._via(denominator, "Sqrt", 1)
            if root is None:
                continue
            add = self._via(self.nodes[root].input[0], "Add", 2)
            if add is None:
                continue
            for y, eps in _both(self.nodes[add]):
                avg = self._via(y, "ReduceMean", 1)
                if avg is None or self.shapes.get(eps) not in ((), (1,)):
                    continue
                reduction = self.nodes[avg]
                square = self._via(reduction.input[0], "Mul", 2)
                if (square is not None and list(self.nodes[square].input) == [x, x]
                        and _attr(reduction, "axes", []) == [-1] and _attr(reduction, "keepdims", 1) == 1):
                    self._emit("rms_norm", "hypothesis", "Scale * x / sqrt(mean_last(x*x) + scalar). "
                               "Scalar value unverified.", square=square, mean=avg, add=add,
                               sqrt=root, divide=div, scale=i)

    def _attention(self, i, node):
        if len(node.input) < 3 or not all(node.input[:3]):
            return  # Packed QKV needs a different proof.
        bindings, projections = {"attention": i}, []
        for slot, value in zip(("q", "k", "v"), node.input[:3], strict=True):
            j = self.producer.get(value)
            if j is not None and slot != "v":
                n = self.nodes[j]
                if (n.op_type == "RotaryEmbedding" and n.domain in (*_STD, _MS)
                        and not n.overload and n.output[0] == value and n.input):
                    bindings[slot+"_rotary"] = j
                    value = n.input[0]
            p = self.projections.get(value)
            if p is None:
                return
            projections.append(p)
            bindings[slot] = p.index
        q, k, v = projections
        if (len({p.index for p in projections}) == 3 and q.source == k.source == v.source
                and q.shape[0] == k.shape[0] and k.shape == v.shape and q.shape[1] % k.shape[1] == 0):
            self._emit("qkv", "pattern", "Distinct projections of one input reach attention ports 0, 1, 2.",
                       **bindings)

    def _ms_source(self, value, kinds, required):
        i = self.producer.get(value)
        if i is not None:
            n = self.nodes[i]
            if (n.domain == _MS and n.op_type in kinds and not n.overload and n.output[0] == value
                    and all(k < len(n.input) and n.input[k] for k in required)):
                return i
        return None

    def _delta_path(self, i, node):
        # Match edges and ports only. Do not equate implementations, layouts or states.
        if len(node.input) < 3 or not all(node.input[:3]):
            return
        reshape = self._via(node.input[0], "Reshape", 2)
        if reshape is None:
            return
        delta = self._ms_source(self.nodes[reshape].input[0], ("GatedDeltaNet",), (0, 4, 5, 6))
        if delta is None:
            return
        value = self.nodes[delta].input[0]
        transpose = self._via(value, "Transpose", 1)
        if transpose is not None:
            value = self.nodes[transpose].input[0]
        conv = self._ms_source(value, ("CausalConvWithState",), (0, 1, 3))
        if conv is not None:
            extra = dict(transpose=transpose) if transpose is not None else {}
            self._emit("stateful_delta_path", "pattern",
                       "CausalConvWithState output 0 reaches GatedDeltaNet input 0, "
                       "then output 0 reaches GatedRMSNorm input 0 through Reshape.",
                       conv=conv, delta=delta, reshape=reshape, norm=i, **extra)

    def _expert_path(self, i, node):
        if len(node.input) < 3 or not all(node.input[:3]):
            return
        expert = self._ms_source(node.input[0], ("QMoE", "MoEPacked"), (0, 1, 2))
        side = self._ms_source(node.input[1], ("MatMulNBits",), (0, 1, 2))
        if expert is not None and side is not None:
            self._emit("gated_expert_path", "pattern",
                       "Expert output 0 and quantized projection output 0 reach GatedAdd inputs 0 and 1.",
                       expert=expert, side=side, merge=i)

    def scan(self):
        lookups = defaultdict(list)
        for i, n in enumerate(self.nodes):
            if not n.output or not n.output[0] or n.overload:
                continue
            op = _op(n)
            if op == "Mul":
                self._activation(i, n)
                self._rms(i, n)
            elif n.domain == _MS and n.op_type == "GatedRMSNorm":
                self._delta_path(i, n)
            elif n.domain == _MS and n.op_type == "GatedAdd":
                self._expert_path(i, n)
            elif (op == "Gather" and len(n.input) == 2 and all(n.input)
                  and len(self.shapes.get(n.input[0], ())) == 2):
                axis = _attr(n, "axis", 0)
                if axis in (0, -2):
                    lookups[n.input[0], True].append(dict(gather=i))
                elif axis in (1, -1):
                    for j in self.users[n.output[0]]:
                        u = self.nodes[j]
                        if (_op(u) == "Transpose" and len(u.input) == 1 and u.output and u.output[0]
                                and _attr(u, "perm", []) == [1, 2, 0]):
                            lookups[n.input[0], False].append(dict(gather=i, reorder=j))
            elif op == "Attention" or (n.domain == _MS and n.op_type in ("GroupQueryAttention", "MultiHeadAttention")):
                self._attention(i, n)
            elif (op in ("RMSNormalization", "SimplifiedLayerNormalization")
                  or n.domain == _MS and n.op_type in ("SimplifiedLayerNormalization", "SkipSimplifiedLayerNormalization")):
                scale = 2 if n.op_type == "SkipSimplifiedLayerNormalization" else 1
                if (len(n.input) > scale and all(n.input[:scale+1]) and _attr(n, "axis", -1) == -1
                        and len(self.shapes.get(n.input[scale], ())) == 1):
                    self._emit("rms_norm", "pattern", "Fused RMS operator with last axis and vector scale.", norm=i)
        self._tied(lookups)
        return self.findings


def analyse(path):
    nodes, shapes = _read(path)
    topology = _Topology(nodes, shapes)
    findings = topology.scan()
    counts = Counter(r["role"] for r in findings)
    for group in topology.grouped:
        counts[group["role"]] += group["matches"]
    return dict(schema="aimonnx-roles-v1", diagnostic_only=True, optimization_accepted=False,
                scope="Selected main-graph motifs only. Findings may overlap. No numeric equivalence, "
                      "learned semantics, execution order or memory savings are inferred. "
                      "Counts include grouped pairs. Above the per-table layout limit, grouped records "
                      "give reachable pair totals and endpoint counts, not individual pair assignments.",
                node_count=len(nodes), counts=dict(counts), findings=findings,
                pair_limit=_PAIR_LIMIT, grouped=topology.grouped)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = analyse(args.path)
        write_report(args.output, report)
    except Exception as exc:
        print(f"AIMONNX role inspection failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report["counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
