"""Count main-graph values used in nested ONNX graphs, reading only IDs."""

from collections import ChainMap, Counter, defaultdict
import os
from pathlib import Path

from onnx import (AttributeProto as A, GraphProto as G, ModelProto as M, NodeProto as N,
                  SparseTensorProto as S, TensorProto as T, ValueInfoProto as V)

from tools.qwen4.dense_hf import _fields, _metadata, _snapshot


_MAX_DEPTH = 32
_MAX_FIELDS = 2_000_000
_MAX_NAME_BYTES = 64 << 20
# An AttributeProto has one value kind. Its type tag may follow a long
# unpacked list, so stop at the first non-graph value, never at its metadata.
_NON_GRAPH = {
    A.F_FIELD_NUMBER, A.I_FIELD_NUMBER, A.S_FIELD_NUMBER, A.T_FIELD_NUMBER,
    A.SPARSE_TENSOR_FIELD_NUMBER, A.TP_FIELD_NUMBER, A.FLOATS_FIELD_NUMBER,
    A.INTS_FIELD_NUMBER, A.STRINGS_FIELD_NUMBER, A.TENSORS_FIELD_NUMBER,
    A.SPARSE_TENSORS_FIELD_NUMBER, A.TYPE_PROTOS_FIELD_NUMBER,
}


def _scan(f, size):
    remaining, name_bytes = _MAX_FIELDS, _MAX_NAME_BYTES
    uses = defaultdict(Counter)

    def fields(start, end, *keep, stop_at=()):
        nonlocal remaining
        for key, wire, _, a, b in _fields(f, start, end):
            remaining -= 1
            if remaining < 0:
                raise ValueError("Too many ONNX fields in capture analysis")
            if key in stop_at:
                return
            if key in keep:
                if wire != 2:
                    raise ValueError("Invalid ONNX field in capture analysis")
                yield key, a, b

    def text(a, b):
        nonlocal name_bytes
        name_bytes -= b - a
        if name_bytes < 0:
            raise ValueError("ONNX capture names exceed the metadata limit")
        return _metadata(f, a, b).decode("utf-8")

    def name(a, b, field):
        found = [text(p, q) for _, p, q in fields(a, b, field)]
        if len(found) != 1 or not found[0]:
            raise ValueError("Missing or repeated ONNX value name")
        return found[0]

    def visit(start, end, outer, depth, owner=None):
        if depth > _MAX_DEPTH:
            raise ValueError("ONNX capture nesting exceeds the limit")
        # A binding is true only in the main graph. Local bindings hide it
        # throughout this graph and its descendants, never in sibling scopes.
        local = {}
        visible = outer.new_child(local)
        unresolved = set()

        def read(value):
            if not value:
                return
            binding = visible.get(value)
            if binding:
                uses[owner][value] += 1
            elif binding is None:
                unresolved.add(value)

        nodes, returns = [], []
        for key, a, b in fields(start, end, G.NODE_FIELD_NUMBER, G.INPUT_FIELD_NUMBER,
                                G.OUTPUT_FIELD_NUMBER, G.INITIALIZER_FIELD_NUMBER,
                                G.SPARSE_INITIALIZER_FIELD_NUMBER):
            if key == G.NODE_FIELD_NUMBER:
                nodes.append((a, b))
            elif key == G.OUTPUT_FIELD_NUMBER:
                if depth:
                    returns.append(name(a, b, V.NAME_FIELD_NUMBER))
            elif key == G.INPUT_FIELD_NUMBER:
                local[name(a, b, V.NAME_FIELD_NUMBER)] = depth == 0
            else:
                if key == G.SPARSE_INITIALIZER_FIELD_NUMBER:
                    (_, a, b), = fields(a, b, S.VALUES_FIELD_NUMBER)
                local[name(a, b, T.NAME_FIELD_NUMBER)] = depth == 0

        # Graph inputs and initializers may follow nodes on the wire. Node
        # outputs, on the other hand, become visible in topological order.
        for i, (a, b) in enumerate(nodes):
            outputs = []
            for key, p, q in fields(a, b, N.INPUT_FIELD_NUMBER, N.OUTPUT_FIELD_NUMBER,
                                     N.ATTRIBUTE_FIELD_NUMBER):
                if key == N.INPUT_FIELD_NUMBER:
                    if depth:
                        read(text(p, q))
                elif key == N.OUTPUT_FIELD_NUMBER:
                    outputs.append(text(p, q))
                else:
                    for _, left, right in fields(p, q, A.G_FIELD_NUMBER, A.GRAPHS_FIELD_NUMBER,
                                                 stop_at=_NON_GRAPH):
                        unresolved.update(visit(left, right, visible, depth+1, owner if depth else i))
            for value in outputs:
                if value:
                    # Check in the enclosing scope after visiting the node's
                    # children. A definition in a sibling cannot satisfy a use.
                    if value in unresolved:
                        raise ValueError("ONNX subgraph captures its own or a later result")
                    if value in local:
                        raise ValueError("Repeated ONNX producer in capture analysis")
                    local[value] = depth == 0
        for value in returns:
            read(value)
        return unresolved

    (_, a, b), = fields(0, size, M.GRAPH_FIELD_NUMBER)
    visit(a, b, ChainMap(), 0)
    return dict(uses)


def capture_counts(path, stamp) -> dict[int, Counter[str]]:
    """Count nested reads and direct returns by enclosing main-graph node.

    Explicit Loop/Scan arguments are already counted at the calling node.
    Local parameters and unknown IDs do not identify a main-graph value.
    An unseen ID produced by a later or enclosing node is an invalid capture.
    """
    path = Path(path)
    with path.open("rb", buffering=0) as f:
        if _snapshot(os.fstat(f.fileno())) != stamp:
            raise ValueError("ONNX file changed before capture analysis")
        uses = _scan(f, stamp[-1])
        if _snapshot(os.fstat(f.fileno())) != stamp or _snapshot(path.stat()) != stamp:
            raise ValueError("ONNX file changed during capture analysis")
    return uses
