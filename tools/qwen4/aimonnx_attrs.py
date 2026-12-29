"""Bounded numeric attribute signatures for the main ONNX graph only.

The omitted list records names, never the contents of opaque values. Numeric
Constant payloads are data too. No tensor, subgraph or external file is opened.
"""

import os
from pathlib import Path

from onnx import AttributeProto as A, GraphProto as G, ModelProto as M, NodeProto as N

from tools.qwen4.aimonnx_roles import _selected
from tools.qwen4.dense_hf import _fields, _snapshot


_MAX_ITEMS = 64
_MAX_VALUE_BYTES = 1024
_MAX_PER_NODE = 128
_MAX_INDEX_BYTES = 16 << 20
_MAX_ATTRIBUTES = 131072
_NUMERIC = {
    A.INT: (A.I_FIELD_NUMBER, (0,)),
    A.FLOAT: (A.F_FIELD_NUMBER, (5,)),
    A.INTS: (A.INTS_FIELD_NUMBER, (0, 2)),
    A.FLOATS: (A.FLOATS_FIELD_NUMBER, (5, 2)),
}
_PAYLOAD_OPS = {"Constant", "ConstantOfShape", "ConstantFill", "GivenTensorFill"}


def _attribute(f, start, end, opaque):
    header, values = {}, []
    size = 0
    for field in _fields(f, start, end):
        k, wire, tag, pos, stop = field
        if k == A.NAME_FIELD_NUMBER:
            if wire != 2 or k in header or stop-pos > 1024:
                raise ValueError("Invalid or oversized attribute name")
            header[k] = field
        elif k == A.TYPE_FIELD_NUMBER:
            if wire != 0 or k in header:
                raise ValueError("Invalid or duplicate attribute type")
            header[k] = field
        elif k != A.DOC_STRING_FIELD_NUMBER and not opaque:
            size += stop-tag
            if size > _MAX_VALUE_BYTES or len(values) >= _MAX_ITEMS:
                opaque = True
            else:
                values.append(field)
        if opaque and A.NAME_FIELD_NUMBER in header:
            # A large unpacked numeric list may have millions of wire fields.
            # Only its name is needed once the payload exceeds either limit.
            break
    attr = A.FromString(_selected(f, header.values(), header))
    if not attr.name:
        raise ValueError("Missing attribute name")
    if opaque or attr.type not in _NUMERIC:
        return attr.name, None
    number, wires = _NUMERIC[attr.type]
    # A reference, a future field or mixed storage must not become a partial
    # numeric signature. Do not fetch any of those payloads to decide this.
    if (any(k != number or w not in wires for k, w, *_ in values)
            or attr.type in (A.INT, A.FLOAT) and len(values) != 1):
        return attr.name, None
    attr.MergeFromString(_selected(f, values, (number,)))
    if len(attr.ints) > _MAX_ITEMS or len(attr.floats) > _MAX_ITEMS:
        return attr.name, None
    return attr.name, attr.SerializeToString(deterministic=True).hex()


def _node(f, start, end):
    op, fields = None, []
    for field in _fields(f, start, end):
        k, wire, _, pos, stop = field
        if k == N.OP_TYPE_FIELD_NUMBER:
            if op is not None or wire != 2 or stop-pos > 1024:
                raise ValueError("Invalid or oversized operator type")
            op = N.FromString(_selected(f, [field], (k,))).op_type
        elif k == N.ATTRIBUTE_FIELD_NUMBER:
            if wire != 2 or len(fields) >= _MAX_PER_NODE:
                raise ValueError("Malformed or excessive node attributes")
            fields.append((pos, stop))
    attrs, omitted, seen = [], [], set()
    for pos, stop in fields:
        name, encoded = _attribute(f, pos, stop, not op or op in _PAYLOAD_OPS)
        if name in seen:
            raise ValueError("Duplicate ONNX attribute name")
        seen.add(name)
        if encoded is None:
            omitted.append(name)
        else:
            attrs.append((name, encoded))
    return tuple(sorted(attrs)), tuple(sorted(omitted))


def read_attributes(path, stamp):
    """Return one (sorted numeric signatures, sorted omissions) pair per node.

    The caller supplies dense_hf._snapshot(path.stat()) for the same graph.
    Signature bytes match aimonnx_patterns._label for overlapping fields.
    """
    path = Path(path)
    result = []
    count = size = 0
    with path.open("rb") as f:
        if _snapshot(os.fstat(f.fileno())) != stamp:
            raise ValueError("ONNX file changed before attribute inspection")
        graphs = [(a, b) for k, w, _, a, b in _fields(f, 0, stamp[-1])
                  if k == M.GRAPH_FIELD_NUMBER and w == 2]
        if len(graphs) != 1:
            raise ValueError("Expected one ONNX main graph")
        for field, wire, _, start, end in _fields(f, *graphs[0]):
            if field != G.NODE_FIELD_NUMBER:
                continue
            if wire != 2:
                raise ValueError("Malformed ONNX node")
            attrs, omitted = _node(f, start, end)
            count += len(attrs) + len(omitted)
            size += sum(len(k.encode()) + len(v) for k, v in attrs) + sum(len(k.encode()) for k in omitted)
            if count > _MAX_ATTRIBUTES or size > _MAX_INDEX_BYTES:
                raise ValueError("Attribute index exceeds diagnostic limits")
            result.append((attrs, omitted))
        if _snapshot(os.fstat(f.fileno())) != stamp or _snapshot(path.stat()) != stamp:
            raise ValueError("ONNX file changed during attribute inspection")
    return result
