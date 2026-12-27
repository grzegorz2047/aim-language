"""Small ONNX protobuf writer for AIM's compiler in Pyodide.

The native ONNX extension is unavailable in the browser. The schema comes from
the same ONNX wheel used for the native build. Graph execution uses ORT Web.
"""
import numbers
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
from google.protobuf import descriptor_pool, message_factory

schema = descriptor_pool.Default().AddSerializedFile(Path(__file__).with_name("onnx.pb").read_bytes())
for name, descriptor in schema.message_types_by_name.items():
    globals()[name] = message_factory.GetMessageClass(descriptor)
T, A = TensorProto, AttributeProto
IR_VERSION = 13
defs = SimpleNamespace(onnx_opset_version=lambda: 25)
helper = ModuleType("onnx.helper")
numpy_helper = ModuleType("onnx.numpy_helper")

types = {getattr(T, k): np.dtype(v) for k, v in {
    "FLOAT":"float32", "DOUBLE":"float64", "FLOAT16":"float16", "BOOL":"bool",
    **{k.upper():k for k in ("uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64")},
}.items()}
codes = {v:k for k, v in types.items()}


def load_model_from_string(raw):
    return ModelProto.FromString(raw)


def from_array(arr, name=None):
    value = np.asarray(arr)
    return TensorProto(name=name or "", dims=value.shape, data_type=codes[value.dtype], raw_data=value.tobytes())


def to_array(t):
    if t.external_data or not t.HasField("raw_data"):
        raise ValueError("Potrzebne są wbudowane wagi ONNX w formacie raw_data.")
    return np.frombuffer(t.raw_data, dtype=types[t.data_type]).reshape(tuple(t.dims))


def make_tensor_value_info(name, elem_type, shape):
    port = ValueInfoProto(name=name)
    info = port.type.tensor_type
    info.elem_type = elem_type
    if shape is not None:
        info.shape.SetInParent()
        for d in shape:
            dim = info.shape.dim.add()
            if isinstance(d, str):
                dim.dim_param = d
            elif d is not None:
                dim.dim_value = int(d)
    return port


def make_node(op_type, inputs, outputs, name=None, **attrs):
    node = NodeProto(op_type=op_type, input=list(inputs), output=list(outputs))
    if name:
        node.name = name
    for k, v in sorted(attrs.items()):
        if v is None:
            continue
        a = node.attribute.add(name=k)
        if isinstance(v, GraphProto):
            a.type = A.GRAPH
            a.g.CopyFrom(v)
        elif isinstance(v, TensorProto):
            a.type = A.TENSOR
            a.t.CopyFrom(v)
        elif isinstance(v, numbers.Integral):
            a.type, a.i = A.INT, int(v)
        elif isinstance(v, numbers.Real):
            a.type, a.f = A.FLOAT, float(v)
        elif isinstance(v, (bytes,str)):
            a.type, a.s = A.STRING, v.encode() if isinstance(v,str) else v
        elif isinstance(v, (list, tuple)) and all(isinstance(n,numbers.Integral) for n in v):
            a.type = A.INTS
            a.ints.extend(v)
        else:
            raise ValueError(f"Nieobsługiwany atrybut ONNX {op_type}.{k}.")
    return node


def make_graph(nodes, name, inputs, outputs, initializer=()):
    return GraphProto(node=list(nodes), name=name, input=list(inputs), output=list(outputs), initializer=list(initializer))


def set_model_props(model, props):
    del model.metadata_props[:]
    for k,v in props.items():
        model.metadata_props.add(key=k, value=v)


def infer_types(model):
    # The integer division pass needs element types. Full shape inference is
    # performed by ONNX Runtime when the worker opens the resulting graph.
    clone = ModelProto()
    clone.CopyFrom(model)
    g = clone.graph
    kinds = {t.name:t.data_type for t in g.initializer}
    kinds.update({t.name:t.type.tensor_type.elem_type for t in g.input})
    for n in g.node:
        op = n.op_type
        t = kinds.get(n.input[0]) if n.input else None
        if op == "Cast":
            t = next(a.i for a in n.attribute if a.name == "to")
        elif op in ("Size", "Shape", "ArgMax", "ArgMin", "NonZero"):
            t = T.INT64
        elif op in ("Equal","Greater","GreaterOrEqual","Less","LessOrEqual","Not","And","Or"):
            t = T.BOOL
        elif op == "Where":
            t = kinds.get(n.input[1])
        elif op == "MatMulInteger":
            t = T.INT32
        if t:
            for name in n.output:
                kinds[name] = t
                g.value_info.append(make_tensor_value_info(name, t, None))
    return clone


def check_model(model, **kwargs):
    if not model.graph.name or not model.opset_import or not model.graph.output:
        raise ValueError("Brak wymaganych pól grafu.")
    def check(graph, outer):
        names = outer | {x.name for x in graph.input} | {x.name for x in graph.initializer}
        for n in graph.node:
            if any(k and k not in names for k in n.input):
                raise ValueError(f"Brak argumentu węzła {n.op_type}.")
            for a in n.attribute:
                if a.type == A.GRAPH:
                    check(a.g, names)
            names.update(n.output)
        if any(x.name not in names for x in graph.output):
            raise ValueError("Niezdefiniowany port wyjściowy.")
    check(model.graph, set())


checker = SimpleNamespace(check_model=check_model, ValidationError=ValueError)
shape_inference = SimpleNamespace(infer_shapes=infer_types)
helper.make_node = make_node
helper.make_tensor_value_info = make_tensor_value_info
helper.make_graph = make_graph
helper.make_model = lambda graph, opset_imports, **kwargs: ModelProto(graph=graph, opset_import=opset_imports, **kwargs)
helper.make_opsetid = lambda domain, version: OperatorSetIdProto(domain=domain, version=version)
helper.set_model_props = set_model_props
helper.tensor_dtype_to_np_dtype = types.__getitem__
numpy_helper.from_array = from_array
numpy_helper.to_array = to_array
sys.modules.update({"onnx":sys.modules[__name__], "onnx.helper":helper, "onnx.numpy_helper":numpy_helper})
