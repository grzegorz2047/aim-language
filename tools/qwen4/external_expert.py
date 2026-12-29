"""In-memory SwiGLU initializers. Always pair external_graph with bind on fresh session options."""

from collections.abc import Mapping

import numpy as np
import onnx
from onnx import TensorProto as T
import onnxruntime as ort

from tools.qwen4.probe_expert_gpu import ROLES, graph


def _arrays(weights):
    if not isinstance(weights, Mapping) or set(weights) != set(ROLES):
        raise ValueError("Expected exactly gate, up and down.")
    arrays = [weights[name] for name in ROLES]
    for name, a in zip(ROLES, arrays, strict=True):
        if (not isinstance(a, np.ndarray) or a.dtype != np.float32 or not a.flags.c_contiguous
                or a.ndim != 2 or min(a.shape) <= 0):
            raise ValueError(f"{name} must be a nonempty C-contiguous FP32 matrix.")
    gate, up, down = arrays
    if gate.shape != up.shape or down.shape != gate.shape[::-1]:
        raise ValueError("Expected gate and up [hidden, width] and down [width, hidden].")
    return arrays


def external_graph(weights):
    """Return a graph header only. External locations are placeholders for ORT's named bindings."""
    arrays = _arrays(weights)
    model = onnx.ModelProto.FromString(graph(weights, False))
    g = model.graph
    if [p.name for p in g.input] != ["x", *ROLES] or g.initializer:
        raise ValueError("Unexpected expert graph inputs.")
    for port, a in zip(g.input[1:], arrays, strict=True):
        t = port.type.tensor_type
        if t.elem_type != T.FLOAT or tuple(d.dim_value for d in t.shape.dim) != a.shape:
            raise ValueError(f"Unexpected expert port {port.name}.")
        tensor = g.initializer.add(name=port.name, dims=a.shape, data_type=T.FLOAT,
                                   data_location=T.EXTERNAL)
        tensor.external_data.add(key="location", value=f"aim-memory-{port.name}.bin")
        tensor.external_data.add(key="length", value=str(a.nbytes))
    del g.input[1:]
    return model.SerializeToString()


def bind(opt, weights):
    """Keep the returned buffers and OrtValues alive and unchanged through the session."""
    arrays = _arrays(weights)
    values = [ort.OrtValue.ortvalue_from_numpy(a) for a in arrays]
    opt.add_external_initializers(list(ROLES), values)
    return arrays, values
