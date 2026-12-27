"""Eksperymentalne przepisanie dokładnie tej sieci i reguł z pairs.aim."""
import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx.numpy_helper import from_array

if __package__:
    from .native import weights
else:
    from native import weights


def integer_graph(raw):
    """Wykorzystaj iloczyny uint8 × int8, zachowując szerokości portów programu."""
    w, b, v, c = weights(raw)
    maximum = np.maximum(0, 63*np.maximum(0, w).sum(axis=1) + b)
    if np.abs(v[1]-v[0]) @ maximum > 2**24:
        raise ValueError("Różnica ocen tych wag może przekroczyć dokładny zakres float32.")
    tensors = {
        "matrix": w.T.astype(np.int8), "bias": b.astype(np.float32),
        "logits": (v[1]-v[0]).astype(np.float32)[:, None],
        "threshold": np.asarray([c[0]-c[1]], np.float32),
        "zero": np.asarray([0], np.uint8), "two": np.asarray([2], np.uint8),
        "sentinel": np.asarray([255], np.uint8), "limit": np.asarray([63], np.uint8),
        "one64": np.asarray([1], np.int64), "zero64": np.asarray([0], np.int64),
    }
    node = h.make_node
    nodes = [
        node("MatMulInteger", ["input", "matrix"], ["product"]),
        node("Cast", ["product"], ["linear"], to=T.FLOAT),
        node("Add", ["linear", "bias"], ["sum"]),
        node("Relu", ["sum"], ["hidden"]),
        node("MatMul", ["hidden", "logits"], ["difference"]),
        node("Greater", ["difference", "threshold"], ["positive"]),
        node("Cast", ["positive"], ["code"], to=T.UINT8),
        node("ReduceMax", ["input"], ["peak"], axes=[1], keepdims=1),
        node("Equal", ["peak", "zero"], ["same"]),
        node("Where", ["same", "two", "code"], ["grade"]),
        node("Greater", ["peak", "limit"], ["bad"]),
        node("Where", ["bad", "sentinel", "grade"], ["output"]),
        node("Shape", ["input"], ["batch"], end=1),
        node("Expand", ["one64", "batch"], ["length"]),
        node("Expand", ["zero64", "batch"], ["status"]),
    ]
    info = h.make_tensor_value_info
    g = h.make_graph(nodes, "Dublety integer specialization", [info("input", T.UINT8, ["B", 128])],
                     [info("output", T.UINT8, ["B", 1]), info("length", T.INT64, ["B"]),
                      info("status", T.INT64, ["B"])],
                     initializer=[from_array(array, key) for key, array in tensors.items()])
    model = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
