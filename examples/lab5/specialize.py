"""Eksperyment pomiarowy. Zakłada ustalony rozmiar, wspólną maskę i poziom 0…2."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from safetensors.numpy import load


def compact(height, width, mask):
    """Uprość ten konkretny klasyfikator, zachowując oryginalne indeksy próbek."""
    tensors = load(Path(__file__).with_name("swatch.safetensors").read_bytes())
    selected = np.flatnonzero(mask)
    if not len(selected) or len(mask) != 24:
        raise ValueError("Potrzebna jest niepusta maska 24 kolorów.")
    weight = tensors["layers.0.weight"][selected, :3]
    bias = tensors["layers.0.bias"][selected]
    # Po odrzuceniu niedostępnych klas bonus jest wspólny dla pozostawionych.
    # Współczynniki offset i level z wag włączamy wprost do składowych RGB.
    y, x = np.indices((height, width))
    low = ((x+y)%2)*2 + y%2
    high = ((x//2+y//2)%2)*2 + y//2%2
    grid = (2*(4*low + high)-15).astype(np.float32).reshape(-1, 1)
    n = height*width
    tensors = {
        "matrix": weight.T, "bias": bias, "indices": selected.astype(np.uint8),
        "shift": grid, "zero": np.array([0], np.int64), "three": np.array([3], np.int64),
        "one": np.array([1], np.int64), "mode": np.array(5, np.int64),
        "size": np.array([n], np.int64),
    }
    node = h.make_node
    graph = h.make_graph([
        node("Slice", ["input", "zero", "three", "one"], ["bytes"]),
        node("Cast", ["bytes"], ["rgb"], to=T.FLOAT),
        node("Gather", ["input", "zero"], ["first"], axis=0),
        node("Gather", ["first", "mode"], ["level"], axis=1),
        node("Cast", ["level"], ["strength"], to=T.FLOAT),
        node("Mul", ["strength", "shift"], ["delta"]),
        node("Add", ["rgb", "delta"], ["adjusted"]),
        node("Gemm", ["adjusted", "matrix", "bias"], ["scores"]),
        node("ArgMax", ["scores"], ["class"], axis=1, keepdims=1),
        node("Gather", ["indices", "class"], ["output"], axis=0),
        node("Expand", ["zero", "size"], ["status"]),
        node("Expand", ["one", "size"], ["length"]),
    ], "Lab 05 fixed grid",
       [h.make_tensor_value_info("input", T.UINT8, [n, 30])],
       [h.make_tensor_value_info("output", T.UINT8, [n, 1]),
        h.make_tensor_value_info("length", T.INT64, [n]),
        h.make_tensor_value_info("status", T.INT64, [n])],
       initializer=[onnx.numpy_helper.from_array(v, k) for k, v in tensors.items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
