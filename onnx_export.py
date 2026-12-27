"""Export the recurrent cell and its byte I/O loop as a standalone ONNX model."""

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx.helper import make_graph, make_model, make_node as op, make_opsetid
from onnx.helper import make_tensor_value_info as value
from onnx.numpy_helper import from_array

from runtime import classifiers, steps_per_token


def classifier_step(model, tensors):
    """Wywołuj warstwy tylko w kroku predykcji. Jedna kopia wag obsługuje wiele miejsc."""
    p = model.prefix
    width = model.labels.shape[1]
    tensors[p + "labels"] = model.labels
    tensors[p + "idle"] = model.labels[0]
    branch = [
        op("ArgMax", [p + "active"], [p + "index"], axis=0, keepdims=0),
        op("Gather", [p + "inputs", p + "index"], [p + "addresses"]),
        op("Gather", ["feature_source", p + "addresses"], [p + "bits"]),
        op("MatMul", [p + "bits", "powers"], [p + "features"]),
    ]
    x = p + "features"
    for i in range(len(model.layers)):
        layer = f"{p}layers.{i}."
        if i:
            branch.append(op("Relu", [x], [layer + "relu"]))
            x = layer + "relu"
        branch.append(op("MatMul", [layer + "weight", x], [layer + "linear"]))
        branch.append(op("Add", [layer + "linear", layer + "bias"], [layer + "output"]))
        x = layer + "output"
    branch.extend([
        op("ArgMax", [x], [p + "class"], axis=0, keepdims=0),
        op("Gather", [p + "labels", p + "class"], [p + "bits_out"]),
    ])
    infer = make_graph(branch, p + "infer", [], [value(p + "bits_out", T.FLOAT, [width])])
    skip = make_graph([op("Identity", [p + "idle"], [p + "zeros"])],
                      p + "skip", [], [value(p + "zeros", T.FLOAT, [width])])
    return [
        op("Gather", ["h", p + "steps"], [p + "active"]),
        op("ReduceMax", [p + "active"], [p + "enabled"], keepdims=0),
        op("Cast", [p + "enabled"], [p + "call"], to=T.BOOL),
        op("If", [p + "call"], [p + "prediction"], then_branch=infer, else_branch=skip),
    ]


def export_onnx(weights: dict[str, np.ndarray]) -> bytes:
    """Build a byte-stream model. Checked programs also return an int64 status."""
    width = weights["h0"].size
    models = classifiers(weights)
    if weights["W"].shape[0] != width + 9 + sum(m.labels.shape[1] for m in models):
        raise ValueError("Szerokość W nie pasuje do wejść modelu AIM.")
    checked = "steps_per_token" in weights
    budget = "steps_per_token" if checked else "width"
    places = 1 << np.arange(9, dtype=np.int64)
    tensors = {
        **weights,
        "zero": np.int64(0),
        "one": np.int64(1),
        "two": np.int64(2),
        "start": np.bool_(True),
        budget: np.int64(steps_per_token(weights)),
        "eof": np.array([256], dtype=np.int64),
        "divisors": places,
        "powers": places[:8].astype(np.float32),
        "sizes": np.array([width, 8, 3], dtype=np.int64),
        "vector": np.array([-1], dtype=np.int64),
    }

    # The ninth bit marks EOF. Even an empty input has a token at cursor 0.
    step = [
        op("Gather", ["tokens", "cursor"], ["token"]),
        op("Div", ["token", "divisors"], ["shifted"]),
        op("Mod", ["shifted", "two"], ["bits"]),
        op("Cast", ["bits"], ["x"], to=T.FLOAT),
    ]
    cell_inputs = ["h", "x"]
    if models:
        tensors["literal_bits"] = np.array([0, 1], dtype=np.float32)
        step.append(op("Concat", ["h", "x", "literal_bits"], ["feature_source"], axis=0))
        for model in models:
            step.extend(classifier_step(model, tensors))
            cell_inputs.append(model.prefix + "prediction")
    step.extend([
        op("Concat", cell_inputs, ["hx"], axis=0),
        op("MatMul", ["hx", "W"], ["linear"]),
        op("Add", ["linear", "b"], ["biased"]),
        op("Relu", ["biased"], ["hidden"]),
        op("MatMul", ["hidden", "V"], ["z"]),
        op("Split", ["z", "sizes"], ["next_h", "out_bits", "flags"]),
        op("MatMul", ["out_bits", "powers"], ["number"]),
        op("Cast", ["number"], ["byte"], to=T.UINT8),
        op("Gather", ["flags", "zero"], ["emit"]),
        op("Cast", ["emit"], ["write"], to=T.BOOL),
        op("Gather", ["flags", "one"], ["advance"]),
        op("Cast", ["advance"], ["delta"], to=T.INT64),
        op("Add", ["cursor", "delta"], ["next_cursor"]),
        op("Gather", ["flags", "two"], ["halt"]),
        op("Cast", ["halt"], ["done"], to=T.BOOL),
        op("Not", ["done"], ["running"]),
    ])
    inputs = [
        value("tick", T.INT64, []),
        value("condition", T.BOOL, []),
        value("h", T.FLOAT, [width]),
        value("cursor", T.INT64, []),
    ]
    outputs = [
        value("running", T.BOOL, []),
        value("next_h", T.FLOAT, [width]),
        value("next_cursor", T.INT64, []),
    ]
    loop_inputs = ["limit", "start", "h0", "zero"]
    loop_outputs = ["final_h", "final_cursor"]
    if checked:
        # Carry just the last halt code. Zero means no STOP before the budget ran out.
        inputs.append(value("previous_halt", T.INT64, []))
        outputs.append(value("next_halt", T.INT64, []))
        step.append(op("Cast", ["halt"], ["next_halt"], to=T.INT64))
        loop_inputs.append("zero")
        loop_outputs.append("final_halt")
    outputs.extend([value("byte", T.UINT8, []), value("write", T.BOOL, [])])
    loop_outputs.extend(["bytes", "writes"])
    body = make_graph(step, "cell", inputs, outputs)

    # Include the EOF token even when the input is empty.
    run = [
        op("Cast", ["input"], ["data"], to=T.INT64),
        op("Concat", ["data", "eof"], ["tokens"], axis=0),
        op("Size", ["tokens"], ["count"]),
        op("Mul", ["count", budget], ["limit"]),
        op("Loop", loop_inputs, loop_outputs, body=body),
        # Some evaluators stack scalar scan outputs as columns.
        op("Reshape", ["writes", "vector"], ["mask"]),
    ]
    results = [value("output", T.UINT8, ["M"])]
    mask = "mask"
    if checked:
        # Discard partial output on failure even when a caller requests only output.
        run.extend([
            op("Sub", ["final_halt", "one"], ["status"]),
            op("Equal", ["status", "zero"], ["ok"]),
            op("And", ["mask", "ok"], ["valid_writes"]),
        ])
        results.append(value("status", T.INT64, []))
        mask = "valid_writes"
    run.append(op("Compress", ["bytes", mask], ["output"]))
    graph = make_graph(
        run,
        "AIM Language",
        [value("input", T.UINT8, ["N"])],
        results,
        initializer=[from_array(np.asarray(a), name) for name, a in tensors.items()],
    )
    model = make_model(graph, opset_imports=[make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
