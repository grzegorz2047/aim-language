"""Export the recurrent cell and its byte I/O loop as a standalone ONNX model."""

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx.helper import make_graph, make_model, make_node as op, make_opsetid
from onnx.helper import make_tensor_value_info as value
from onnx.numpy_helper import from_array

from .contracts import KEY, format_version, write_onnx_contract
from .onnx_learning import head, learn, pack_state, resume_graphs
from .runtime import classifiers, prepare_cell, steps_per_token


def _logits(branch, member, features, prefix, adaptive, errors):
    """Wagi są wspólne dla wszystkich wywołań tej samej sieci."""
    x = features
    for i in range(len(member.layers)):
        weights = f"{member.prefix}layers.{i}."
        if weights + "weight" in adaptive:
            weights = "current." + weights
        layer = f"{prefix}layers.{i}."
        if i:
            branch.append(op("Relu", [x], [layer + "relu"]))
            x = layer + "relu"
        last_input = x
        branch.append(op("MatMul", [weights + "weight", x], [layer + "linear"]))
        branch.append(op("Add", [layer + "linear", weights + "bias"], [layer + "output"]))
        x = layer + "output"
    if weights.startswith("current."):
        # Nawet skończone wagi w zewnętrznym stanie mogą przepełnić iloczyn.
        # Nie kieruj NaN do softmax ani do adresu Gather.
        bad = prefix + "numeric_error"
        branch.extend([
            op("IsInf", [x], [prefix + "inf"]),
            op("IsNaN", [x], [prefix + "nan"]),
            op("Or", [prefix + "inf", prefix + "nan"], [prefix + "invalid"]),
            op("Cast", [prefix + "invalid"], [prefix + "invalid_f"], to=T.FLOAT),
            op("ReduceMax", [prefix + "invalid_f"], [bad], keepdims=0),
            op("Where", [prefix + "invalid", "adapt.zero", x], [prefix + "finite"]),
        ])
        errors.append(bad)
        x = prefix + "finite"
    return x, last_input


def _softmax(branch, logits, p):
    # Odejmij maksimum w float64, aby nawet bardzo duże logity nie przepełniły exp.
    branch.extend([
        op("Cast", [logits], [p + "logits"], to=T.DOUBLE),
        op("ReduceMax", [p + "logits"], [p + "max"], keepdims=0),
        op("Sub", [p + "logits", p + "max"], [p + "centered"]),
        op("Exp", [p + "centered"], [p + "exp"]),
        op("ReduceSum", [p + "exp"], [p + "total"], keepdims=0),
        op("Div", [p + "exp", p + "total"], [p + "probabilities"]),
    ])
    return p + "probabilities"


def _scores(branch, model, adaptive, errors):
    p = model.prefix
    features = p + "features"
    if len(model.members) == 1:
        logits, last_input = _logits(branch, model.members[0], features, p, adaptive, errors)
        # Pojedynczy model nadal wybiera klasę bezpośrednio z logitów.
        return logits, _softmax(branch, logits, p) if model.confidence else None, last_input

    distributions = []
    for i, member in enumerate(model.members):
        prefix = f"{p}member.{i}."
        logits, _ = _logits(branch, member, features, prefix, adaptive, errors)
        distributions.append(_softmax(branch, logits, prefix))
    branch.extend([
        op("Sum", distributions, [p + "sum"]),
        op("Size", [p + "members"], [p + "count"]),
        op("Cast", [p + "count"], [p + "divisor"], to=T.DOUBLE),
        op("Div", [p + "sum", p + "divisor"], [p + "mean"]),
    ])
    return p + "mean", p + "mean", None


def classifier_step(model, tensors, adaptive, numeric_errors):
    """Wywołuj warstwy tylko w kroku predykcji. Jedna kopia wag obsługuje wiele miejsc."""
    p = model.prefix
    width = model.width
    tensors[p + "labels"] = model.labels
    tensors[p + "idle"] = np.zeros(width, dtype=np.float32)
    branch = [
        op("ArgMax", [p + "active"], [p + "index"], axis=0, keepdims=0),
        op("Gather", [p + "inputs", p + "index"], [p + "addresses"]),
        op("Gather", ["feature_source", p + "addresses"], [p + "bits"]),
        op("MatMul", [p + "bits", "powers"], [p + "features"]),
    ]
    errors = []
    scores, probabilities, last_input = _scores(branch, model, adaptive, errors)
    class_bits = p + ("class_bits" if model.confidence else "bits_out")
    branch.extend([
        op("ArgMax", [scores], [p + "class"], axis=0, keepdims=0),
        op("Gather", [p + "labels", p + "class"], [class_bits]),
    ])
    if model.confidence:
        branch.extend([
            op("ReduceMax", [probabilities], [p + "best"], keepdims=0),
            op("Mul", [p + "best", p + "percent"], [p + "scaled"]),
            op("Add", [p + "scaled", "half"], [p + "rounded"]),
            op("Floor", [p + "rounded"], [p + "whole"]),
            op("Cast", [p + "whole"], [p + "confidence"], to=T.INT64),
            op("Gather", ["confidence_table", p + "confidence"], [p + "confidence_bits"]),
            op("Concat", [class_bits, p + "confidence_bits"], [p + "bits_out"], axis=0),
        ])
    predictions = [p + "prediction"]
    inferred = [value(p + "bits_out", T.FLOAT, [width])]
    idle = [op("Identity", [p + "idle"], [p + "zeros"])]
    skipped = [value(p + "zeros", T.FLOAT, [width])]
    if errors:
        branch.append(op("Max", errors, [p + "invalid_score"]))
        idle.append(op("Identity", ["adapt.zero"], [p + "no_error"]))
        predictions.append(p + "failed")
        numeric_errors.append(p + "failed")
        inferred.append(value(p + "invalid_score", T.FLOAT, []))
        skipped.append(value(p + "no_error", T.FLOAT, []))
    if model.teach is not None:
        params = learn(branch, tensors, model, scores, last_input)
        for key, shape in params.items():
            predictions.append("next." + key)
            inferred.append(value("selected." + key, T.FLOAT, shape))
            idle.append(op("Identity", ["current." + key], ["unchanged." + key]))
            skipped.append(value("unchanged." + key, T.FLOAT, shape))
    infer = make_graph(branch, p + "infer", [], inferred)
    skip = make_graph(idle, p + "skip", [], skipped)
    return [
        op("Gather", ["h", p + "steps"], [p + "active"]),
        op("ReduceMax", [p + "active"], [p + "enabled"], keepdims=0),
        op("Cast", [p + "enabled"], [p + "call"], to=T.BOOL),
        op("If", [p + "call"], predictions, then_branch=infer, else_branch=skip),
    ]


def export_onnx(weights: dict[str, np.ndarray], *, stream=False) -> bytes:
    """Build a byte-stream model. Checked programs also return an int64 status."""
    width = weights["h0"].size
    models = classifiers(weights)
    adaptive = {k: shape for m in models for k, shape in head(m).items()}
    sparse = "W" not in weights
    if sparse:
        prepare_cell(weights)
    elif weights["W"].shape[0] != width + 9 + sum(m.width for m in models):
        raise ValueError("Szerokość W nie pasuje do wejść modelu AIM.")
    checked = "steps_per_token" in weights or bool(adaptive)
    budget = "steps_per_token" if "steps_per_token" in weights else "width"
    places = 1 << np.arange(9, dtype=np.int64)
    tensors = {
        **{k: v for k, v in weights.items() if k != KEY},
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

    # Rozpakowanie jest poza pętlą. Pliki bez optymalizacji zachowują poprzedni graf.
    casts = []
    control = {}
    for key in ("W", "b", "V"):
        name = f"{key}.values" if sparse and key != "b" else key
        if weights[name].dtype in (np.int8, np.int16):
            control[key] = key + "_float"
            casts.append(op("Cast", [name], [control[key]], to=T.FLOAT))
        elif weights[name].dtype == np.float32:
            control[key] = name
        else:
            raise ValueError(f"Nieobsługiwany typ wag {key}.")
    def multiply(x, key, out, length):
        if not sparse:
            return [op("MatMul", [x, control[key]], [out])]
        # Indeksy i pusty akumulator są stałe. Graf nie rekonstruuje macierzy.
        for axis in ("row", "col"):
            name = f"{key}.{axis}"
            casts.append(op("Cast", [name], [name + "_i32"], to=T.INT32))
        tensors[key + ".size"] = np.array([length], dtype=np.int64)
        casts.append(op("ConstantOfShape", [key + ".size"], [key + ".initial"]))
        return [
            op("Gather", [x, key + ".row_i32"], [key + ".x"]),
            op("Mul", [key + ".x", control[key]], [key + ".products"]),
            op("ScatterElements", [key + ".initial", key + ".col_i32", key + ".products"],
               [out], reduction="add"),
        ]

    # The ninth bit marks EOF. Even an empty input has a token at cursor 0.
    step = [
        op("Gather", ["tokens", "cursor"], ["token"]),
        op("Div", ["token", "divisors"], ["shifted"]),
        op("Mod", ["shifted", "two"], ["bits"]),
        op("Cast", ["bits"], ["x"], to=T.FLOAT),
    ]
    cell_inputs = ["h", "x"]
    numeric_errors = []
    if adaptive:
        tensors["adapt.zero"] = np.float32(0)
        tensors["adapt.stop"] = np.float32(6)
    if models:
        tensors["literal_bits"] = np.array([0, 1], dtype=np.float32)
        if any(m.confidence for m in models):
            tensors["half"] = np.float64(0.5)
            tensors["confidence_table"] = (
                (np.arange(101)[:, None] >> np.arange(7)) & 1
            ).astype(np.float32)
        step.append(op("Concat", ["h", "x", "literal_bits"], ["feature_source"], axis=0))
        for model in models:
            step.extend(classifier_step(model, tensors, adaptive, numeric_errors))
            cell_inputs.append(model.prefix + "prediction")
    step.extend([
        op("Concat", cell_inputs, ["hx"], axis=0),
        *multiply("hx", "W", "linear", weights["b"].size),
        op("Add", ["linear", control["b"]], ["biased"]),
        op("Relu", ["biased"], ["hidden"]),
        *multiply("hidden", "V", "z", width + 11),
        op("Split", ["z", "sizes"], ["next_h", "out_bits", "flags"]),
        op("MatMul", ["out_bits", "powers"], ["number"]),
        op("Cast", ["number"], ["byte"], to=T.UINT8),
        op("Gather", ["flags", "zero"], ["emit"]),
        op("Cast", ["emit"], ["write"], to=T.BOOL),
        op("Gather", ["flags", "one"], ["advance"]),
        op("Cast", ["advance"], ["delta"], to=T.INT64),
        op("Add", ["cursor", "delta"], ["next_cursor"]),
        op("Gather", ["flags", "two"], ["normal_halt" if numeric_errors else "halt"]),
    ])
    if numeric_errors:
        step.extend([
            op("Max", numeric_errors, ["score_failed"]),
            op("Cast", ["score_failed"], ["numeric_error"], to=T.BOOL),
            op("Where", ["numeric_error", "adapt.stop", "normal_halt"], ["halt"]),
        ])
    step.extend([
        op("Cast", ["halt"], ["done"], to=T.BOOL),
        op("Not", ["done"], ["running"]),
    ])
    if stream:
        # A non-final cut cannot read the extra EOF token, even transiently.
        step[-1].output[0] = "not_halted"
        step.extend([
            op("Less", ["next_cursor", "chunk_size"], ["more_data"]),
            op("Or", ["more_data", "final"], ["can_continue"]),
            op("And", ["can_continue", "not_halted"], ["running"]),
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
    if checked or stream:
        # Carry just the last halt code. Zero means no STOP before the budget ran out.
        inputs.append(value("previous_halt", T.INT64, []))
        outputs.append(value("next_halt", T.INT64, []))
        step.append(op("Cast", ["halt"], ["next_halt"], to=T.INT64))
        loop_inputs.append("zero")
        loop_outputs.append("final_halt")
    for key, shape in adaptive.items():
        inputs.append(value("current." + key, T.FLOAT, shape))
        outputs.append(value("next." + key, T.FLOAT, shape))
        loop_inputs.append("incoming." + key if stream else key)
        loop_outputs.append("final." + key)
    outputs.extend([value("byte", T.UINT8, []), value("write", T.BOOL, [])])
    loop_outputs.extend(["bytes", "writes"])
    body = make_graph(step, "cell", inputs, outputs)

    # Include the EOF token even when the input is empty.
    ports = [value("input", T.UINT8, ["N"])]
    run = [
        *casts,
        op("Cast", ["input"], ["data"], to=T.INT64),
        op("Concat", ["data", "eof"], ["tokens"], axis=0),
    ]
    if stream:
        ports.extend([value("state", T.FLOAT, ["S"]), value("final", T.BOOL, [])])
        # A zero-length state selects h0, so no external model reader is needed.
        tensors.pop("start")
        incoming = ["incoming"]
        if adaptive:
            initial, resume, state_width = resume_graphs(tensors, width, adaptive)
            incoming.extend("incoming." + k for k in adaptive)
        else:
            state_width = width
            tensors["state_shape"] = np.array([width], dtype=np.int64)
            initial = make_graph([op("Identity", ["h0"], ["init"])],
                                 "init", [], [value("init", T.FLOAT, [width])])
            resume = make_graph([op("Reshape", ["state", "state_shape"], ["resumed"])],
                                "resume", [], [value("resumed", T.FLOAT, [width])])
            loop_outputs[0] = "state_out"
        run.extend([
            op("Size", ["state"], ["saved"]),
            op("Equal", ["saved", "zero"], ["reset"]),
            op("If", ["reset"], incoming, then_branch=initial, else_branch=resume),
            op("Size", ["data"], ["chunk_size"]),
            op("Cast", ["final"], ["extra_token"], to=T.INT64),
            op("Add", ["chunk_size", "extra_token"], ["count"]),
            op("Greater", ["count", "zero"], ["start"]),
        ])
        loop_inputs[2] = "incoming"
    else:
        run.append(op("Size", ["tokens"], ["count"]))
    run.extend([
        op("Mul", ["count", budget], ["limit"]),
        op("Loop", loop_inputs, loop_outputs, body=body),
        # Some evaluators stack scalar scan outputs as columns.
        op("Reshape", ["writes", "vector"], ["mask"]),
    ])
    results = [value("output", T.UINT8, ["M"])]
    mask = "mask"
    if checked or stream:
        # An ordinary cut is a successful suspension, not a budget failure.
        if stream:
            run.extend([
                op("Equal", ["final_cursor", "chunk_size"], ["consumed"]),
                op("Not", ["final"], ["nonfinal"]),
                op("And", ["consumed", "nonfinal"], ["at_cut"]),
                op("Equal", ["final_halt", "zero"], ["no_stop"]),
                op("And", ["no_stop", "at_cut"], ["paused"]),
                op("Not", ["paused"], ["halted"]),
                op("Where", ["paused", "one", "final_halt"], ["exit_kind"]),
            ])
        run.extend([
            op("Sub", ["exit_kind" if stream else "final_halt", "one"], ["status"]),
            op("Equal", ["status", "zero"], ["ok"]),
            op("And", ["mask", "ok"], ["valid_writes"]),
        ])
        results.append(value("status", T.INT64, []))
        mask = "valid_writes"
        if stream:
            if adaptive:
                run.extend(pack_state(adaptive))
            results.extend([value("state_out", T.FLOAT, [state_width]), value("halted", T.BOOL, [])])
    run.append(op("Compress", ["bytes", mask], ["output"]))
    graph = make_graph(
        run,
        "AIM Language",
        ports,
        results,
        initializer=[from_array(np.asarray(a), name) for name, a in tensors.items()],
    )
    model = make_model(graph, opset_imports=[make_opsetid("", 17)], ir_version=8)
    model.metadata_props.add(key="aim.format", value=format_version(weights))
    if KEY in weights:
        write_onnx_contract(model, weights[KEY])
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
