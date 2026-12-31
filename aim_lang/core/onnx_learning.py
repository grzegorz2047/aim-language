"""Operatory ONNX aktualizujące ostatnie warstwy w stanie pętli programu AIM."""

import numpy as np
from onnx import TensorProto as T
from onnx.helper import make_graph, make_node as op, make_tensor_value_info as value


def head(model):
    """Kolejność składowych stanu jest wspólna dla ONNX i wykonawcy SafeTensors."""
    if model.teach is None:
        return {}
    layers = model.members[0].layers
    p = f"{model.prefix}layers.{len(layers) - 1}."
    weight, bias = layers[-1]
    return {p + "weight": weight.shape, p + "bias": bias.shape}


def _pass_through(name, params):
    return make_graph(
        [op("Identity", ["current." + k], [name + k]) for k in params], name, [],
        [value(name + k, T.FLOAT, shape) for k, shape in params.items()],
    )


def learn(branch, tensors, model, scores, features):
    """Dołącz korektę omyłki do aktywnego wywołania. Zwróć porty dla obu gałęzi."""
    params = head(model)
    weight, bias = params
    p = model.prefix
    a = "adapt." + p
    # Inicjalizatory techniczne pozostają poza przestrzenią model.i.*.
    tensors["adapt.bits"] = np.arange(1, 9, dtype=np.int64)
    tensors["adapt.axis"] = np.array([1], dtype=np.int64)
    tensors["adapt.one"] = np.float64(1)
    tensors["adapt.two"] = np.float64(2)
    tensors["adapt.limit"] = np.float64(8)
    tensors["adapt.row"] = np.array([0], dtype=np.int64)
    tensors["adapt.sign"] = np.array([1, -1], dtype=np.float64)
    branch.extend([
        op("Gather", [p + "teach", p + "index"], [a + "row"]),
        op("Gather", [a + "row", "zero"], [a + "flag"]),
        op("Cast", [a + "flag"], [a + "learn"], to=T.BOOL),
        op("Gather", [a + "row", "adapt.bits"], [a + "addresses"]),
        op("Gather", ["feature_source", a + "addresses"], [a + "bits"]),
        op("MatMul", [a + "bits", "powers"], [a + "label"]),
        op("Cast", [a + "label"], [a + "y"], to=T.INT64),
        op("Equal", [p + "class", a + "y"], [a + "correct"]),
        op("Not", [a + "correct"], [a + "mistake"]),
        op("And", [a + "learn", a + "mistake"], [a + "update"]),
    ])
    # tau = (1 + (score[k] - score[y])) / (2 * (1 + x.x))
    # Obliczenia pośrednie w float64, zapis warstwy w float32.
    update = [
        op("Cast", [features], [a + "x"], to=T.DOUBLE),
        op("Mul", [a + "x", a + "x"], [a + "squares"]),
        op("ReduceSum", [a + "squares"], [a + "norm2"], keepdims=0),
        op("Add", ["adapt.one", a + "norm2"], [a + "norm"]),
        op("Mul", ["adapt.two", a + "norm"], [a + "denominator"]),
        op("Cast", [scores], [a + "scores"], to=T.DOUBLE),
        op("Gather", [a + "scores", p + "class"], [a + "predicted"]),
        op("Gather", [a + "scores", a + "y"], [a + "expected"]),
        op("Sub", [a + "predicted", a + "expected"], [a + "gap"]),
        op("Add", ["adapt.one", a + "gap"], [a + "loss"]),
        op("Div", [a + "loss", a + "denominator"], [a + "step"]),
        op("Sqrt", [a + "norm"], [a + "length"]),
        op("Div", ["adapt.limit", a + "length"], [a + "max_step"]),
        op("Min", [a + "step", a + "max_step"], [a + "tau"]),
        op("Unsqueeze", [a + "y", "adapt.row"], [a + "target_row"]),
        op("Unsqueeze", [p + "class", "adapt.row"], [a + "predicted_row"]),
        op("Concat", [a + "target_row", a + "predicted_row"], [a + "rows"], axis=0),
        op("Unsqueeze", [a + "rows", "adapt.axis"], [a + "indices"]),
        op("Mul", ["adapt.sign", a + "tau"], [a + "db"]),
        op("Unsqueeze", [a + "db", "adapt.axis"], [a + "column"]),
        op("Mul", [a + "column", a + "x"], [a + "dw"]),
    ]
    for key, delta in ((weight, "dw"), (bias, "db")):
        update.extend([
            op("Gather", ["current." + key, a + "rows"], ["rows." + key]),
            op("Cast", ["rows." + key], ["double." + key], to=T.DOUBLE),
            op("Add", ["double." + key, a + delta], ["adjusted." + key]),
            op("Cast", ["adjusted." + key], ["updated." + key], to=T.FLOAT),
            op("ScatterND", ["current." + key, a + "indices", "updated." + key],
               ["learned." + key]),
        ])
    changed = make_graph(update, a + "change", [],
                         [value("learned." + k, T.FLOAT, shape) for k, shape in params.items()])
    branch.append(op("If", [a + "update"], ["selected." + k for k in params],
                     then_branch=changed, else_branch=_pass_through("kept.", params)))
    return params


def resume_graphs(tensors, width, params):
    """Rozpakuj macierze raz na porcję. W pętli pozostają dwuwymiarowe."""
    shapes = {"h0": (width,), **params}
    tensors["state_parts"] = np.array([np.prod(s) for s in shapes.values()], dtype=np.int64)
    total = int(tensors["state_parts"].sum())
    tensors["state_shape"] = np.array([total], dtype=np.int64)
    reset = []
    resume = [
        op("Reshape", ["state", "state_shape"], ["resumed"]),
        op("Split", ["resumed", "state_parts"], ["flat." + k for k in shapes]),
    ]
    for i, (key, shape) in enumerate(shapes.items()):
        reset.append(op("Identity", [key], ["init." + key]))
        shape_name = f"adapt.shape.{i}"
        tensors[shape_name] = np.asarray(shape, dtype=np.int64)
        resume.append(op("Reshape", ["flat." + key, shape_name], ["loaded." + key]))
    initial = make_graph(reset, "init", [],
                         [value("init." + k, T.FLOAT, s) for k, s in shapes.items()])
    resumed = make_graph(resume, "resume", [],
                         [value("loaded." + k, T.FLOAT, s) for k, s in shapes.items()])
    return initial, resumed, total


def pack_state(params):
    # Przy błędzie porcji zachowaj stan wejściowy, także po wcześniejszych
    # poprawnych korektach w tej samej porcji. Dotyczy też wywołań bez AIM.
    nodes = [op("Where", ["ok", "final_h", "incoming"], ["committed_h"])]
    parts = ["committed_h"]
    for key in params:
        nodes.append(op("Where", ["ok", "final." + key, "incoming." + key], ["committed." + key]))
        nodes.append(op("Reshape", ["committed." + key, "vector"], ["packed." + key]))
        parts.append("packed." + key)
    nodes.append(op("Concat", parts, ["state_out"], axis=0))
    return nodes
