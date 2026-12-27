"""Wymiana wag klasyfikatora przez SafeTensors i ONNX."""

from pathlib import Path

from runtime import read_layers


def load_model(path):
    """Odczytaj same parametry. Plik nie jest wykonywany przy kompilacji."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".safetensors", ".onnx"):
        raise ValueError("Model musi mieć rozszerzenie .safetensors lub .onnx.")
    if not path.is_file():
        raise ValueError(f"Nie znaleziono pliku modelu {str(path)!r}.")
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Plik modelu przekracza 8 MiB.")
    data = path.read_bytes()
    if suffix == ".onnx":
        from model_onnx import read_onnx

        params = {}
        for i, (weight, bias) in enumerate(read_onnx(data)):
            params[f"layers.{i}.weight"] = weight
            params[f"layers.{i}.bias"] = bias
    else:
        from safetensors.numpy import load

        try:
            params = load(data)
        except Exception as error:
            raise ValueError("Nie można odczytać wag klasyfikatora SafeTensors.") from error
        if set(params) == {"weight", "bias"}:
            params = {"layers.0." + k: v for k, v in params.items()}
    return read_layers(params)


def export_classifier(layers):
    """Zapisz klasyfikator z surowymi wynikami klas do ponownego importu."""
    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper as h
    from safetensors.numpy import save

    params = {}
    nodes = []
    current = "input"
    for i, (w, bias) in enumerate(layers):
        prefix = f"layers.{i}."
        params[prefix + "weight"] = np.ascontiguousarray(w)
        params[prefix + "bias"] = np.ascontiguousarray(bias)
        last = i == len(layers) - 1
        output = "output" if last else prefix + "linear"
        nodes.append(h.make_node("Gemm", [current, prefix + "weight", prefix + "bias"],
                                 [output], transB=1))
        if not last:
            current = prefix + "relu"
            nodes.append(h.make_node("Relu", [output], [current]))
    read_layers(params)
    graph = h.make_graph(nodes, "AIM classifier",
                         [h.make_tensor_value_info("input", T.FLOAT, [1, layers[0][0].shape[1]])],
                         [h.make_tensor_value_info("output", T.FLOAT, [1, layers[-1][0].shape[0]])],
                         initializer=[onnx.numpy_helper.from_array(v, k) for k, v in params.items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return save(params), model.SerializeToString()
