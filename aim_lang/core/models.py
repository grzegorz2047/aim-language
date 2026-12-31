"""Wymiana wag klasyfikatora przez SafeTensors i ONNX."""

from pathlib import Path

from .contracts import Contract, KEY, decode, encode, read_onnx_contract, write_onnx_contract
from .runtime import read_layers


def load_artifact(path, *, classifier=False):
    """Czytaj zawartość bez uruchamiania ani ładowania danych zewnętrznych."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".safetensors", ".onnx"):
        raise ValueError("Model musi mieć rozszerzenie .safetensors lub .onnx.")
    if not path.is_file():
        raise ValueError(f"Nie znaleziono pliku modelu {str(path)!r}.")
    if classifier and path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Plik modelu przekracza 8 MiB.")
    data = path.read_bytes()
    if suffix == ".onnx":
        import onnx
        from google.protobuf.message import DecodeError

        try:
            return onnx.load_model_from_string(data)
        except (DecodeError, ValueError, TypeError) as error:
            raise ValueError("Nie można odczytać modelu ONNX.") from error
    from safetensors.numpy import load

    try:
        return load(data)
    except Exception as error:
        raise ValueError("Nie można odczytać wag SafeTensors.") from error


def classifier_data(artifact):
    if isinstance(artifact, dict):
        schema = artifact.get(KEY)
        params = {k: v for k, v in artifact.items() if k != KEY}
        if set(params) == {"weight", "bias"}:
            params = {"layers.0." + k: v for k, v in params.items()}
    else:
        from .model_onnx import read_graph

        schema = read_onnx_contract(artifact)
        params = {}
        for i, (weight, bias) in enumerate(read_graph(artifact)):
            params[f"layers.{i}.weight"] = weight
            params[f"layers.{i}.bias"] = bias
    layers = read_layers(params)
    contract = None
    if schema is not None:
        contract = Contract.parse(decode(schema).get("classifier"))
        contract.check_shape(layers[0][0].shape[1], layers[-1][0].shape[0])
    return layers, contract


def load_classifier(path):
    return classifier_data(load_artifact(path, classifier=True))


def load_model(path):
    """Zgodny z AIM 1.0 interfejs zwracający jedynie warstwy."""
    return load_classifier(path)[0]


def export_classifier(layers, contract=None):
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
    if contract is not None:
        contract.check_shape(layers[0][0].shape[1], layers[-1][0].shape[0])
        params[KEY] = encode(classifier=contract.describe())
        write_onnx_contract(model, params[KEY])
    onnx.checker.check_model(model, full_check=True)
    return save(params), model.SerializeToString()
