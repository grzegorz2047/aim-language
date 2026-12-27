"""Import liniowego łańcucha warstw ONNX bez uruchamiania modelu."""

from functools import cache

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import AttributeProto as A, TensorProto as T


def _features(port):
    tensor = port.type.tensor_type
    dims = tensor.shape.dim
    if (not port.name or tensor.elem_type != T.FLOAT or len(dims) != 2 or dims[1].dim_value <= 0
            or (dims[0].HasField("dim_value") and dims[0].dim_value != 1)):
        raise ValueError("ONNX wymaga float32 [1, liczba cech] lub dynamicznego wymiaru partii.")
    return dims[1].dim_value


def _transpose_b(node):
    transpose = False
    seen = set()
    for attr in node.attribute:
        fields = {field.name for field, _ in attr.ListFields()} - {"name", "type", "doc_string"}
        if node.op_type != "Gemm" or attr.name in seen or fields not in ({"f"}, {"i"}):
            raise ValueError(f"Niedozwolony atrybut ONNX {node.op_type}.{attr.name}.")
        seen.add(attr.name)
        if attr.name in ("alpha", "beta") and attr.type == A.FLOAT and attr.f == 1:
            continue
        if attr.type == A.INT and attr.HasField("i"):
            if attr.name == "transA" and attr.i == 0:
                continue
            if attr.name == "transB" and attr.i in (0, 1):
                transpose = bool(attr.i)
                continue
        raise ValueError("Gemm wymaga alpha=beta=1, transA=0 i transB=0 lub 1.")
    return transpose


def read_onnx(data: bytes) -> list[tuple[np.ndarray, np.ndarray]]:
    """Zwróć pary (W[out, in], b[out]). Między warstwami obowiązuje ReLU."""
    try:
        model = onnx.load_model_from_string(data)
    except (DecodeError, ValueError, TypeError) as exc:
        raise ValueError("Nie można odczytać modelu ONNX.") from exc
    return read_graph(model)


def read_graph(model):
    graph = model.graph
    if (not 4 <= model.ir_version <= onnx.IR_VERSION
            or len(model.opset_import) != 1 or model.opset_import[0].domain
            or not 11 <= model.opset_import[0].version <= onnx.defs.onnx_opset_version()
            or model.functions or model.training_info or graph.sparse_initializer):
        raise ValueError("Wymagany jest standardowy graf ONNX od opsetu 11, bez funkcji i treningu.")
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("Model ONNX musi mieć jedno wejście i jedno wyjście.")
    current = graph.input[0].name
    width = _features(graph.input[0])
    output_width = _features(graph.output[0])
    constants = {}
    for tensor in graph.initializer:
        if tensor.data_location != T.DEFAULT or tensor.external_data:
            raise ValueError("Zewnętrzne dane ONNX są niedozwolone. Umieść wagi w pliku modelu.")
        if (tensor.data_type != T.FLOAT or len(tensor.dims) not in (1, 2)
                or min(tensor.dims) <= 0 or tensor.HasField("segment")):
            raise ValueError("Wagi i przesunięcia ONNX muszą być wektorami lub macierzami float32.")
        if not tensor.name or tensor.name in constants or tensor.name == current:
            raise ValueError("Nazwy stałych ONNX muszą być unikalne i różne od nazwy wejścia.")
        try:
            constants[tensor.name] = onnx.numpy_helper.to_array(tensor)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Niepoprawne dane tensora ONNX {tensor.name!r}.") from exc

    @cache
    def matrix(name, transpose):
        weight = constants.get(name)
        if weight is None or weight.ndim != 2:
            raise ValueError("Drugi argument Gemm lub MatMul musi być stałą macierzą wag.")
        # SafeTensors zapisuje bufor w kolejności C. Sam widok .T nie zmienia kolejności bajtów.
        return np.ascontiguousarray(weight if transpose else weight.T)

    @cache
    def bias(name, width):
        if not name:
            return np.zeros(width, dtype=np.float32)
        if name not in constants or constants[name].shape not in ((width,), (1, width)):
            raise ValueError(f"Przesunięcie ONNX musi mieć kształt [{width}] lub [1, {width}].")
        return constants[name].reshape(width)

    layers = []
    previous = None
    names = set(constants) | {current}
    for node in graph.node:
        op = node.op_type
        if node.domain or node.overload or op not in ("Gemm", "MatMul", "Add", "Relu"):
            raise ValueError(f"Nieobsługiwany operator ONNX {op!r}.")
        transpose = _transpose_b(node)
        args = list(node.input)
        if op == "Add" and len(args) == 2 and args[1] == current:
            args.reverse()
        if (not args or args[0] != current or len(node.output) != 1
                or not node.output[0] or node.output[0] in names):
            raise ValueError("Graf ONNX musi tworzyć jeden łańcuch bez rozgałęzień i nadpisań.")
        if op == "Relu":
            if previous in (None, "Relu") or len(args) != 1:
                raise ValueError("ReLU może wystąpić tylko między warstwami liniowymi.")
        elif op == "Add":
            if previous != "MatMul" or len(args) != 2 or not args[1]:
                raise ValueError("Add może dodawać stałe przesunięcie wyłącznie po MatMul.")
            layers[-1] = (layers[-1][0], bias(args[1], width))
        else:
            if previous not in (None, "Relu"):
                raise ValueError("Między warstwami liniowymi ONNX brakuje ReLU.")
            if len(args) != 2 and not (op == "Gemm" and len(args) == 3):
                raise ValueError(f"Niepoprawna liczba argumentów operatora ONNX {op}.")
            weight = matrix(args[1], transpose)
            if weight.shape[1] != width:
                raise ValueError("Liczba wejść warstwy ONNX jest niezgodna z rozmiarem danych.")
            width = weight.shape[0]
            layers.append((weight, bias(args[2] if len(args) == 3 else None, width)))
        previous, current = op, node.output[0]
        names.add(current)
    if (not layers or previous == "Relu" or current != graph.output[0].name
            or output_width != width):
        raise ValueError("Wyjście ONNX musi zawierać surowe wyniki ostatniej warstwy liniowej.")
    # Dopiero po wykluczeniu danych zewnętrznych, podgrafów i funkcji.
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as exc:
        raise ValueError("Struktura pliku ONNX jest nieprawidłowa.") from exc
    return layers
