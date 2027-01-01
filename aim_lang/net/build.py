"""Kompilacja sieci AIM do jednego grafu ONNX, bez dostępu do plików."""

import hashlib
import math
import re
from collections import Counter
from dataclasses import replace
from contextlib import contextmanager
from itertools import count

import numpy as np
import onnx
from onnx import AttributeProto as A, TensorProto as T, helper, numpy_helper
from safetensors.numpy import load

from .branches import check_ifs, flat_nodes, flatten, has_if, match_ifs, subgraphs, write_shapes
from .limits import DEFAULT
from .syntax import COMPARE, MAX_DEPTH, MAX_OUTPUTS, MAX_VECTOR_F32, If, Net, Port, Step, all_steps, check_order
from .matrix import _chunks, restore_matrix
from .wire import constant_size, copy_fields, has_unknown, model_size, tensor_size


DTYPES = {
    "f16": T.FLOAT16, "f32": T.FLOAT, "f64": T.DOUBLE, "bool": T.BOOL,
    "i8": T.INT8, "i16": T.INT16, "i32": T.INT32, "i64": T.INT64,
    "u8": T.UINT8, "u16": T.UINT16, "u32": T.UINT32, "u64": T.UINT64,
}
_TYPES = {code: name for name, code in DTYPES.items()}
OPS = {name.lower(): name for name in (
    "Constant", "Identity", "Gemm", "MatMul", "Add", "Sub", "Mul", "Div",
    "Relu", "LeakyRelu", "Tanh", "Sigmoid", "Softmax", "LogSoftmax", "Elu",
    "Exp", "Log", "Abs", "Neg", "Sqrt", "Clip", "Min", "Max", "Pow",
    "Transpose", "Flatten", "Reshape", "Squeeze", "Unsqueeze", "Concat",
    "Cast", "Gather", "ArgMax", "ArgMin", "ReduceMean", "ReduceSum",
    "ReduceMax", "ReduceMin",
)}
# Tylko te operacje wolno umieścić w zachowanych fragmentach. W szczególności
# nie ma tu podgrafów, operacji losowych ani rozszerzeń wykonawcy.
GRAPH_OPS = {
    "Conv", "MaxPool", "AveragePool", "BatchNormalization", "GlobalAveragePool",
    "GlobalMaxPool",
}
MAX_BYTES = DEFAULT.bytes  # Stały limit trybu multi.


def _check_shape(name, dtype, shape, limits):
    if dtype not in _TYPES:
        raise ValueError(f"Nieobsługiwany typ tensora {name!r} w sieci AIM.")
    if len(shape) > 16 or any(n <= 0 for n in shape):
        raise ValueError(f"Pusty lub dynamiczny tensor {name!r} albo więcej niż 16 wymiarów.")
    if math.prod(shape) > limits.elements:
        raise limits.weights_error(f"Zbyt duży tensor {name!r}", 4 * math.prod(shape))


def open_dims(value_info):
    """Pary (numer, nazwa) wymiarów bez liczby. Zapisane zero to liczba, a nie brak wymiaru."""
    return [(i, dim.dim_param) for i, dim in enumerate(value_info.type.tensor_type.shape.dim)
            if dim.WhichOneof("value") != "dim_value"]


def dims_hint(source):
    """Nazwy brakujących wymiarów wejścia i gotowa opcja. Wymiar bez nazwy wskazuje numer od zera."""
    missing = open_dims(source)
    shown = ", ".join(dict.fromkeys(repr(name) if name else f"numer {i} bez nazwy" for i, name in missing))
    keys = list(dict.fromkeys(name or f"{source.name}:{i}" for i, name in missing))
    example = "opcją --dim NAZWA=LICZBA"
    # Przykład trafi do powłoki, więc nazwa z cudzego pliku nie może zawierać jej znaków specjalnych.
    if all(isinstance(key, str) and re.fullmatch(r"[\w.:+][\w.:+*/, ()-]*", key) for key in keys):
        example = "np. " + " ".join(f"--dim {key}=32" if re.fullmatch(r"[\w.:+-]+", key)
                                    else f'--dim "{key}=32"' for key in keys)
    return f"Nieustalone wymiary wejścia: {shown}. Podaj je w aim convert lub aim verify, {example}."


def port(value_info, limits=DEFAULT) -> Port:
    tensor = value_info.type.tensor_type
    if not tensor.HasField("shape"):
        raise ValueError(f"Brak stałego kształtu tensora {value_info.name!r}.")
    shape = tuple(dim.dim_value for dim in tensor.shape.dim)
    _check_shape(value_info.name, tensor.elem_type, shape, limits)
    return Port(value_info.name, _TYPES[tensor.elem_type], shape)


class OpenInput(ValueError):
    """Wejście z wymiarem bez liczby. problem to sam opis, bez podpowiedzi o --dim."""

    def __init__(self, problem, hint):
        super().__init__(f"{problem} {hint}")
        self.problem = problem


def source_port(value_info, limits=DEFAULT) -> Port:
    """Jak port, ale dla wejścia sieci. Podpowiada, jak ustalić brakujące wymiary."""
    try:
        return port(value_info, limits)
    except ValueError as exc:
        if value_info.type.tensor_type.elem_type not in _TYPES or not open_dims(value_info):
            raise
        raise OpenInput(str(exc), dims_hint(value_info)) from None


def _check_tensor(tensor, limits):
    if tensor.external_data or tensor.data_location != T.DEFAULT or tensor.HasField("segment"):
        raise ValueError("Sieć nie obsługuje zewnętrznych ani dzielonych tensorów ONNX.")
    _check_shape(tensor.name, tensor.data_type, tensor.dims, limits)
    try:
        array = numpy_helper.to_array(tensor)
    except (ValueError, TypeError, OverflowError) as err:
        raise ValueError(f"Niepoprawne dane tensora {tensor.name!r}.") from err
    if not all(np.isfinite(part).all() for part in _chunks(array)):
        raise ValueError(f"Tensor {tensor.name!r} zawiera NaN lub nieskończoność.")


def _check_node(node, limits, extra=()):
    """extra to działania spoza AIM, które sieć może mieć, bo zostaną policzone z góry."""
    op = node.op_type
    if node.domain or node.overload or (op not in OPS.values() and op not in GRAPH_OPS and op not in extra):
        raise ValueError(f"Nieobsługiwany operator ONNX {op!r} w sieci AIM.")
    if len(node.output) != 1 or not node.output[0] or not all(node.input):
        raise ValueError(f"{op} wymaga jednego wyjścia i jawnych argumentów.")
    for attr in node.attribute:
        if (attr.HasField("g") or attr.graphs or attr.HasField("sparse_tensor")
                or attr.sparse_tensors or attr.tensors
                or (attr.HasField("t") and op not in ("Constant", "ConstantOfShape"))):
            raise ValueError(f"Zagnieżdżone dane w atrybucie {op}.{attr.name}.")
    if op == "Constant":
        if (len(node.attribute) != 1 or node.attribute[0].name != "value"
                or node.attribute[0].type != A.TENSOR):
            raise ValueError("Constant wymaga pojedynczego tensora value.")
        _check_tensor(node.attribute[0].t, limits)
        return
    if op == "ConstantOfShape":
        for attr in node.attribute:
            if attr.name != "value" or attr.type != A.TENSOR or math.prod(attr.t.dims) != 1:
                raise ValueError("ConstantOfShape wymaga pojedynczej liczby value.")
            _check_tensor(attr.t, limits)
        return
    for attr in node.attribute:
        if attr.type not in (A.INT, A.FLOAT, A.INTS, A.STRING) or attr.ref_attr_name:
            raise ValueError(f"Nieobsługiwany atrybut {op}.{attr.name}.")
        if attr.name == "training_mode" and attr.i:
            raise ValueError("BatchNormalization nie obsługuje trybu treningu.")
        # Koniec zakresu w Shape bywa największą liczbą i64, co znaczy „do końca”.
        if (not math.isfinite(attr.f) or len(attr.ints) > 32 or abs(attr.i) > limits.elements and op != "Shape"
                or any(abs(d) > limits.elements for d in attr.ints)):
            raise ValueError(f"Nieprawidłowa wartość {op}.{attr.name}.")
        if attr.name in ("kernel_shape", "strides", "dilations") and any(d < 1 for d in attr.ints):
            raise ValueError(f"Nieprawidłowy wymiar {op}.{attr.name}.")
        if attr.name == "group" and attr.i < 1:
            raise ValueError("Nieprawidłowa liczba grup splotu.")


def _match(actual: Port, expected: Port):
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise ValueError(
            f"Tensor {actual.name!r} ma typ {actual.dtype} {actual.shape}, "
            f"oczekiwano {expected.dtype} {expected.shape}."
        )


def _ports(graph, limits):
    tensors = {v.name: port(v, limits) for v in (*graph.input, *graph.value_info, *graph.output)}
    for weight in graph.initializer:
        tensors[weight.name] = Port(weight.name, _TYPES[weight.data_type], tuple(weight.dims))
    return tensors


def _check_conv(node, tensors):
    source, kernel, *bias = (tensors[name].shape for name in node.input)
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    group = attrs.get("group", 1)
    if (len(source) < 3 or len(source) != len(kernel) or kernel[0] % group
            or source[1] != kernel[1] * group
            or tuple(attrs.get("kernel_shape", kernel[2:])) != kernel[2:]
            or bias and bias[0] != (kernel[0],)):
        raise ValueError("Niezgodne wymiary wejścia, filtra lub przesunięcia Conv.")


def check_sizes(node, tensors):
    """Wymiary, których nie sprawdza ONNX. Zły Conv potrafi zakończyć cały proces ONNX Runtime."""
    if node.op_type == "Clip" and any(math.prod(tensors[n].shape) != 1 for n in node.input[1:]):
        raise ValueError("Granice Clip muszą być pojedynczymi liczbami.")
    if node.op_type == "Conv":
        _check_conv(node, tensors)
    if node.op_type == "Gemm":
        # ONNX wnioskuje M i N, ale może nie sprawdzić wspólnego wymiaru K.
        a, b = (tensors[name].shape for name in node.input[:2])
        attrs = {attr.name: attr.i for attr in node.attribute}
        if (len(a) != 2 or len(b) != 2
                or a[0 if attrs.get("transA") else 1] != b[1 if attrs.get("transB") else 0]):
            raise ValueError("Niezgodne wymiary macierzy Gemm.")
        if len(node.input) == 3:
            bias = tensors[node.input[2]].shape
            shape = tensors[node.output[0]].shape
            if len(bias) > 2 or any(b not in (1, d) for b, d in zip(bias[::-1], shape[::-1])):
                raise ValueError("Niezgodny wymiar przesunięcia Gemm.")


def _check_inferred(graph, tensors, limits, selects):
    total = sum(math.prod(t.shape) for t in tensors.values())
    if total > 4 * limits.elements:
        raise limits.weights_error("Za duża suma rozmiarów tensorów w sieci AIM", total)
    used = {v.name for v in graph.output}
    for node in reversed(graph.node):
        if node.output[0] not in used:
            raise ValueError(f"Wynik działania {node.output[0]!r} nie wpływa na wyjście sieci.")
        # Na wynik if wpływają warunek i obie gałęzie.
        used.update(selects.get(node.output[0], node.input))
        if node.output[0] not in tensors:
            raise ValueError(f"Nie udało się ustalić typu wyjścia {node.output[0]!r}.")
        if node.op_type == "Div" and not tensors[node.input[0]].dtype.startswith("f"):
            raise ValueError("Div w sieci AIM wymaga liczb zmiennoprzecinkowych.")
        check_sizes(node, tensors)


def standard_domain(model):
    """Checker i wnioskowanie kształtów wymagają pustej nazwy domeny ONNX."""
    def items(model):
        inner = (n for node in model.graph.node if node.op_type == "If"
                 for attr in node.attribute for n in attr.g.node)
        return *model.opset_import, *model.graph.node, *inner

    if not any(item.domain == "ai.onnx" for item in items(model)):
        return model
    result = onnx.ModelProto()
    result.CopyFrom(model)
    for item in items(result):
        if item.domain == "ai.onnx":
            item.domain = ""
    return result


def _simple(message, texts, others=()):
    """Czy wiadomość ma tylko podane pola, a nazwy w texts są poprawnym tekstem."""
    for field in message.DESCRIPTOR.fields:
        if field.name in others:
            continue
        value = getattr(message, field.name)
        if hasattr(value, "extend"):
            # Niepoprawny UTF-8 protobuf zwraca jako bytes.
            fits = all(isinstance(v, str) for v in value) if field.name in texts else not len(value)
        else:
            fits = isinstance(value, str) if field.name in texts else not message.HasField(field.name)
        if not fits:
            return False
    return not has_unknown(message)


def _is_large(tensor):
    """Czy checker i wnioskowanie mogą dostać sam typ i wymiary tensora.

    Wartości liczb całkowitych i64 oraz i32 bywają wymiarami lub osiami, więc zostają.
    Zostaje też każdy tensor o nietypowej budowie, bo ocenia ją checker.
    """
    return (tensor.data_type not in (T.INT64, T.INT32) and tensor.HasField("raw_data")
            and math.prod(tensor.dims) >= 256
            and _simple(tensor, {"name"}, {"data_type", "dims", "raw_data", "data_location"}))


def _is_large_constant(node):
    """Jak _is_large, ale dla Constant. Węzeł i atrybut też muszą mieć zwykłą budowę."""
    return (node.op_type == "Constant" and len(node.attribute) == 1 and _is_large(node.attribute[0].t)
            and _simple(node.attribute[0], {"name"}, {"type", "t"})
            and _simple(node, {"name", "op_type", "domain", "output"}, {"attribute"}))


def _outline(model):
    """Kopia modelu bez danych dużych tensorów i nazwy dodanych do niej pomocniczych wag.

    Duża waga staje się wejściem o tym samym typie i wymiarach, a duży Constant
    działaniem ConstantOfShape o tym samym wyniku. Dane sprawdził już _check_tensor.
    Wszystko, co odbiega od zwykłego zapisu, przechodzi w całości i ocenia to checker.
    """
    seen = set()
    for name in (t.name for t in model.graph.initializer):
        if name in seen:
            # repr zapisuje znaki sterujące i niepoprawny UTF-8 jako zwykły tekst.
            raise ValueError(f"Powtórzona nazwa wagi {name[:60]!r}{' (skrócona)' if len(name) > 60 else ''}.")
        seen.add(name)
    outline = onnx.ModelProto()
    copy_fields(outline, model, {"graph"})
    source, graph = model.graph, outline.graph
    copy_fields(graph, source, {"node", "initializer"})
    for tensor in source.initializer:
        if _is_large(tensor):
            graph.input.append(helper.make_tensor_value_info(tensor.name, tensor.data_type, tensor.dims))
        else:
            graph.initializer.append(tensor)
    # Także wejścia, których nic nie tworzy. Pomocnicza waga nie może ich zastąpić.
    names = {v.name for v in (*source.input, *source.output, *source.value_info, *source.initializer)}
    names.update(name for _, n in flat_nodes(source) for name in (*n.input, *n.output))
    fresh = (name for name in (f"__shape{i}" for i in count(1)) if name not in names)
    added = []
    for node in source.node:
        if _is_large_constant(node):
            tensor = node.attribute[0].t
            added.append(next(fresh))
            dtype = helper.tensor_dtype_to_np_dtype(tensor.data_type)
            graph.initializer.append(numpy_helper.from_array(np.array(tensor.dims, np.int64), added[-1]))
            graph.node.append(helper.make_node("ConstantOfShape", [added[-1]], node.output,
                                               value=numpy_helper.from_array(np.zeros(1, dtype))))
        else:
            graph.node.append(node)
    return outline, added


def validate_model(model: onnx.ModelProto, limits=DEFAULT) -> onnx.ModelProto:
    """Zwróć sprawdzoną kopię z kształtami wynikającymi z działań i wejść."""
    return shaped_copy(model, inferred_shapes(model, limits))


def inferred_shapes(model, limits=DEFAULT):
    """Sprawdź model i zwróć jego zarys z kształtami, bez danych dużych wag. Model zostaje bez zmian."""
    return _inferred(standard_domain(model), limits)


def shaped_copy(model, shapes):
    """Kopia modelu z kształtami z inferred_shapes."""
    result = standard_domain(model)
    if result is model:
        result = onnx.ModelProto()
        result.CopyFrom(model)
    return _with_shapes(result, shapes)


@contextmanager
def shapes_in(model, shapes):
    """Wpisz kształty w sam model na czas bloku, a potem przywróć jego porty. Nie kopiuje wag."""
    if standard_domain(model) is not model:
        yield shaped_copy(model, shapes)
        return
    fields = ("input", "output", "value_info")
    graph, saved = model.graph, onnx.GraphProto()
    for name in fields:
        getattr(saved, name).extend(getattr(graph, name))
    ifs = [(node, onnx.NodeProto.FromString(node.SerializeToString()))
           for node in graph.node if node.op_type == "If"]
    try:
        yield _with_shapes(model, shapes)
    finally:
        for node, before in ifs:
            node.CopyFrom(before)
        for name in fields:
            graph.ClearField(name)
            getattr(graph, name).extend(getattr(saved, name))


def _with_shapes(model, inferred):
    """Wpisz w model wywnioskowane porty i kształty. Wagi i działania zostają na miejscu."""
    graph = model.graph
    for value, checked in zip(graph.input, inferred.graph.input):
        value.CopyFrom(checked)
    for value, checked in zip(graph.output, inferred.graph.output, strict=True):
        value.CopyFrom(checked)
    graph.ClearField("value_info")
    if has_if(graph):
        # Główny graf opisuje tylko swoje wyniki, a każda gałąź swoje.
        infos = {v.name: v for v in inferred.graph.value_info}
        own = {node.output[0] for node in graph.node}
        graph.value_info.extend(v for v in inferred.graph.value_info if v.name in own)
        write_shapes(graph, infos)
    else:
        graph.value_info.extend(inferred.graph.value_info)
    return model


def check_frame(model, limits):
    """Rozmiar, wersje i budowa modelu, zanim zajrzymy do pojedynczych działań."""
    graph = model.graph
    if not graph.node:
        raise ValueError("Pusta sieć AIM.")
    size = model_size(model)
    if size > limits.bytes:
        raise limits.weights_error("Za duża sieć AIM", size)
    if len(graph.node) > limits.steps:
        raise limits.steps_error("Za dużo działań w sieci AIM", len(graph.node))
    if len(graph.initializer) > 2 * limits.steps:
        raise limits.steps_error(f"Za dużo wag w sieci AIM, {len(graph.initializer)} przy dwóch na działanie",
                                 -(-len(graph.initializer) // 2))
    if (len(model.opset_import) != 1 or model.opset_import[0].domain
            or not 13 <= model.opset_import[0].version <= onnx.defs.onnx_opset_version()
            or not 7 <= model.ir_version <= onnx.IR_VERSION or model.functions
            or model.training_info or graph.sparse_initializer):
        raise ValueError("Wymagany standardowy ONNX od opsetu 13 i IR 7, bez funkcji, "
                         "treningu i rzadkich wag.")
    _check_outputs(graph)


def _check_outputs(graph):
    """Każde wyjście musi być osobnym wynikiem działania. ONNX i ONNX Runtime pozwalają na więcej."""
    if not graph.input:
        raise ValueError("Sieć AIM wymaga wejścia i jednego wyjścia.")
    if not graph.output:
        raise ValueError("Sieć AIM wymaga co najmniej jednego wyjścia.")
    if len(graph.output) > MAX_OUTPUTS:
        raise ValueError(f"Sieć AIM może mieć najwyżej {MAX_OUTPUTS} wyjść, a ta ma {len(graph.output)}.")
    if len(graph.output) == 1:
        return  # Wejście lub waga jako jedyne wyjście oznacza zbędne działania. Odmówi _check_inferred.
    inputs, weights = {v.name for v in graph.input}, {t.name for t in graph.initializer}
    made, seen = {name for node in graph.node for name in node.output}, set()
    for value in graph.output:
        name = value.name
        if name in seen:
            raise ValueError(f"Wyjście {name!r} podano dwa razy. Każde wyjście sieci AIM wymaga osobnego działania.")
        if name in inputs or name in weights:
            what = "wejście sieci" if name in inputs else "waga"
            raise ValueError(f"Wyjście {name!r} to wprost {what}, a nie wynik działania. Sieć AIM zwraca tylko "
                             "wyniki działań, np. identity.")
        if name not in made:
            raise ValueError(f"Wyjścia {name!r} nie tworzy żadne działanie sieci.")
        seen.add(name)


def _inferred(model, limits):
    """Sprawdź cały model i zwróć jego zarys bez danych dużych wag, za to z kształtami.

    Zarys sieci z If jest spłaszczony. Opisy typów w value_info obejmują też obie gałęzie.
    """
    graph = model.graph
    check_frame(model, limits)
    declared = [*(source_port(v, limits) for v in graph.input),
                *(port(v, limits) for v in (*graph.value_info, *graph.output))]
    conditional = has_if(graph)
    inputs = {v.name for v in graph.input}
    for tensor in graph.initializer:
        if tensor.name in inputs:
            raise ValueError("Waga sieci nie może być równocześnie wejściem ONNX.")
        _check_tensor(tensor, limits)
    if conditional:
        check_ifs(graph, limits, _check_node)
        # ONNX pozwala pominąć typ wyniku gałęzi. Podany musi się zgadzać z ustalonym.
        inner = [v for node in graph.node if node.op_type == "If" for branch in subgraphs(node)
                 for v in (*branch.value_info, *branch.output) if v.HasField("type")]
        own = {v.name for v in (*graph.input, *graph.initializer)}.union(*(n.output for n in graph.node))
        for v in declared:
            if v.name not in own:
                raise ValueError(f"Nieznany tensor ONNX {v.name!r}.")
        declared += [port(v, limits) for v in inner]
    else:
        for node in graph.node:
            _check_node(node, limits)
    try:
        clean, added = _outline(model)
        onnx.checker.check_model(clean)
        clean, selects = flatten(clean) if conditional else (clean, {})
        # Nie ufamy deklaracjom kształtów pośrednich ani końcowego. Przykładowo
        # Reshape ze zmiennym rozmiarem mógłby inaczej udawać stałe wyjście.
        clean.graph.ClearField("value_info")
        for value in clean.graph.output:
            value.ClearField("type")
            value.type.tensor_type.SetInParent()
        inferred = onnx.shape_inference.infer_shapes(clean, check_type=True, strict_mode=True)
    except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError,
            ValueError, RuntimeError) as err:
        raise ValueError(f"Niepoprawna sieć ONNX. {err}") from err
    tensors = _ports(inferred.graph, limits)
    for name in added:
        del tensors[name]
    _check_inferred(inferred.graph, tensors, limits, selects)
    match_ifs(selects, tensors)
    for expected in declared:
        if expected.name not in tensors:
            raise ValueError(f"Nieznany tensor ONNX {expected.name!r}.")
        _match(tensors[expected.name], expected)
    return inferred


def _verified(blobs, filename, digest, limits):
    if filename not in blobs:
        raise ValueError(f"Brakuje pliku {filename!r}.")
    data = blobs[filename]
    if len(data) > limits.bytes:
        raise limits.weights_error(f"Za duży plik {filename!r}", len(data))
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Niezgodna suma SHA-256 pliku {filename!r}.")
    return data


def _weights(net, blobs, limits, consume):
    """Tablice wag po wszystkich kontrolach. Każda ma własny bufor, który można zwolnić osobno."""
    if net.weights_file is None:
        if net.weights or net.recipes:
            raise ValueError("Brakuje deklaracji pliku wag.")
        return {}
    # Odtwarzanie macierzy może znacząco zwiększyć rozmiar danych. Najpierw
    # sprawdź wszystkie deklaracje, także ich łączny koszt po rozwinięciu.
    rules = {s.output: s for s in net.recipes}
    names = {w.name for w in net.weights}
    if len(rules) != len(net.recipes) or not rules.keys() <= names:
        raise ValueError("Powtórzona lub nieznana definicja wagi.")
    physical = names - rules.keys()
    total = 0
    for w in net.weights:
        _check_shape(w.name, DTYPES[w.dtype], w.shape, limits)
        total += math.prod(w.shape) * np.dtype(helper.tensor_dtype_to_np_dtype(DTYPES[w.dtype])).itemsize
        if w.name in rules:
            if w.dtype != "f32" or len(w.shape) != 2:
                raise ValueError("Funkcja wagi wymaga dwuwymiarowej macierzy f32.")
            for key in rules[w.name].args:
                if key in physical or key in names:
                    raise ValueError(f"Powtórzona nazwa składnika wagi {key!r}.")
                physical.add(key)
    if total > limits.bytes:
        raise limits.weights_error("Za duży łączny rozmiar wag po odtworzeniu", total)
    data = _verified(blobs, net.weights_file, net.weights_sha256, limits)
    try:
        arrays = load(data)
    except Exception as err:
        raise ValueError("Niepoprawne wagi SafeTensors.") from err
    del data
    if consume:
        del blobs[net.weights_file]
    if arrays.keys() != physical:
        raise ValueError("Lista wag SafeTensors nie odpowiada deklaracjom weight.")
    result = {}
    for w in net.weights:
        if w.name in rules:
            rule = rules[w.name]
            array = restore_matrix(w.shape, rule, tuple(arrays.pop(k) for k in rule.args))
        else:
            # Powtórzona deklaracja wskazuje tę samą tablicę.
            array = result[w.name] if w.name in result else arrays.pop(w.name)
        if array.dtype != helper.tensor_dtype_to_np_dtype(DTYPES[w.dtype]) or array.shape != w.shape:
            raise ValueError(f"Niezgodny typ lub kształt wagi {w.name!r}.")
        result[w.name] = array
    return result


def _header(name, array):
    """Tensor jak z numpy_helper.from_array, ale jeszcze bez danych."""
    return T(name=name or None, data_type=helper.np_dtype_to_tensor_dtype(array.dtype), dims=array.shape)


def _fill(model, weights, constants):
    """Przenieś dane wag do gotowego grafu. Każdą tablicę zwolnij zaraz po ostatnim użyciu."""
    targets = [(t, t.name) for t in model.graph.initializer]
    targets += [(model.graph.node[i].attribute[0].t, name) for i, name in constants]
    left = Counter(name for _, name in targets)
    for tensor, name in targets:
        left[name] -= 1
        array = weights[name] if left[name] else weights.pop(name)
        data = array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()
        del array
        tensor.raw_data = data


def _fragment(net, decl, blobs, limits):
    data = _verified(blobs, decl.file, decl.sha256, limits)
    try:
        model = onnx.load_model_from_string(data)
    except Exception as err:
        raise ValueError(f"Nie można odczytać fragmentu {decl.file!r}.") from err
    graph = model.graph
    if (len(graph.node) != 1 or graph.node[0].op_type not in GRAPH_OPS or graph.initializer
            or len(graph.input) != len(decl.inputs)):
        raise ValueError(f"Fragment {decl.name!r} musi być jedną dozwoloną operacją bez wag.")
    if len(graph.output) != 1:
        raise ValueError("Sieć AIM wymaga wejścia i jednego wyjścia.")
    model = validate_model(model, limits)
    graph = model.graph
    node = graph.node[0]
    if (model.ir_version != net.ir_version or model.opset_import[0].version != net.opset
            or list(node.input) != [v.name for v in graph.input]
            or node.output[0] != graph.output[0].name):
        raise ValueError(f"Niezgodna wersja lub kolejność portów fragmentu {decl.name!r}.")
    for value, expected in zip(graph.input, decl.inputs, strict=True):
        _match(port(value, limits), expected)
    _match(port(graph.output[0], limits), decl.output)
    return node


def _value(p):
    return helper.make_tensor_value_info(p.name, DTYPES[p.dtype], p.shape)


def _constant(step, weights):
    if step.op == "constant":
        if step.attrs or len(step.args) != 1 or step.args[0] not in weights:
            raise ValueError("constant wymaga dokładnie jednej zadeklarowanej wagi.")
        return _header(step.args[0], weights[step.args[0]])
    values = step.attrs.get("values")
    if (step.args or step.attrs.keys() != {"values"} or not isinstance(values, list)
            or not 1 <= len(values) <= MAX_VECTOR_F32 or any(type(v) not in (int, float) for v in values)):
        raise ValueError(f"vector_f32 wymaga wyłącznie values z listą od 1 do {MAX_VECTOR_F32} liczb.")
    try:
        with np.errstate(over="ignore"):
            array = np.asarray(values, dtype=np.float32)
    except OverflowError as exc:
        raise ValueError("Wartość vector_f32 poza zakresem f32.") from exc
    if not np.isfinite(array).all():
        raise ValueError("Wartości vector_f32 muszą być skończone po rzutowaniu na f32.")
    return numpy_helper.from_array(array)


def _named(net):
    """Nadaj nazwy warunkom i wynikom gałęzi, które ich nie mają. Nie wolno trafić na inną nazwę."""
    if not any(isinstance(s, If) for s in net.steps):
        return net.steps
    occupied = {net.input.name, *(w.name for w in net.weights), *(s.output for s in all_steps(net.steps))}

    def fresh(name):
        while name in occupied:
            name += "_"
        occupied.add(name)
        return name

    def branch(steps, name):
        if not steps or any(isinstance(s, If) or not s.output for s in steps[:-1]) or isinstance(steps[-1], If):
            raise ValueError("Gałąź if musi zawierać działania z nazwami i nie może zawierać kolejnego if.")
        return steps if steps[-1].output else (*steps[:-1], replace(steps[-1], output=fresh(name)))

    return tuple(replace(s, condition=fresh(f"{s.output}__if"), then=branch(s.then, f"{s.output}__then"),
                         other=branch(s.other, f"{s.output}__else")) if isinstance(s, If) else s
                 for s in net.steps)


def _size(step, sizes):
    """Liczba działań po rozwinięciu fn. Warunek liczy porównanie, If i obie gałęzie."""
    if isinstance(step, If):
        return 2 + sum(_size(s, sizes) for s in (*step.then, *step.other))
    return sizes.get(step.op, 1)


def expand_functions(net: Net, calls: list | None = None, limits=DEFAULT) -> tuple[Step, ...]:
    """Rozwiń wywołania fn w miejscu użycia, bez zmiany kolejności działań.

    Do calls trafiają pary (funkcja, wywołanie) z nazwami z rozwiniętego programu.
    """
    written = max(sum(1 for _ in all_steps(net.steps)), len(net.graphs),
                  sum(len(fn.steps) for fn in net.functions))
    if written > limits.steps:
        raise limits.steps_error("Za dużo działań w sieci AIM", written)
    if any(isinstance(s, If) for fn in net.functions for s in fn.steps):
        raise ValueError("Warunek if działa na razie tylko w net, a nie w funkcji fn.")
    named = _named(net)
    if not net.functions:
        return named
    functions = {fn.name: fn for fn in net.functions}
    graphs = {g.name for g in net.graphs}
    reserved = OPS.keys() | DTYPES.keys() | graphs | {"vector_f32", net.name}
    if len(functions) != len(net.functions) or reserved & functions.keys():
        raise ValueError("Powtórzona nazwa funkcji fn lub konflikt z działaniem sieci AIM.")
    check_order(net.functions, functions.keys())
    known = functions.keys() | OPS.keys() | DTYPES.keys() | {"vector_f32"}
    for fn in net.functions:
        if any(s.op in graphs for s in fn.steps):
            raise ValueError(f"Funkcja {fn.name!r} nie może wywoływać fragmentu graph.")
        unknown = [s.op for s in fn.steps if s.op not in known]
        if unknown:
            raise ValueError(f"Nieznane działanie sieci {unknown[0]!r} w funkcji {fn.name!r}.")
    used = {step.op for step in all_steps(net.steps)}
    for fn in reversed(net.functions):
        if fn.name not in used:
            raise ValueError(f"Nieużywana funkcja fn {fn.name!r}.")
        used.update(s.op for s in fn.steps)
    sizes, depths = {}, {}
    for fn in net.functions:
        if not fn.inputs or not fn.steps or fn.steps[-1].output != fn.output.name:
            raise ValueError(f"Funkcja {fn.name!r} wymaga parametrów i wyniku ostatniego let.")
        if len({p.name for p in fn.inputs}) != len(fn.inputs):
            raise ValueError(f"Powtórzony parametr w funkcji {fn.name!r}.")
        used = {name for s in fn.steps for name in s.args}
        if any(p.name not in used for p in fn.inputs):
            raise ValueError(f"Nieużywany parametr w funkcji {fn.name!r}.")
        for step in fn.steps[:-1]:
            if step.output not in used:
                raise ValueError(f"Wynik {step.output!r} nie wpływa na wynik funkcji {fn.name!r}.")
        sizes[fn.name] = sum(sizes.get(s.op, 1) for s in fn.steps)
        depths[fn.name] = 1 + max(depths.get(s.op, 0) for s in fn.steps)
        if depths[fn.name] > MAX_DEPTH:
            raise ValueError(f"Funkcja {fn.name!r} przekracza limit {MAX_DEPTH} poziomów wywołań fn.")

    expanded = sum(_size(s, sizes) for s in net.steps)
    if expanded > limits.steps:
        raise limits.steps_error("Za dużo działań w sieci AIM po rozwinięciu fn", expanded)
    occupied = {net.input.name, *(w.name for w in net.weights), *(s.output for s in all_steps(named)),
                *(s.condition for s in named if isinstance(s, If))}
    candidates = (f"__fn{i}" for i in count(1))
    fresh = (name for name in candidates if name not in occupied)
    remaining = limits.bytes

    def expand(call, steps):
        nonlocal remaining
        if isinstance(call, If):
            steps.append(replace(call, then=body(call.then), other=body(call.other)))
            return
        fn = functions.get(call.op)
        if fn is None:
            steps.append(call)
            return
        if call.attrs or len(call.args) != len(fn.inputs):
            raise ValueError(f"Niepoprawne argumenty funkcji {fn.name!r}.")
        if calls is not None:
            calls.append((fn, call))
        scope = {p.name: arg for p, arg in zip(fn.inputs, call.args, strict=True)}
        for s in fn.steps:
            if s.output in scope or any(arg not in scope for arg in s.args):
                raise ValueError(f"Niepoprawne nazwy lokalne w funkcji {fn.name!r}.")
            args = tuple(scope[arg] for arg in s.args)
            # Wielokrotne użycie długiej nazwy nie może utworzyć olbrzymiego węzła.
            remaining -= sum(len(arg) + 2 for arg in args)
            if remaining < 0:
                raise limits.weights_error("Za duży rozmiar argumentów po rozwinięciu fn")
            out = call.output if s.output == fn.output.name else next(fresh)
            expand(Step(out, s.op, args, s.attrs), steps)
            scope[s.output] = out

    def body(calls):
        steps = []
        for step in calls:
            expand(step, steps)
        return tuple(steps)

    return body(named)


def build_net(net: Net, blobs: dict[str, bytes], limits=DEFAULT, *, consume=False) -> onnx.ModelProto:
    """Wstaw zachowane operacje wprost w graf. Nie zmieniaj kolejności obliczeń.

    consume usuwa plik wag z blobs zaraz po odczytaniu, żeby zwolnić pamięć.
    """
    if not 13 <= net.opset <= onnx.defs.onnx_opset_version() or not 7 <= net.ir_version <= onnx.IR_VERSION:
        raise ValueError("Nieobsługiwana wersja ONNX w deklaracji opset lub ir.")
    calls = []
    steps = expand_functions(net, calls, limits)
    weights = _weights(net, blobs, limits, consume)
    # Waga podana w return dostanie odmowę w check_frame. Przy jednym wyjściu zostaje dawny komunikat.
    returned = {p.name for p in net.outputs} if len(net.outputs) > 1 else set()
    unused = weights.keys() - {name for step in all_steps(steps) for name in step.args} - returned
    if unused:
        raise ValueError(f"Nieużywana waga {min(unused)!r}.")
    graphs = {g.name: g for g in net.graphs}
    unused_graphs = graphs.keys() - {step.op for step in all_steps(steps)}
    if unused_graphs:
        raise ValueError(f"Nieużywany fragment graph {min(unused_graphs)!r}.")
    if (OPS.keys() | DTYPES.keys()) & graphs.keys():
        raise ValueError("Nazwa fragmentu graph przesłania działanie sieci AIM.")
    fragments = {g.name: _fragment(net, g, blobs, limits) for g in net.graphs}
    nodes = []
    initializers = set()
    constants = []
    remaining = limits.bytes

    def add(step, nodes, inside=False):
        nonlocal remaining
        size = 0
        if inside and step.op in ("constant", "vector_f32") and step.op not in fragments:
            raise ValueError(f"Stała {step.op} w gałęzi if. Zapisz ją przed if.")
        # W programach 23.0 vector_f32 mogło nazywać jawnie zadeklarowany graph.
        if step.op in ("constant", "vector_f32") and step.op not in fragments:
            value = _constant(step, weights)
            data = 0
            if step.op == "constant":
                data = weights[step.args[0]].nbytes
                constants.append((len(nodes), step.args[0]))
            if tensor_size(value, data) > remaining:
                raise limits.weights_error("Za duży łączny rozmiar stałych ONNX")
            node = helper.make_node("Constant", [], [step.output], value=value)
            size = constant_size(node, data)
        elif step.op in DTYPES:
            if step.attrs or len(step.args) != 1:
                raise ValueError(f"Rzutowanie {step.op} wymaga jednego argumentu.")
            node = helper.make_node("Cast", step.args, [step.output], to=DTYPES[step.op])
        elif step.op in fragments:
            op = fragments[step.op]
            if step.attrs or len(step.args) != len(op.input):
                raise ValueError(f"Niepoprawne argumenty fragmentu {step.op!r}.")
            node = helper.make_node(op.op_type, step.args, [step.output])
            node.attribute.extend(op.attribute)
        elif step.op in OPS:
            node = helper.make_node(OPS[step.op], step.args, [step.output])
            for name, value in step.attrs.items():
                try:
                    node.attribute.append(helper.make_attribute(name, value))
                except (TypeError, ValueError, OverflowError) as err:
                    raise ValueError(f"Niepoprawny atrybut {step.op}.{name}.") from err
        else:
            raise ValueError(f"Nieznane działanie sieci {step.op!r}.")
        remaining -= size or node.ByteSize()
        if remaining < 0:
            raise limits.weights_error("Za duży łączny rozmiar działań ONNX")
        nodes.append(node)
        initializers.update(node.input)

    def add_if(step):
        """Porównanie i zaraz za nim If. Gałęzie sięgają po wagi i wcześniejsze wyniki po nazwie."""
        nonlocal remaining
        if step.op not in COMPARE or len(step.args) != 2 or step.attrs:
            raise ValueError("Warunek if wymaga jednego porównania dwóch wartości.")
        node = helper.make_node(COMPARE[step.op], step.args, [step.condition])
        remaining -= node.ByteSize()
        nodes.append(node)
        initializers.update(node.input)
        branches = {}
        for name, body in (("then", step.then), ("else", step.other)):
            inner = []
            for s in body:
                add(s, inner, inside=True)
            result = onnx.ValueInfoProto(name=inner[-1].output[0])
            branches[f"{name}_branch"] = helper.make_graph(inner, name, [], [result])
        nodes.append(helper.make_node("If", [step.condition], [step.output], **branches))

    for step in steps:
        if isinstance(step, If):
            add_if(step)
        else:
            add(step, nodes)
    initializers |= returned
    # Waga w constant i w zwykłym działaniu trafia do grafu dwa razy.
    size = limits.bytes - remaining + sum(weights[n].nbytes for n in weights.keys() & initializers)
    if size > limits.bytes:
        raise limits.weights_error("Za duża sieć AIM", size)
    graph = helper.make_graph(nodes, net.name, [_value(net.input)], [_value(p) for p in net.outputs],
                              [_header(name, a) for name, a in weights.items() if name in initializers])
    model = helper.make_model(graph, ir_version=net.ir_version, producer_name="AIM.net/23",
                              opset_imports=[helper.make_opsetid("", net.opset)])
    _fill(model, weights, constants)
    shapes = _inferred(model, limits)
    # Opisy spłaszczonego zarysu obejmują też wyniki w gałęziach if.
    tensors = _ports(shapes.graph, limits)
    result = _with_shapes(model, shapes)
    # Waga użyta wyłącznie w constant trafia do atrybutu, poza inicjalizatorami.
    tensors.update((w.name, w) for w in net.weights)
    calls += [(graphs[step.op], step) for step in all_steps(steps) if step.op in graphs]
    for decl, step in calls:
        for name, expected in zip((*step.args, step.output), (*decl.inputs, decl.output), strict=True):
            try:
                _match(tensors[name], expected)
            except ValueError as exc:
                raise ValueError(f"{exc} Dotyczy {expected.name!r} w wywołaniu {decl.name!r}.") from None
    return result
