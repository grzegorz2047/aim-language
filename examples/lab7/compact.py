"""Lab 07. Osobny graf dla poprawnych okien po dziewięć indeksów."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from safetensors import SafetensorError
from safetensors.numpy import load


HERE = Path(__file__).resolve().parent
ALPHABET = 27
WINDOW = 9
HIDDEN = 64


def checked(indices):
    """Wywołaj przed przekazaniem indeksów do ONNX albo C."""
    if (not isinstance(indices, np.ndarray) or indices.dtype != np.uint8
            or indices.ndim != 2 or indices.shape[1] != WINDOW or not len(indices)
            or indices.max() >= ALPHABET):
        raise ValueError("Oczekiwano niepustej tablicy uint8[B,9] o wartościach 0…26.")
    return np.ascontiguousarray(indices)


def pack(rows):
    """Przekształcenie istniejących rekordów one-hot. Nie zgaduj brakującej litery."""
    if (not isinstance(rows, np.ndarray) or rows.dtype != np.uint8
            or rows.ndim != 2 or rows.shape[1] != WINDOW * ALPHABET or not len(rows)):
        raise ValueError("Oczekiwano niepustej tablicy uint8[B,243].")
    groups = rows.reshape(-1, WINDOW, ALPHABET)
    if np.any(groups.sum(axis=2) != 1):
        raise ValueError("Każda grupa 27 bajtów musi zawierać tylko jedną jedynkę i zera.")
    return groups.argmax(axis=2).astype(np.uint8)


def _layers(weights):
    tensors = load(weights)
    if "aim.contract" in tensors:
        # Kolejność cech i klas ma znaczenie. Nie kopiujemy kontraktu 243 cech
        # do pliku o innym wejściu.
        symbols = list("abcdefghijklmnopqrstuvwxyz") + ["edge"]
        features = [f"p{i}_{ch}" for i in range(WINDOW) for ch in symbols]
        contract = json.loads(tensors.pop("aim.contract").tobytes())
        if contract != {"version": 1, "classifier": {
                "input": "u8", "features": features, "classes": ["bez_zmiany", "dodaj", "z_kreska"]}}:
            raise ValueError("Niezgodny kontrakt cech lub klas klasyfikatora Lab 07.")
    spec = {
        "layers.0.weight": ((HIDDEN, WINDOW * ALPHABET), 127),
        "layers.0.bias": ((HIDDEN,), 127),
        "layers.1.weight": ((3, HIDDEN), 127),
        "layers.1.bias": ((3,), 8192),
    }
    if tensors.keys() != spec.keys():
        raise ValueError("Potrzebne są dokładnie dwie warstwy klasyfikatora Lab 07.")
    for name, (shape, bound) in spec.items():
        x = tensors[name]
        if (x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all()
                or np.abs(x).max() > bound or np.any(x != np.trunc(x))):
            raise ValueError(f"{name} wymaga float32{shape} o wartościach całkowitych ±{bound}.")
    return (tensors[name] for name in spec)


def compact(weights: bytes | None = None, *, paired: bool = False) -> bytes:
    """Zbuduj przenośny ONNX. Warunkiem wstępnym inferencji jest checked(input)."""
    if weights is None:
        weights = (HERE / "weights.safetensors").read_bytes()
    w, b, head, bias = _layers(weights)
    columns = w.T.copy().reshape(WINDOW, ALPHABET, HIDDEN)
    # Pierwsza grupa jest obecna dokładnie raz, zatem może wnieść również bias.
    columns[0] += b
    node = h.make_node
    data = {"axis": np.array([1], np.int64), "ok": np.array([0], np.int64),
            "head": head, "bias": bias}
    if paired:
        # Indeksy par (a,b) to 27*a+b. Ostatni symbol ma osobny słownik.
        pair = columns[:8:2, :, None, :] + columns[1:8:2, None, :, :]
        data["table"] = np.vstack([pair.reshape(-1, HIDDEN), columns[8]])
        data["offset"] = np.arange(5, dtype=np.int32) * ALPHABET**2
        encode = np.zeros((WINDOW, 5), np.uint8)
        encode[np.arange(WINDOW), np.arange(WINDOW)//2] = [27, 1]*4 + [1]
        data["encode"] = encode
        first = node("MatMulInteger", ["input", "encode"], ["symbol"])
    else:
        data["table"] = columns.reshape(-1, HIDDEN)
        data["offset"] = np.arange(WINDOW, dtype=np.int32) * ALPHABET
        first = node("Cast", ["input"], ["symbol"], to=T.INT32)
    graph = h.make_graph([
        first,
        node("Add", ["symbol", "offset"], ["index"]),
        node("Gather", ["table", "index"], ["selected"], axis=0),
        node("ReduceSum", ["selected", "axis"], ["sum"], keepdims=0),
        node("Relu", ["sum"], ["hidden"]),
        node("Gemm", ["hidden", "head", "bias"], ["scores"], transB=1),
        node("ArgMax", ["scores"], ["class"], axis=1, keepdims=1, select_last_index=0),
        node("Cast", ["class"], ["output"], to=T.UINT8),
        node("Shape", ["input"], ["batch"], start=0, end=1),
        node("Expand", ["axis", "batch"], ["length"]),
        node("Expand", ["ok", "batch"], ["status"]),
    ], "Lab 07 indexed pairs" if paired else "Lab 07 indexed symbols",
        [h.make_tensor_value_info("input", T.UINT8, ["B", WINDOW])],
        [h.make_tensor_value_info("output", T.UINT8, ["B", 1]),
         h.make_tensor_value_info("length", T.INT64, ["B"]),
         h.make_tensor_value_info("status", T.INT64, ["B"])],
        initializer=[onnx.numpy_helper.from_array(v, k) for k, v in data.items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=HERE / "weights.safetensors")
    parser.add_argument("--paired", action="store_true", help="zapisz większy wariant dla par")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        graph = compact(args.weights.read_bytes(), paired=args.paired)
        with args.output.open("xb") as file:
            file.write(graph)
    except (OSError, ValueError, SafetensorError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
