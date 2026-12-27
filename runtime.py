"""Wykonanie modelu AIM na CPU. Ten plik nie zależy od kompilatora."""

from dataclasses import dataclass

import numpy as np


def read_layers(params):
    """Wspólny format warstw klasyfikatora w pliku źródłowym i modelu wynikowym."""
    count = len(params) // 2
    expected = {f"layers.{i}.{name}" for i in range(count) for name in ("weight", "bias")}
    if not 1 <= count <= 8 or set(params) != expected:
        raise ValueError("Oczekiwano 1…8 par layers.0.weight, layers.0.bias, layers.1.weight itd.")
    layers = []
    bound = None
    for i in range(count):
        w, b = (params[f"layers.{i}.{name}"] for name in ("weight", "bias"))
        if w.dtype != np.float32 or b.dtype != np.float32:
            raise ValueError(f"Warstwa {i} wymaga wag i przesunięć float32.")
        if (w.ndim != 2 or not all(1 <= dim <= 256 for dim in w.shape)
                or b.shape != (w.shape[0],)):
            raise ValueError(f"Warstwa {i} wymaga weight [wyjścia, wejścia] i bias [wyjścia]. "
                             "Każdy wymiar musi należeć do zakresu 1…256.")
        if not np.isfinite(w).all() or not np.isfinite(b).all():
            raise ValueError(f"Warstwa {i} zawiera NaN lub nieskończoność.")
        if bound is None:
            bound = np.full(w.shape[1], 255.0)
        if w.shape[1] != bound.size:
            raise ValueError(f"Liczba wejść warstwy {i} nie pasuje do poprzedniej warstwy.")
        # Oszacuj także wartości pośrednie przed ReLU, z zapasem na zaokrąglenia.
        bound = np.abs(w).astype(np.float64) @ bound + np.abs(b)
        if (bound > float(np.finfo(np.float32).max) / 2).any():
            raise ValueError(f"Warstwa {i} może przekroczyć zakres float32.")
        layers.append((w, b))
    if len(layers[-1][1]) < 2:
        raise ValueError("Klasyfikator musi zwracać wyniki co najmniej dwóch klas.")
    return tuple(layers)


@dataclass(frozen=True)
class Classifier:
    prefix: str
    steps: np.ndarray
    inputs: np.ndarray
    layers: tuple
    labels: np.ndarray

    def predict(self, h, source, powers):
        # Aktywna pozycja wybiera jeden zestaw argumentów wspólnych wag.
        active = h[self.steps]
        call = active.argmax()
        if not active[call]:
            return self.labels[0]
        values = source[self.inputs[call]] @ powers
        for i, (w, bias) in enumerate(self.layers):
            if i:
                values = np.maximum(0, values)
            values = w @ values + bias
        return self.labels[values.argmax()]


def classifiers(weights):
    """Odtwórz klasyfikatory z tensorów, bez dostępu do plików importowanych."""
    remaining = {key for key in weights if key.startswith("model.")}
    width = weights["h0"].size
    models = []
    while remaining:
        prefix = f"model.{len(models)}."
        group = {key for key in remaining if key.startswith(prefix)}
        remaining -= group
        params = {key[len(prefix):]: weights[key] for key in group}
        steps = params.pop("steps", None)
        inputs = params.pop("inputs", None)
        if (steps is None or steps.dtype != np.int64 or steps.ndim != 1 or not steps.size
                or steps.min() < 0 or steps.max() >= width or np.unique(steps).size != steps.size):
            raise ValueError(f"Niepoprawne pozycje wywołań {prefix}steps.")
        layers = read_layers(params)
        features = layers[0][0].shape[1]
        if (inputs is None or inputs.dtype != np.int64
                or inputs.shape != (steps.size, features, 8)
                or inputs.min() < 0 or inputs.max() >= width + 11):
            raise ValueError(f"Niepoprawne adresy argumentów {prefix}inputs.")
        classes = layers[-1][0].shape[0]
        bits = np.arange((classes - 1).bit_length())
        labels = ((np.arange(classes)[:, None] >> bits) & 1).astype(np.float32)
        models.append(Classifier(prefix, steps, inputs, layers, labels))
    return models


def steps_per_token(weights):
    """Modele sprzed AIM 0.4 wykonują najwyżej H kroków na bajt lub EOF."""
    if "steps_per_token" not in weights:
        return weights["h0"].size
    limit = np.asarray(weights["steps_per_token"])
    if limit.shape != () or limit.dtype != np.int64 or not 1 <= limit.item() <= 10_000_000:
        raise ValueError("steps_per_token musi być skalarem int64 z zakresu 1…10 000 000.")
    return limit.item()


def _check_status(status):
    if status == 0:
        return
    if status == 1:
        raise ValueError("Nieprawidłowy indeks tablicy.")
    if status == 2:
        raise ValueError("Przekroczono limit iteracji pętli while.")
    if status == -1:
        raise ValueError("Model nie zwrócił sygnału STOP w limicie kroków.")
    raise ValueError(f"Nieznany status modelu AIM: {status}.")


def infer(weights, data: bytes = b"", trace=None) -> bytes:
    """Jeden krok sieci emituje najwyżej jeden bajt."""
    h, W, b, V = (weights[name] for name in ("h0", "W", "b", "V"))
    H, R = h.size, b.size
    models = classifiers(weights)
    extra = sum(model.labels.shape[1] for model in models)
    if (h.shape != (H,) or b.shape != (R,) or W.shape != (H + 9 + extra, R)
            or V.shape != (R, H + 11) or not H or not R):
        raise ValueError("Kształty tensorów nie pasują do architektury AIM.")
    if any(t.dtype != np.float32 for t in (h, W, b, V)):
        raise ValueError("AIM wymaga tensorów float32.")

    # 0..255 to bajty, 256 oznacza koniec wejścia. Najmłodszy bit jest pierwszy.
    bits = ((np.arange(257)[:, None] >> np.arange(9)) & 1).astype(np.float32)
    powers = (1 << np.arange(8)).astype(np.float32)
    result = bytearray()
    cursor = 0
    status = -1  # Wyczerpanie budżetu, jeżeli model nie wyśle sygnału STOP.
    for step in range(steps_per_token(weights) * (len(data) + 1)):
        token = data[cursor] if cursor < len(data) else 256
        x = np.concatenate((h, bits[token]))
        if models:
            source = np.concatenate((x, np.array([0, 1], dtype=np.float32)))
            predictions = [model.predict(h, source, powers) for model in models]
            x = np.concatenate([x, *predictions])
        hidden = np.maximum(0, x @ W + b)
        z = hidden @ V
        emit, advance, halt = z[-3:]
        byte = int(z[H:H + 8] @ powers) if emit else None
        if trace is not None:
            trace(step, cursor, h, byte, advance, halt)
        h = z[:H]
        if emit:
            result.append(byte)
        if advance:
            if cursor == len(data):
                raise ValueError("Model przekroczył koniec wejścia.")
            cursor += 1
        if halt:
            status = int(halt) - 1 if "steps_per_token" in weights else 0
            break
    _check_status(status)
    return bytes(result)


def infer_onnx(path, data: bytes) -> bytes:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    names = ["output"]
    if any(out.name == "status" for out in session.get_outputs()):
        names.append("status")
    results = session.run(names, {"input": np.frombuffer(data, np.uint8)})
    if len(results) == 2:
        _check_status(results[1].item())
    return results[0].tobytes()
