"""Wykonanie modelu AIM na CPU. Ten plik nie zależy od kompilatora."""

from dataclasses import dataclass

import numpy as np

# Wersja układu programu. Niezależna od wersji kompilatora i schematu klas.
FORMAT_VERSION = "2"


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
class Network:
    prefix: str
    layers: tuple

    @property
    def shape(self):
        return self.layers[0][0].shape[1], self.layers[-1][0].shape[0]

    def logits(self, values, head=None, *, target=None):
        for w, bias in self.layers[:-1]:
            values = np.maximum(0, w @ values + bias)
        w, bias = self.layers[-1] if head is None else head
        if head is None:
            scores = w @ values + bias
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                scores = w @ values + bias
            if not np.isfinite(scores).all():
                _check_status(5)
        if target is not None:
            if head is None:
                raise ValueError("Uczenie wymaga prywatnej kopii ostatniej warstwy.")
            _correct(w, bias, values, scores, target)
        return scores


def _correct(w, bias, values, scores, target):
    """Zmień dwa wiersze ostatniej warstwy. Bieżące wywołanie widzi stare logity."""
    if not 0 <= target < scores.size:
        _check_status(4)
    guessed = scores.argmax()
    if guessed == target:
        return
    x = values.astype(np.float64)
    gap = float(scores[guessed]) - float(scores[target])
    norm2 = 1 + (x * x).sum()
    # Ogranicz długość zmiany każdego wiersza wraz z przesunięciem.
    tau = min((1 + gap) / (2 * norm2), 8 / np.sqrt(norm2))
    rows = [target, guessed]
    delta = np.array([tau, -tau])
    with np.errstate(over="ignore", invalid="ignore"):
        changed = (w[rows] + delta[:, None] * x).astype(np.float32)
        offsets = (bias[rows] + delta).astype(np.float32)
    if not (np.isfinite(changed).all() and np.isfinite(offsets).all()):
        _check_status(5)
    w[rows], bias[rows] = changed, offsets


def softmax(logits):
    centered = logits.astype(np.float64) - logits.max()
    exp = np.exp(centered)
    return exp / exp.sum()


@dataclass(frozen=True)
class Classifier:
    prefix: str
    steps: np.ndarray
    inputs: np.ndarray
    members: tuple[Network, ...]
    labels: np.ndarray
    confidence: bool
    teach: np.ndarray | None = None

    @property
    def width(self):
        return self.labels.shape[1] + (7 if self.confidence else 0)

    def predict(self, h, source, powers, learned):
        # Aktywna pozycja wybiera jeden zestaw argumentów wspólnych wag.
        active = h[self.steps]
        call = active.argmax()
        if not active[call]:
            return np.zeros(self.width, dtype=np.float32)
        values = source[self.inputs[call]] @ powers
        if len(self.members) == 1:
            target = None
            if self.teach is not None and self.teach[call, 0]:
                target = int(source[self.teach[call, 1:]] @ powers)
            member = self.members[0]
            scores = member.logits(values, learned.get(member.prefix), target=target)
            if self.confidence:
                probabilities = softmax(scores)
        else:
            # Każdy model ma równy głos niezależnie od skali jego logitów.
            scores = sum(softmax(m.logits(values, learned.get(m.prefix)))
                         for m in self.members) / len(self.members)
            probabilities = scores
        label = self.labels[scores.argmax()]
        if not self.confidence:
            return label
        percent = int(probabilities.max() * 100 + 0.5)
        bits = ((percent >> np.arange(7)) & 1).astype(np.float32)
        return np.concatenate((label, bits))


def classifiers(weights):
    """Odtwórz klasyfikatory z tensorów, bez dostępu do plików importowanych."""
    groups = {}
    for key, tensor in weights.items():
        if key.startswith("model."):
            index, _, field = key[6:].partition(".")
            groups.setdefault(index, {})[field] = tensor
    if set(groups) != {str(i) for i in range(len(groups))}:
        raise ValueError("Nieciągła numeracja modeli AIM.")
    # Sieć może być używana tylko w zespole albo także wywoływana samodzielnie.
    networks = {}
    for index, params in groups.items():
        if "members" not in params:
            layers = {k: v for k, v in params.items() if k.startswith("layers.")}
            networks[int(index)] = Network(f"model.{index}.", read_layers(layers))
    width = weights["h0"].size
    models = []
    used = set()
    for index in range(len(groups)):
        prefix = f"model.{index}."
        params = groups[str(index)].copy()
        if index in networks:
            params = {k: v for k, v in params.items() if not k.startswith("layers.")}
            if not params:
                continue
            members = (networks[index],)
            used.add(index)
        else:
            refs = params.pop("members")
            if (refs.dtype != np.int64 or refs.ndim != 1 or refs.size < 2
                    or np.unique(refs).size != refs.size or not set(refs) <= networks.keys()):
                raise ValueError(f"Niepoprawny skład zespołu {prefix}members.")
            members = tuple(networks[i] for i in refs)
            if len({member.shape for member in members}) != 1:
                raise ValueError("Niezgodne liczby wejść lub klas w zespole.")
            used.update(refs)
        steps = params.pop("steps", None)
        inputs = params.pop("inputs", None)
        percent = params.pop("percent", None)
        teach = params.pop("teach", None)
        if params or (percent is not None and (percent.shape != () or percent.dtype != np.float64
                                               or percent.item() != 100.0)):
            raise ValueError(f"Niepoprawne parametry predykcji {prefix}")
        if (steps is None or steps.dtype != np.int64 or steps.ndim != 1 or not steps.size
                or steps.min() < 0 or steps.max() >= width or np.unique(steps).size != steps.size):
            raise ValueError(f"Niepoprawne pozycje wywołań {prefix}steps.")
        features, classes = members[0].shape
        if (inputs is None or inputs.dtype != np.int64
                or inputs.shape != (steps.size, features, 8)
                or inputs.min() < 0 or inputs.max() >= width + 11):
            raise ValueError(f"Niepoprawne adresy argumentów {prefix}inputs.")
        if teach is not None and (
                len(members) != 1 or teach.dtype != np.int64 or teach.shape != (steps.size, 9)
                or teach.min() < 0 or teach.max() >= width + 11 or teach[:, 0].max() != 1):
            raise ValueError(f"Niepoprawne pozycje lub adresy uczenia {prefix}teach.")
        bits = np.arange((classes - 1).bit_length())
        labels = ((np.arange(classes)[:, None] >> bits) & 1).astype(np.float32)
        models.append(Classifier(prefix, steps, inputs, members, labels, percent is not None, teach))
    if used != networks.keys():
        raise ValueError("Model bez wywołań lub powiązania z zespołem.")
    return models


def learned_heads(models, tail):
    """Widoki wag i przesunięć ostatnich warstw w części stanu przeznaczonej na naukę."""
    heads = {}
    offset = 0
    for model in models:
        if model.teach is None:
            continue
        w, bias = model.members[0].layers[-1]
        split = offset + w.size
        end = split + bias.size
        heads[model.prefix] = (tail[offset:split].reshape(w.shape), tail[split:end])
        offset = end
    if offset != tail.size:
        raise ValueError("Długość pamięci uczenia nie pasuje do modelu.")
    return heads


def steps_per_token(weights):
    """Modele sprzed AIM 0.4 wykonują najwyżej H kroków na bajt lub EOF."""
    if "steps_per_token" not in weights:
        return weights["h0"].size
    limit = np.asarray(weights["steps_per_token"])
    if limit.shape != () or limit.dtype != np.int64 or not 1 <= limit.item() <= 10_000_000:
        raise ValueError("steps_per_token musi być skalarem int64 z zakresu 1…10 000 000.")
    return limit.item()


class ProgramStatus(ValueError):
    """Program-level failure with its numeric code for API consumers."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = int(status)


def _check_status(status):
    if status == 0:
        return
    if status == 1:
        raise ProgramStatus(status, "Nieprawidłowy indeks tablicy.")
    if status == 2:
        raise ProgramStatus(status, "Przekroczono limit iteracji pętli while.")
    if status == 3:
        raise ProgramStatus(status, "Dzielenie przez zero w działaniu / lub %.")
    if status == 4:
        raise ProgramStatus(status, "Etykieta uczenia poza zakresem klas modelu.")
    if status == 5:
        raise ProgramStatus(status, "Model adaptacyjny przekroczył zakres float32. Przywróć poprawny stan.")
    if status == -1:
        raise ProgramStatus(status, "Model nie zwrócił sygnału STOP w limicie kroków.")
    raise ProgramStatus(status, f"Nieznany status modelu AIM: {status}.")


def prepare_cell(weights):
    """Przygotuj oba mnożenia tylko raz, również w przypadku zapisu COO."""
    h, b = weights["h0"], weights["b"]
    H, R = h.size, b.size
    models = classifiers(weights)
    extra = sum(model.width for model in models)
    shapes = ((H + 9 + extra, R), (R, H + 11))
    if h.shape != (H,) or b.shape != (R,) or not H or not R:
        raise ValueError("Kształty tensorów nie pasują do architektury AIM.")
    dtypes = (np.float32, np.int8, np.int16)
    if h.dtype != np.float32 or b.dtype not in dtypes:
        raise ValueError("AIM wymaga stanu float32 i wag sterujących float32, int8 lub int16.")
    if "W" in weights or "V" in weights:
        if any(key.startswith(("W.", "V.")) for key in weights):
            raise ValueError("Nie można mieszać wag gęstych i rzadkich.")
        if not {"W", "V"} <= weights.keys():
            raise ValueError("Brak macierzy W lub V.")
        W, V = weights["W"], weights["V"]
        if (W.shape, V.shape) != shapes:
            raise ValueError("Kształty tensorów nie pasują do architektury AIM.")
        if W.dtype not in dtypes or V.dtype not in dtypes:
            raise ValueError("AIM wymaga wag sterujących float32, int8 lub int16.")
        W, V = (t.astype(np.float32, copy=False) for t in (W, V))
    else:
        from sparse import read_sparse
        W, V = (read_sparse(weights, k, shape)
                for k, shape in zip(("W", "V"), shapes, strict=True))
    # Sterowanie używa wyłącznie h0. Wyuczone parametry mają własne miejsce w stanie.
    learned = [t.ravel() for m in models if m.teach is not None for t in m.members[0].layers[-1]]
    if learned:
        h = np.concatenate([h, *learned])
    return h, W, b.astype(np.float32, copy=False), V, models


def infer(weights, data: bytes = b"", trace=None) -> bytes:
    """Jeden krok sieci emituje najwyżej jeden bajt."""
    cell = prepare_cell(weights)
    output, _, _ = run_chunk(cell, cell[0], data, True, steps_per_token(weights),
                             "steps_per_token" in weights, trace)
    return output


def run_chunk(cell, h, data, final, budget, checked, trace=None):
    """Stop immediately after consuming the last byte of a non-final chunk."""
    initial, W, b, V, models = cell
    H = V.shape[1] - 11
    if h.shape != initial.shape or h.dtype != np.float32:
        raise ValueError("Niepoprawny stan programu AIM.")
    if not data and not final:
        return b"", h, False
    # Uczymy tylko kopię z bieżącej porcji. Po błędzie poprzedni stan pozostaje bez zmian.
    saved = h.copy() if h.size > H else None
    learned = learned_heads(models, saved[H:]) if saved is not None else {}
    h = h[:H]
    # 0..255 to bajty, 256 oznacza koniec wejścia. Najmłodszy bit jest pierwszy.
    bits = ((np.arange(257)[:, None] >> np.arange(9)) & 1).astype(np.float32)
    powers = (1 << np.arange(8)).astype(np.float32)
    result = bytearray()
    cursor = 0
    stopped = False
    status = -1  # Wyczerpanie budżetu, jeżeli model nie wyśle sygnału STOP.
    for step in range(budget * (len(data) + int(final))):
        token = data[cursor] if cursor < len(data) else 256
        x = np.concatenate((h, bits[token]))
        if models:
            source = np.concatenate((x, np.array([0, 1], dtype=np.float32)))
            predictions = [model.predict(h, source, powers, learned) for model in models]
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
            status = int(halt) - 1 if checked else 0
            stopped = True
            break
        if not final and cursor == len(data):
            status = 0
            break
    _check_status(status)
    if saved is not None:
        saved[:H] = h
        h = saved
    return bytes(result), h, stopped


def infer_onnx(path, data: bytes) -> bytes:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    model = path if isinstance(path, bytes) else str(path)
    from aim_device import session as make_session
    session = make_session(ort, model, options)
    if any(inp.name == "state" for inp in session.get_inputs()):
        from streaming import Stream
        return Stream(session).feed(data, final=True)
    names = ["output"]
    if any(out.name == "status" for out in session.get_outputs()):
        names.append("status")
    results = session.run(names, {"input": np.frombuffer(data, np.uint8)})
    if len(results) == 2:
        _check_status(results[1].item())
    return results[0].tobytes()
