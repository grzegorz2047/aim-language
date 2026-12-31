"""Trening klasyfikatora AIM na lokalnym pliku CSV."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contracts import Contract
from .runtime import Network, read_layers


MAX_ROWS = 100_000
BLOCK = 1024


@dataclass(frozen=True)
class TrainingResult:
    layers: tuple[tuple[np.ndarray, np.ndarray], ...]
    rows: int
    correct: int
    loss: float
    validation_rows: int = 0
    validation_correct: int = 0
    contract: Contract | None = None


def summary(name, result):
    """Wiersze raportu treningu wspólne dla wszystkich rodzajów programów."""
    lines = [f"Trening {name}: {result.correct}/{result.rows}, strata {result.loss:.6f}"]
    if result.validation_rows:
        lines.append(f"Walidacja {name}: {result.validation_correct}/{result.validation_rows}")
    return lines


def _read_csv(path, features, classes):
    # Jeden bajt na wartość, niezależnie od liczby kolumn i długości zapisu.
    data = bytearray()
    header = None
    columns = features + 1
    first_line = None
    with path.open("rb") as stream:
        # Dekoduj oddzielnie, by błąd UTF-8 wskazywał właściwy wiersz.
        lines = (line.decode("utf-8-sig" if i == 0 else "utf-8")
                 for i, line in enumerate(stream))
        reader = csv.reader(lines, strict=True)
        try:
            for row in reader:
                if not row:
                    continue
                where = f"{path}, wiersz {reader.line_num}"
                fields = tuple(field.strip() for field in row)
                if len(fields) != columns:
                    raise ValueError(f"{where}: oczekiwano {columns} kolumn, podano {len(fields)}.")
                if first_line is None:
                    first_line = reader.line_num
                    if fields[-1] == "label":
                        if not all(fields) or len(set(fields)) != columns:
                            raise ValueError(f"{where}: nazwy kolumn muszą być niepuste i unikalne.")
                        header = fields
                        continue
                if len(data) >= MAX_ROWS * columns:
                    raise ValueError(f"{where}: plik CSV przekracza limit {MAX_ROWS} próbek.")
                for j, field in enumerate(fields):
                    maximum = classes - 1 if j == features else 255
                    digits = field.lstrip("0") or "0"
                    if (not field.isascii() or not field.isdecimal() or len(digits) > 3
                            or int(digits) > maximum):
                        column = "label" if j == features else str(j + 1)
                        raise ValueError(f"{where}, kolumna {column}: wpisz liczbę całkowitą "
                                         f"0…{maximum}. Nagłówek CSV musi kończyć się na label.")
                    data.append(int(digits))
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}, wiersz {reader.line_num + 1}: wymagany jest UTF-8.") from exc
        except csv.Error as exc:
            raise ValueError(f"{path}, wiersz {reader.line_num}: niepoprawna składnia CSV.") from exc
    if not data:
        raise ValueError(f"{path}: plik CSV nie zawiera próbek.")
    rows = np.frombuffer(data, dtype=np.uint8).reshape(-1, columns)
    return rows[:, :-1], rows[:, -1], header, first_line


def _train(x, y, sizes, epochs, learning_rate, seed):
    mean = x.mean(axis=0)
    variance = np.einsum("ij,ij->j", x, x, dtype=np.float64) / len(x) - mean**2
    std = np.sqrt(np.maximum(variance, 0))
    std[std == 0] = 1
    rng = np.random.default_rng(seed)
    layers = [(rng.standard_normal((out, n)) * np.sqrt(2 / n), np.zeros(out))
              for n, out in zip(sizes, sizes[1:])]

    for _ in range(epochs):
        # Bloki ograniczają pamięć aktywacji. Wszystkie używają tych samych wag.
        gradients = [(np.zeros_like(w), np.zeros_like(b)) for w, b in layers]
        for start in range(0, len(x), BLOCK):
            batch = slice(start, start + BLOCK)
            values = (x[batch] - mean) / std
            inputs = []
            for w, b in layers:
                if inputs:
                    np.maximum(values, 0, out=values)
                inputs.append(values)
                values = values @ w.T + b

            # Pochodna entropii krzyżowej względem logitów to softmax minus cel.
            grad = np.exp(values - values.max(axis=1, keepdims=True))
            grad /= grad.sum(axis=1, keepdims=True)
            grad[np.arange(len(grad)), y[batch]] -= 1
            for i in reversed(range(len(layers))):
                dw, db = gradients[i]
                dw += grad.T @ inputs[i]
                db += grad.sum(axis=0)
                if i:
                    grad = (grad @ layers[i][0]) * (inputs[i] > 0)

        # Jeden krok po zsumowaniu gradientów ze wszystkich próbek.
        for (w, b), (dw, db) in zip(layers, gradients, strict=True):
            w -= (learning_rate / len(x)) * dw
            b -= (learning_rate / len(x)) * db

    # Włącz standaryzację do pierwszej warstwy. AIM otrzyma zwykłe bajty.
    w, b = layers[0]
    w /= std
    b -= w @ mean
    params = {}
    for i, (w, b) in enumerate(layers):
        params[f"layers.{i}.weight"] = np.ascontiguousarray(w, dtype=np.float32)
        params[f"layers.{i}.bias"] = np.ascontiguousarray(b, dtype=np.float32)
    return read_layers(params)


def _evaluate(layers, x, y):
    # Ten sam iloczyn macierzy i wektora float32 co w modelu wynikowym AIM.
    network = Network("", layers)
    correct = 0
    loss = 0.0
    for sample, label in zip(x, y, strict=True):
        scores = network.logits(sample.astype(np.float32)).astype(np.float64)
        correct += int(scores.argmax() == label)
        scores -= scores.max()
        loss += np.log(np.exp(scores).sum()) - scores[label]
    return correct, float(loss / len(y))


def datasets(path, sizes, validation=None):
    """Wczytaj dwa zbiory w formie zwracanej przez AIM 1.0."""
    train, test, _ = load_datasets(path, sizes, validation)
    return train, test


def load_datasets(path, sizes, validation=None, *, classes=None):
    """Sprawdź dane oraz ich zgodność z definicją modelu przed treningiem."""
    if (not 2 <= len(sizes) <= 9 or not all(1 <= n <= 256 for n in sizes)
            or sizes[-1] < 2):
        raise ValueError("Wymagane 1…8 warstw, rozmiary 1…256 i co najmniej dwie klasy.")
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Nie znaleziono pliku treningowego CSV {path}.")
    x, y, header, _ = _read_csv(path, sizes[0], sizes[-1])
    contract = None
    if classes is not None:
        if header is None:
            raise ValueError(f"{path}: opcja classes wymaga nagłówka CSV z nazwami cech i label.")
        contract = Contract(header[:-1], classes)
        contract.check_shape(sizes[0], sizes[-1])
    missing = np.flatnonzero(np.bincount(y, minlength=sizes[-1]) == 0)
    if missing.size:
        raise ValueError(f"{path}: w treningu brakuje klas {', '.join(map(str, missing))}.")
    if validation is not None:
        validation = Path(validation)
        if not validation.is_file():
            raise ValueError(f"Nie znaleziono pliku walidacyjnego CSV {validation}.")
        if path.samefile(validation):
            raise ValueError("Trening i walidacja wymagają dwóch różnych plików CSV.")
        vx, vy, other_header, line = _read_csv(validation, sizes[0], sizes[-1])
        if header != other_header:
            raise ValueError(f"{validation}, wiersz {line}: nagłówki i kolejność kolumn "
                             "w obu plikach muszą być identyczne.")
        return (x, y), (vx, vy), contract
    return (x, y), None, contract


def fit(path, sizes, *, epochs, learning_rate, seed, validation=None, classes=None) -> TrainingResult:
    """Wytrenuj sieć. Dane walidacyjne służą wyłącznie do końcowej oceny."""
    (x, y), test, contract = load_datasets(path, sizes, validation, classes=classes)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            layers = _train(x, y, sizes, epochs, learning_rate, seed)
            correct, loss = _evaluate(layers, x, y)
            if test is None:
                return TrainingResult(layers, len(y), correct, loss, contract=contract)
            vx, vy = test
            validation_correct, _ = _evaluate(layers, vx, vy)
            return TrainingResult(layers, len(y), correct, loss, len(vy), validation_correct, contract)
    except FloatingPointError as exc:
        raise ValueError("Trening przekroczył zakres liczbowy. Zmniejsz learning_rate.") from exc
