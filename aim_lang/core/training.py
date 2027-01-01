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


def _read_text_csv(path, buckets, classes):
    from aim_lang.frames.ir import ngrams_batch

    texts, labels = [], []
    header = None
    first_line = None
    with path.open("rb") as stream:
        lines = (line.decode("utf-8-sig" if i == 0 else "utf-8")
                 for i, line in enumerate(stream))
        reader = csv.reader(lines, strict=True)
        try:
            for row in reader:
                if not row:
                    continue
                where = f"{path}, wiersz {reader.line_num}"
                if len(row) != 2:
                    raise ValueError(f"{where}: dla text_ngrams oczekiwano 2 kolumn (tekst, label), podano {len(row)}.")
                raw_text, raw_label = row[0].strip(), row[1].strip()
                if first_line is None:
                    first_line = reader.line_num
                    if raw_label == "label":
                        if not raw_text or raw_text == "label":
                            raise ValueError(f"{where}: nazwy kolumn muszą być niepuste i unikalne.")
                        header = tuple(f"g{i}" for i in range(buckets)) + ("label",)
                        continue
                if len(texts) >= MAX_ROWS:
                    raise ValueError(f"{where}: plik CSV przekracza limit {MAX_ROWS} próbek.")
                if not raw_text:
                    raise ValueError(f"{where}: tekst próbki nie może być pusty.")
                encoded = raw_text.encode("utf-8")
                if len(encoded) > 512:
                    raise ValueError(f"{where}: tekst próbki przekracza 512 bajtów UTF-8.")
                digits = raw_label.lstrip("0") or "0"
                if (not raw_label.isascii() or not raw_label.isdecimal() or len(digits) > 3
                        or int(digits) > classes - 1):
                    raise ValueError(f"{where}, kolumna label: wpisz liczbę całkowitą 0…{classes - 1}.")
                texts.append(encoded)
                labels.append(int(digits))
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}, wiersz {reader.line_num + 1}: wymagany jest UTF-8.") from exc
        except csv.Error as exc:
            raise ValueError(f"{path}, wiersz {reader.line_num}: niepoprawna składnia CSV.") from exc
    if not texts:
        raise ValueError(f"{path}: plik CSV nie zawiera próbek.")
    width = max(4, max(len(t) for t in texts))
    buf = np.zeros((len(texts), width), dtype=np.uint8)
    for i, t in enumerate(texts):
        buf[i, :len(t)] = np.frombuffer(t, dtype=np.uint8)
    x = ngrams_batch(buf, buckets).astype(np.uint8)
    y = np.array(labels, dtype=np.uint8)
    return x, y, header, first_line


def quantize_int8(layers):
    """Quantize layers to dyadic int8 multiples (q * 2**e, |q| <= 127) exact in WebAssembly f64."""
    import math
    from aim_lang.tools.wasm import exact

    for max_bits in (7, 6, 5, 4, 3, 2, 1):
        peak = (1 << max_bits) - 1
        out = []
        acc_exp = 0
        ok = True
        for w, b in layers:
            w64, b64 = w.astype(np.float64), b.astype(np.float64)
            top = float(np.abs(w64).max())
            if top == 0.0:
                exp_neg = 0
                wq = np.zeros_like(w, dtype=np.float32)
            else:
                exp_neg = math.ceil(math.log2(top / peak))
                if not (-126 <= exp_neg <= 126):
                    ok = False
                    break
                step = 2.0 ** exp_neg
                q = np.clip(np.rint(w64 / step), -127.0, 127.0)
                wq = np.ascontiguousarray((q * step).astype(np.float32))
            acc_exp += exp_neg
            b_exp = max(-126, min(acc_exp, -4))
            b_step = 2.0 ** b_exp
            bq = np.ascontiguousarray((np.rint(b64 / b_step) * b_step).astype(np.float32))
            if not (np.isfinite(wq).all() and np.isfinite(bq).all()):
                ok = False
                break
            out.append((wq, bq))
        if ok:
            candidate = tuple(out)
            if exact(candidate, "f64"):
                return candidate
    raise ValueError("Nie udało się skwantyzować wag modelu do dokładnego formatu int8.")


def datasets(path, sizes, validation=None):
    """Wczytaj dwa zbiory w formie zwracanej przez AIM 1.0."""
    train, test, _ = load_datasets(path, sizes, validation)
    return train, test


def load_datasets(path, sizes, validation=None, *, classes=None, text_ngrams=None):
    """Sprawdź dane oraz ich zgodność z definicją modelu przed treningiem."""
    if (not 2 <= len(sizes) <= 9 or not all(1 <= n <= 256 for n in sizes)
            or sizes[-1] < 2):
        raise ValueError("Wymagane 1…8 warstw, rozmiary 1…256 i co najmniej dwie klasy.")
    if text_ngrams is not None and text_ngrams != sizes[0]:
        raise ValueError(f"text_ngrams ({text_ngrams}) musi zgadzać się z wejściem modelu ({sizes[0]}).")
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Nie znaleziono pliku treningowego CSV {path}.")
    reader = _read_text_csv if text_ngrams is not None else _read_csv
    x, y, header, _ = reader(path, sizes[0], sizes[-1])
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
        vx, vy, other_header, line = reader(validation, sizes[0], sizes[-1])
        if header != other_header:
            raise ValueError(f"{validation}, wiersz {line}: nagłówki i kolejność kolumn "
                             "w obu plikach muszą być identyczne.")
        return (x, y), (vx, vy), contract
    return (x, y), None, contract


def fit(path, sizes, *, epochs, learning_rate, seed, validation=None, classes=None,
        weights="f32", text_ngrams=None) -> TrainingResult:
    """Wytrenuj sieć. Dane walidacyjne służą wyłącznie do końcowej oceny."""
    if weights not in ("f32", "int8"):
        raise ValueError("Parametr weights wymaga wartości f32 albo int8.")
    (x, y), test, contract = load_datasets(path, sizes, validation, classes=classes, text_ngrams=text_ngrams)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            layers = _train(x, y, sizes, epochs, learning_rate, seed)
            if weights == "int8":
                layers = quantize_int8(layers)
            correct, loss = _evaluate(layers, x, y)
            if test is None:
                return TrainingResult(layers, len(y), correct, loss, contract=contract)
            vx, vy = test
            validation_correct, _ = _evaluate(layers, vx, vy)
            return TrainingResult(layers, len(y), correct, loss, len(vy), validation_correct, contract)
    except FloatingPointError as exc:
        raise ValueError("Trening przekroczył zakres liczbowy. Zmniejsz learning_rate.") from exc
