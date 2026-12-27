"""Rzadkie macierze sterujące AIM. Każda zajęta pozycja ma parę indeksów."""

from dataclasses import dataclass

import numpy as np


def coordinates(name, rows, columns, values):
    """Zapis COO w porządku leksykograficznym (wiersz, kolumna)."""
    def indices(a):
        return a.astype(np.int16 if a.max(initial=0) <= 32767 else np.int32, copy=False)

    return {f"{name}.row": indices(rows), f"{name}.col": indices(columns),
            f"{name}.values": values}


def coalesce(name, rows, columns, values):
    """Połącz wkłady do tych samych współczynników i usuń zera po sumowaniu."""
    if not values.size:
        return coordinates(name, rows, columns, values)
    order = np.lexsort((columns, rows))
    rows, columns = rows[order], columns[order]
    starts = np.flatnonzero(np.r_[True, (rows[1:] != rows[:-1]) | (columns[1:] != columns[:-1])])
    sums = np.add.reduceat(values[order], starts)
    mask = sums != 0
    points = starts[mask]
    return coordinates(name, rows[points], columns[points], sums[mask])


def from_edges(name, entries):
    edges = np.fromiter(entries, dtype="i4,i4,f4")
    return coalesce(name, edges["f0"], edges["f1"], edges["f2"])


def compress(weights):
    """Zastąp gęste W i V ich niezerowymi współczynnikami."""
    if "W" not in weights:
        return weights
    result = dict(weights)
    for name in ("W", "V"):
        matrix = result.pop(name)
        rows, columns = matrix.nonzero()
        result.update(coordinates(name, rows, columns, matrix[rows, columns]))
    return result


@dataclass(frozen=True)
class Sparse:
    shape: tuple[int, int]
    row: np.ndarray
    col: np.ndarray
    values: np.ndarray

    # Pozwól obiektowi po prawej stronie wyrażenia x @ W obsłużyć mnożenie.
    __array_priority__ = 1000

    def __rmatmul__(self, x):
        products = x[self.row] * self.values
        return np.bincount(self.col, weights=products, minlength=self.shape[1]).astype(np.float32)


def read_sparse(weights, name, shape):
    """Sprawdź zakresy i unikalność przed dostępem do pamięci stanu."""
    try:
        row, col, values = (weights[name + "." + k] for k in ("row", "col", "values"))
    except KeyError as e:
        raise ValueError(f"Brak tensora rzadkiej macierzy {e.args[0]}.") from e
    if (row.ndim != 1 or row.shape != col.shape or row.shape != values.shape
            or values.dtype not in (np.int8, np.int16, np.float32)
            or not np.isfinite(values).all()):
        raise ValueError(f"Niepoprawne wektory wag rzadkich {name}.")
    for idx, n in zip((row, col), shape, strict=True):
        if idx.dtype not in (np.int16, np.int32) or idx.min(initial=0) < 0 or idx.max(initial=0) >= n:
            raise ValueError(f"Niepoprawny indeks rzadkiej macierzy {name}.")
    if ((row[1:] < row[:-1]) | ((row[1:] == row[:-1]) & (col[1:] <= col[:-1]))).any():
        raise ValueError(f"Nieuporządkowane lub powtórzone pozycje macierzy {name}.")
    return Sparse(shape, row.astype(np.intp), col.astype(np.intp), values.astype(np.float32, copy=False))


def save_program(weights):
    """Wersjonuj program bez dodawania sztucznych tensorów."""
    from runtime import FORMAT_VERSION
    from safetensors.numpy import save

    version = "3" if any(k.endswith(".teach") for k in weights) else FORMAT_VERSION
    return save(weights, metadata={"aim.format": version})


def output_pair(weights, layout=None, *, stream=False):
    """Wybór krótszej serializacji niezależnie dla każdego formatu."""
    from functools import partial
    from onnx_export import export_onnx

    graph = partial(export_onnx, stream=stream)

    if layout not in (None, "sparse", "dense", "auto"):
        raise ValueError("Układ wag musi być jednym z dense, sparse lub auto.")
    dense = "W" in weights
    if layout == "dense" and not dense:
        raise ValueError("Model przekracza budżet gęstych wag. Wybierz --layout sparse.")
    if layout == "sparse":
        weights = compress(weights)
    if layout == "auto" and dense:
        compact = compress(weights)
        return tuple(min(encode(weights), encode(compact), key=len) for encode in (save_program, graph))
    return save_program(weights), graph(weights)
