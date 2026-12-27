"""Bezstratne zmniejszanie warstwy ReLU i zapis wag sterujących AIM."""

import numpy as np


def _pack(values):
    low, high = values.min(), values.max()
    for dtype in (np.int8, np.int16):
        bounds = np.iinfo(dtype)
        if bounds.min <= low and high <= bounds.max:
            packed = values.astype(dtype)
            if np.array_equal(packed, values):
                return packed
            break
    return values


def _merge(columns, biases, rows, initial):
    # AIM używa całkowitych stanów i bramek. Dla edytowanych, ułamkowych wag
    # zmiana kolejności dodawania może wpłynąć na zaokrąglenia.
    for tensor in (initial, columns, biases, rows):
        if not np.isfinite(tensor).all() or not np.equal(tensor, np.trunc(tensor)).all():
            return
    # Odrzuć również przesunięcia spoza zakresu bramek AIM. Przy dużej
    # aktywacji nawet współczynniki +1 i -1 mogą zmienić wynik zaokrąglenia.
    if np.any(np.abs(biases) > 65535):
        return
    # Każda suma współczynników musi być dokładnie reprezentowalna w float32.
    if (np.abs(rows).sum(axis=0, dtype=np.float64) > 2**24).any():
        return
    columns[columns == 0] = 0  # jeden klucz dla +0 i -0
    first = {}
    for i, column in enumerate(columns):
        key = (column.tobytes(), biases[i])
        target = first.setdefault(key, i)
        if target != i:
            rows[target] += rows[i]
            rows[i].fill(0)


def optimize(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Optymalizacja macierzy sterujących wytworzonych przez kompilator AIM."""
    control = ("W", "b", "V")
    result = {k: v.copy() for k, v in weights.items() if k not in control}
    W, b, V = (np.asarray(weights[k], dtype=np.float32) for k in control)
    live = V.any(axis=1) & (W.any(axis=0) | (b > 0))
    # Indeksowanie maską tworzy kopie. Każdy wiersz columns to jeden neuron.
    columns, biases, rows = W.T[live], b[live], V[live]
    _merge(columns, biases, rows, weights["h0"])
    keep = rows.any(axis=1)  # także sumy, które po połączeniu dały zero
    if not keep.any():
        # Wykonawca wymaga co najmniej jednego neuronu.
        columns = np.zeros((1, W.shape[0]), np.float32)
        biases = np.zeros(1, np.float32)
        rows = np.zeros((1, V.shape[1]), np.float32)
    elif not keep.all():
        columns, biases, rows = columns[keep], biases[keep], rows[keep]
    result["W"] = _pack(np.ascontiguousarray(columns.T))
    result["b"] = _pack(biases)
    result["V"] = _pack(rows)
    return result
