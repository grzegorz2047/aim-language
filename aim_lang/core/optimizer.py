"""Bezstratne zmniejszanie warstwy ReLU i zapis wag sterujących AIM."""

import numpy as np


def _pack(values):
    low, high = values.min(initial=0), values.max(initial=0)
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
    if "W" not in weights:
        return _optimize_sparse(weights)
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


def _optimize_sparse(weights):
    """Łącz jednakowe kolumny W i odpowiadające im wiersze V bez macierzy H × R."""
    from .runtime import prepare_cell
    from .sparse import coalesce, coordinates

    _, W, b, V, _ = prepare_cell(weights)
    h0 = weights["h0"]
    # Tak samo jak w wariancie gęstym nie zmieniaj kolejności sumowania po ręcznej
    # zmianie wag na ułamki lub przy ryzyku utraty precyzji.
    can_merge = (
        all(np.isfinite(t).all() and np.equal(t, np.trunc(t)).all()
            for t in (h0, W.values, b, V.values))
        and np.abs(b).max() <= 65535
        and np.bincount(V.col, weights=np.abs(V.values)).max(initial=0) <= 2**24
    )
    live = ((np.bincount(W.col, minlength=b.size) != 0) | (b > 0))
    live &= np.bincount(V.row, minlength=b.size) != 0
    target = np.arange(b.size, dtype=np.intp)
    if can_merge:
        order = np.argsort(W.col, kind="stable")
        starts = np.r_[0, np.bincount(W.col, minlength=b.size).cumsum()]
        first = {}
        for i in np.flatnonzero(live):
            entries = order[starts[i]:starts[i + 1]]
            key = (W.row[entries].tobytes(), W.values[entries].tobytes(), b[i])
            target[i] = first.setdefault(key, i)

    valid = live[V.row]
    merged = coalesce("V", target[V.row[valid]], V.col[valid], V.values[valid])
    # Usunięcie neuronów po skasowaniu przeciwnych współczynników.
    keep = np.zeros(b.size, dtype=bool)
    keep[merged["V.row"]] = True
    new_index = keep.cumsum() - 1
    selected = keep[W.col]
    result = {k: v.copy() for k, v in weights.items()
              if k != "b" and not k.startswith(("W.", "V."))}
    result["b"] = _pack(b[keep]) if keep.any() else np.zeros(1, np.int8)
    result.update(coordinates("W", W.row[selected], new_index[W.col[selected]],
                              _pack(W.values[selected])))
    result.update(coordinates("V", new_index[merged["V.row"]], merged["V.col"],
                              _pack(merged["V.values"])))
    return result
