"""Odwracalny zapis macierzy jako iloczynu zewnętrznego FP32 z poprawkami."""

import numpy as np


_LIMIT = 16 * 1024 * 1024  # Tylko dla szukania przy konwersji. Rozmiar wag programu sprawdza build.
_TILE = 64 * 1024


def _shape(shape):
    return (isinstance(shape, tuple) and len(shape) == 2
            and all(type(d) is int and d > 0 for d in shape))


def _finite(a):
    # Obie redukcje propagują NaN. Bez tablicy bool rozmiaru całej macierzy.
    return np.isfinite(a.min()) and np.isfinite(a.max())


def _safe_product(x, y):
    # Sprawdź najgorszy iloczyn przed alokacją wyniku.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.isfinite(max(abs(x.min()), abs(x.max())) * max(abs(y.min()), abs(y.max())))


def _samples(n):
    return np.unique(np.r_[np.arange(min(n, 4)), np.linspace(0, n-1, min(n, 12), dtype=int)])


def _candidates(matrix):
    # Próbka tylko porządkuje hipotezy i pozwala szybko odrzucić obce dane.
    # Osobno sprawdzamy obie strony dzielenia, bo inaczej się zaokrąglają.
    m, n = matrix.shape
    rows, cols = _samples(m), _samples(n)
    sample = matrix[np.ix_(rows, cols)]
    pivots = []
    with np.errstate(all="ignore"):
        for i, row in enumerate(sample):
            for j in dict.fromkeys((i % len(cols), int(np.argmax(abs(row))))):
                pivot = row[j]
                if pivot == 0:
                    continue
                for left, length in ((True, m), (False, n)):
                    if length > _TILE:  # nie twórz wielkiego wektora w każdej próbie
                        continue
                    x, y = sample[:, j], row
                    if left:
                        x = x / pivot
                    else:
                        y = y / pivot
                    pred = np.multiply.outer(x, y)
                    misses = np.count_nonzero(pred.view("u4") != sample.view("u4"))
                    if misses <= sample.size // 5:
                        pivots.append((misses, length, i, j, left))
        if np.count_nonzero(sample) <= sample.size // 16:
            negative = np.count_nonzero(np.signbit(sample)) > sample.size // 2
            yield (np.broadcast_to(np.float32(-0.0 if negative else 0.0), (m,)),
                   np.broadcast_to(np.float32(1), (n,)))
        for _, _, i, j, left in sorted(pivots)[:8]:
            x, y = matrix[:, cols[j]], matrix[rows[i], :]
            pivot = sample[i, j]
            yield (x / pivot, y) if left else (x, y / pivot)


def _exceptions(matrix, x, y, limit):
    """Zwróć indeksy w porządku C. Szeroki wiersz dzielimy na mniejsze części."""
    m, n = matrix.shape
    height = max(1, _TILE // n)
    indices = []
    for r in range(0, m, height):
        for c in range(0, n, _TILE):
            a, b = slice(r, r + height), slice(c, c + _TILE)
            with np.errstate(under="ignore"):
                product = np.multiply.outer(x[a], y[b])
            diff = np.flatnonzero(product.view("u4") != matrix[a, b].view("u4"))
            if diff.size:
                limit -= diff.size
                if limit < 0:
                    return None
                indices.append((diff + r*n + c).astype(np.uint32))
    return np.concatenate(indices) if indices else np.empty(0, np.uint32)


def factor(matrix: np.ndarray) -> tuple[np.ndarray, ...] | None:
    """Znajdź bezstratny rozkład lub zwróć None. Brak wyniku nie wyklucza innego rozkładu."""
    if (type(matrix) is not np.ndarray or matrix.dtype != np.float32
            or not matrix.flags.c_contiguous or not _shape(matrix.shape)
            or matrix.size > _LIMIT):
        return None
    m, n = matrix.shape
    if matrix.size <= m + n or not _finite(matrix):
        return None
    limit = min(matrix.size // 16, (matrix.size - m - n - 1) // 2)
    best = None
    for x, y in _candidates(matrix):
        if not _safe_product(x, y):
            continue
        indices = _exceptions(matrix, x, y, limit)
        if indices is not None:
            best = x, y, indices
            if not indices.size:
                break
            limit = indices.size - 1
    if best is None:
        return None
    x, y, indices = best
    vectors = x.copy(), y.copy()
    return vectors + (indices, matrix.ravel()[indices]) if indices.size else vectors


def restore(shape: tuple[int, int], parts: tuple[np.ndarray, ...]) -> np.ndarray:
    """Wykonaj jedno mnożenie FP32 na element, a potem wstaw oryginalne wyjątki."""
    if not _shape(shape) or not isinstance(parts, tuple) or len(parts) not in (2, 4):
        raise ValueError("Niepoprawny kształt lub liczba części iloczynu zewnętrznego.")
    for i, a in enumerate(parts):
        expected = np.uint32 if i == 2 else np.float32
        if (type(a) is not np.ndarray or a.dtype != expected or a.ndim != 1
                or not a.flags.c_contiguous or not a.size):
            raise ValueError("Niepoprawny typ lub układ wektora iloczynu zewnętrznego.")
    x, y = parts[:2]
    if (x.size, y.size) != shape or not _finite(x) or not _finite(y) or not _safe_product(x, y):
        raise ValueError("Niezgodny wymiar lub niefinitywny iloczyn zewnętrzny FP32.")
    if len(parts) == 4:
        indices, values = parts[2:]
        size = shape[0] * shape[1]
        if (indices.size != values.size or indices.size > size // 16 or indices[-1] >= size
                or (indices[1:] <= indices[:-1]).any() or not _finite(values)):
            raise ValueError("Niepoprawne indeksy lub wartości poprawek iloczynu zewnętrznego.")
    with np.errstate(under="ignore"):
        result = np.multiply.outer(x, y)
    if len(parts) == 4:
        result.ravel()[indices] = values
    return result
