"""Porównaj podprzestrzenie wierszy dwóch macierzy bez wykonywania modelu.

SVD bez centrowania zachowuje kierunek średniej. Uczymy się na parzystych
wierszach obu macierzy, a energię mierzymy na nieparzystych wierszach celu.
Jedno przetasowanie kolumn jest kontrolą, nie testem istotności statystycznej.
"""

import numpy as np


_MAX_ELEMENTS = 4 * 1024 * 1024


def _validate(a):
    if (type(a) is not np.ndarray or a.dtype != np.float32 or a.ndim != 2 or not a.size
            or a.shape[1] < 8 or a.size > _MAX_ELEMENTS):
        raise ValueError("Oczekiwano niepustej próbki FP32 o szerokości co najmniej 8 "
                         "i najwyżej 4 Mi elementów.")
    if not np.isfinite(a.min()) or not np.isfinite(a.max()):
        raise ValueError("Próbka zawiera NaN lub nieskończoność.")


def _fit(train, rank):
    try:
        _, values, vectors = np.linalg.svd(train.astype(np.float64), full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Nie udało się wyznaczyć kierunków SVD.") from exc
    # Tolerancja dla precyzji danych wejściowych, obliczenia w FP64.
    tolerance = values[0] * max(train.shape) * np.finfo(np.float32).eps
    available = int(np.count_nonzero(values > tolerance))
    if not available:
        raise ValueError("Zerowy rząd próbki treningowej.")
    k = min(rank, available)
    # Ujednolić znak kierunku, którego SVD samo nie rozstrzyga.
    basis = vectors[:k]
    peak = np.abs(basis).argmax(axis=1)
    basis[basis[np.arange(k), peak] < 0] *= -1
    with np.errstate(under="ignore"):
        return basis.astype(np.float32, order="C"), available, values


def _squared_norm(a):
    return float(np.einsum("ij,ij->", a, a))


def prepare(base: np.ndarray, target: np.ndarray, *, rank=16, seed=25) -> tuple[dict, dict]:
    """Zwróć raport oraz osobne macierze FP32 do powtórzenia pomiaru.

    base, target i shuffled mają k wierszy. test zawiera wiersze 1, 3, 5, ...
    macierzy celu. Raport używa tych samych zaokrąglonych danych w FP64.
    Rząd k jest ograniczony przez numeryczny rząd obu próbek treningowych.
    """
    _validate(base)
    _validate(target)
    width = base.shape[1]
    if target.shape[1] != width or len(target) < 2:
        raise ValueError("Wymagana wspólna szerokość i co najmniej dwa wiersze celu.")
    if type(rank) is not int or rank < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Rząd musi być dodatnią liczbą całkowitą, a ziarno nieujemną.")
    left, left_rank, left_values = _fit(base[::2], rank)
    right, right_rank, right_values = _fit(target[::2], rank)
    k = min(len(left), len(right))
    order = np.random.default_rng(seed).permutation(width)
    arrays = dict(base=left[:k], target=right[:k],
                  shuffled=np.ascontiguousarray(left[:k, order]),
                  test=target[1::2].copy(order="C"))
    test = arrays["test"].astype(np.float64)
    energy = _squared_norm(test)
    if not energy:
        raise ValueError("Zerowa energia próbki testowej.")

    def fraction(x, basis, total):
        # Ortonormalność po zapisie do FP32 jest przybliżona.
        return min(1., _squared_norm(x @ arrays[basis].astype(np.float64).T) / total)

    # Przy remisie na granicy wybrane kierunki mogą zależeć od biblioteki SVD.
    tied = any(k < len(s) and np.isclose(s[k-1], s[k], rtol=1e-7, atol=0)
               for s in (left_values, right_values))
    own = arrays["target"].astype(np.float64)
    stats = dict(width=width, requested_rank=rank, rank=k, seed=seed, tied_cutoff=bool(tied),
                 base_rank=left_rank, target_rank=right_rank,
                 base_train_rows=len(base[::2]), target_train_rows=len(target[::2]),
                 test_rows=len(test), base_energy=fraction(test, "base", energy),
                 target_energy=fraction(test, "target", energy),
                 shuffled_energy=fraction(test, "shuffled", energy),
                 random_energy=k / width, overlap=fraction(own, "base", k),
                 shuffled_overlap=fraction(own, "shuffled", k))
    return stats, arrays


def analyze(base: np.ndarray, target: np.ndarray, *, rank=16, seed=25) -> dict:
    """Udziały energii testowej i nakładanie podprzestrzeni, w skali 0–1.

    Energia to ||test @ B.T||² / ||test||², nakładanie to ||target @ B.T||² / k
    dla bazy B i kierunków celu target. random_energy = k / width jest średnią
    teoretyczną dla podprzestrzeni obróconej losowo i izotropowo.
    """
    return prepare(base, target, rank=rank, seed=seed)[0]
