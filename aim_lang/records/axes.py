"""Osie planu: co zależy od rekordu, co od kandydata, a co od obu.

Wartość skalarna ma kształt [B|1, K|1], wycinek bajtów [B|1, K|1, szerokość].
Obliczenie zależne od jednej osi wykonujemy raz dla tej osi, a nie dla każdej pary.
"""
import numpy as np

from aim_lang.frames.ir import (
    BINARY,
    REDUCTIONS,
    ngrams_batch,
    overlap_batch,
    require,
    trim_prefix_batch,
)


ROW, CANDIDATE = 1, 2
# Kompilator i odczyt planu gwarantują zakres ±2147483647 dla każdej wartości.
NUMBER = np.int32


def needed(plan, roots):
    """Numery operacji potrzebnych do obliczenia wyników, w kolejności planu."""
    seen, stack = set(), list(roots)
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack.extend(inputs(plan.ops[i]))
    return sorted(seen)


def inputs(step):
    """Numery argumentów. Pozostałe liczby w operacji to adresy lub stałe."""
    op, *args = step
    if op in ("const", "true", "false", "field", "vector"):
        return []
    return args[:1] if op in ("digit", "at", "ngrams") else args[1:] if op == "call" else args


def dependencies(plan, column):
    """Dla każdej operacji suma osi, od których zależy. column(i) podaje oś bajtu wejścia."""
    result = []
    for step in plan.ops:
        op, *args = step
        if op in ("field", "vector"):
            first, stop = (args[0], args[0] + 1) if op == "field" else args
            axes = 0
            for i in range(first, stop):
                axes |= column(i)
        elif not inputs(step) and op not in ("const", "true", "false"):
            axes = 0
            for i in range(plan.width):
                axes |= column(i)
        else:
            axes = 0
            for i in inputs(step):
                axes |= result[i]
        result.append(axes)
    return result


def _terms(plan, axes, uses, root):
    """Rozłóż sumę na (dane rekordu, dane kandydata, znak) i pozostałe składniki."""
    products, rest, stack = [], [], [(root, 1)]
    while stack:
        i, sign = stack.pop()
        op, *args = plan.ops[i]
        if op in ("+", "-") and axes[i] == ROW | CANDIDATE and (i == root or uses[i] == 1):
            stack += [(args[1], -sign if op == "-" else sign), (args[0], sign)]
        elif op == "*" and sorted(axes[k] for k in args) == [ROW, CANDIDATE]:
            row, candidate = args if axes[args[0]] == ROW else args[::-1]
            products.append((row, candidate, sign))
        else:
            rest.append((i, sign))
    return products, rest


def _bounds(plan, axes, uses):
    """Dla każdej sumy: liczba iloczynów, granica ich sumy i granica całości, jak w _terms.

    Jedno przejście przez plan, więc długa suma nie jest rozkładana od nowa dla każdego składnika.
    """
    size = [max(abs(t.low), abs(t.high)) for t in plan.types]
    result = [None] * len(plan.ops)
    for i, (op, *args) in enumerate(plan.ops):
        if op not in ("+", "-") or axes[i] != ROW | CANDIDATE:
            continue
        count = bound = total = 0
        for k in args:
            inner, *factors = plan.ops[k]
            if result[k] and uses[k] == 1:
                part = result[k]
            elif inner == "*" and sorted(axes[j] for j in factors) == [ROW, CANDIDATE]:
                product = size[factors[0]] * size[factors[1]]
                part = 1, product, product
            else:
                part = 0, 0, size[k]
            count, bound, total = count + part[0], bound + part[1], total + part[2]
        result[i] = count, bound, total
    return result


def schedule(plan, axes, roots):
    """Kolejność obliczeń. ("dot", i, …) zastępuje sumę iloczynów osi jednym iloczynem macierzy.

    Iloczyn macierzy musi być dokładny. Po konwersji do int32 dodajemy resztę
    składników w innej kolejności niż w źródle. Sprawdź również te sumy częściowe.
    """
    uses = [0] * len(plan.ops)
    for i in needed(plan, roots):
        for k in inputs(plan.ops[i]):
            uses[k] += 1
    bounds = _bounds(plan, axes, uses)
    dots, steps, done, stack = {}, [], set(), [(i, False) for i in reversed(roots)]
    while stack:
        i, ready = stack.pop()
        if i in done:
            continue
        if ready:
            done.add(i)
            steps.append(dots.get(i, i))
            continue
        parents = inputs(plan.ops[i])
        if bounds[i]:
            count, bound, total = bounds[i]
            # Np. (a - 10**9) + b mieści się w int32, ale samo a + b już nie musi.
            # Konserwatywna granica obejmuje każdą kolejność i oba znaki składników.
            if count > 1 and total <= np.iinfo(NUMBER).max:
                products, rest = _terms(plan, axes, uses, i)
                dots[i] = ("dot", i, products, rest, np.float32 if bound <= 2 ** 24 else np.float64)
                parents = [k for a, b, _ in products for k in (a, b)] + [k for k, _ in rest]
        stack.append((i, True))
        stack += [(k, False) for k in reversed(parents) if k not in done]
    return steps


def cost_source(plan):
    """Numer wartości, z której powstały cztery bajty kosztu, albo None."""
    refs, value = [ref for ref, _ in plan.slots[1:]], None
    for ref, base in zip(refs, (1, 256, 65536, 16777216)):
        op, *args = plan.ops[ref]
        if op != "%" or plan.ops[args[1]] != ("const", 256):
            return None
        op, *args = plan.ops[args[0]]
        if op != "/" or plan.ops[args[1]] != ("const", base) or value not in (None, args[0]):
            return None
        value = args[0]
    return value


def check_grid(plan, last):
    """Operacje, które wolno liczyć na siatce. Kandydat jest osobną kolumną, nigdy częścią wycinka."""
    for step in plan.ops:
        op, *args = step
        require(op not in ("call", "label", "score", "margin"), "Reguła decyzji nie może używać modelu.")
        require(op != "vector" or args[1] <= last, "Reguła nie może czytać propozycji.")
        require(op not in REDUCTIONS or args, "Reguła nie może czytać propozycji.")


def _reduce(op, x, other):
    if not x.shape[2]:
        if op == "count" and other is not None:
            # Wartość jest zerem, lecz jej oś musi pasować do pozostałych kolumn dot.
            return np.zeros_like(other, dtype=NUMBER)
        return np.full(x.shape[:2], -1 if op in ("argmin", "argmax") else 0, NUMBER)
    if op == "count":
        x, op = (x != 0 if other is None else x == other[:, :, None]), "sum"
    elif op == "masked_sum":
        x, op = np.where(other != 0, x, 0), "sum"
    if op == "sum":
        return np.sum(x, axis=2, dtype=NUMBER)
    function = {"min": np.min, "max": np.max, "argmin": np.argmin, "argmax": np.argmax}[op]
    return function(x, axis=2).astype(NUMBER, copy=False)


def evaluate(plan, steps, values, rows, candidates, last):
    """Uzupełnij values dla podanych operacji. Rozmiary osi wynikają z danych."""
    for step in steps:
        if isinstance(step, tuple):
            _, i, products, rest, dtype = step
            left = np.concatenate([np.broadcast_to(values[a], (len(rows), 1)) for a, _, _ in products],
                                  axis=1).astype(dtype)
            right = np.concatenate([sign * values[b] for _, b, sign in products]).astype(dtype)
            value = np.matmul(left, right).astype(NUMBER)
            for k, sign in rest:
                value = value + values[k] if sign > 0 else value - values[k]
            values[i] = value
            continue
        i = step
        op, *args = plan.ops[i]
        if op == "const":
            value = np.array([[args[0]]], NUMBER)
        elif op in ("true", "false"):
            value = np.array([[op == "true"]])
        elif op == "field":
            value = candidates if args[0] == last else rows[:, args[0]:args[0]+1].astype(NUMBER)
        elif op == "at":
            value = values[args[0]][:, :, args[1]].astype(NUMBER, copy=False)
        elif op == "vector":
            # Pusty zakres nie czyta żadnej osi. Można go przygotować przed podaniem rekordów.
            value = (np.empty((1, 1, 0), NUMBER) if args[0] == args[1]
                     else rows[:, None, args[0]:args[1]].astype(NUMBER))
        elif op == "ngrams":
            value = ngrams_batch(values[args[0]][:, 0, :], args[1])[:, None, :].astype(NUMBER)
        elif op in ("overlap", "trim_prefix"):
            a2, b2 = values[args[0]][:, 0, :], values[args[1]][:, 0, :]
            n = max(len(a2), len(b2))
            if len(a2) != n:
                a2 = np.broadcast_to(a2, (n, a2.shape[1]))
            if len(b2) != n:
                b2 = np.broadcast_to(b2, (n, b2.shape[1]))
            if op == "overlap":
                value = overlap_batch(a2, b2).astype(NUMBER)
            else:
                value = trim_prefix_batch(a2, b2)[:, None, :].astype(NUMBER)
        elif op in REDUCTIONS:
            value = _reduce(op, values[args[0]], values[args[1]] if len(args) == 2 else None)
        elif op in BINARY:
            value = BINARY[op](values[args[0]], values[args[1]])
        elif op in ("/", "%"):
            func = np.floor_divide if op == "/" else np.remainder
            value = func(values[args[0]], np.maximum(values[args[1]], 1))
        elif op == "digit":
            value = 48 + values[args[0]] // 10 ** args[1] % 10
        elif op == "not":
            value = np.logical_not(values[args[0]])
        elif op == "abs":
            value = np.abs(values[args[0]])
        else:
            value = np.where(*(values[k] for k in args))
        values[i] = value
    return values
