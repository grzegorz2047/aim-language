"""Odtwarzanie macierzy FP32 z parametrów zapisanych w SafeTensors."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
from safetensors.numpy import save

from aim_net import Step, _expression, format_net
import aim_outer25


_CHUNK = 131072


def _chunks(array):
    flat = array.reshape(-1)
    for i in range(0, flat.size, _CHUNK):
        yield flat[i:i + _CHUNK]


def _planes(mask):
    return [i for i in range(32) if mask & (1 << i)]


def _bits(words, mask):
    codes = np.empty((mask.bit_count(), (words.size + 7) // 8), dtype=np.uint8)
    for i, src in enumerate(_chunks(words)):
        start = i * (_CHUNK // 8)
        for row, bit in enumerate(_planes(mask)):
            packed = np.packbits((src >> bit) & 1, bitorder="little")
            codes[row, start:start + packed.size] = packed
    return codes


def _indices(words, mask, base, limit):
    """Wyznacz pozycje wyjątków, ograniczając tymczasowe tablice int64."""
    pieces = []
    for i, src in enumerate(_chunks(words)):
        pos = np.flatnonzero((src ^ base) & mask)
        limit -= pos.size
        if limit < 0:
            return None
        if pos.size:
            pieces.append((pos + i * _CHUNK).astype(np.uint32))
    return np.concatenate(pieces) if pieces else np.empty(0, np.uint32)


def _rare_bits(words, mask, base):
    # Próbka proponuje bity do pominięcia. Każdy pominięty bit zwalnia
    # 1/8 bajtu na element, a pozycja i pełna wartość wyjątku kosztują 8 B.
    sample = words.ravel()[np.linspace(0, words.size - 1, min(4096, words.size), dtype=int)]
    rare = 0
    for bit in _planes(mask):
        ones = np.count_nonzero(sample & (1 << bit))
        if min(ones, sample.size - ones) * 64 < sample.size:
            rare |= 1 << bit
            if ones > sample.size // 2:
                base |= 1 << bit
    if not rare or rare == mask:
        return None
    limit = (rare.bit_count() * ((words.size + 7) // 8) - 1) // 8
    indices = _indices(words, rare, base, limit)
    if indices is None:
        return None
    parts = _bits(words, mask ^ rare), indices, words.ravel()[indices].view(np.float32)
    return parts, {"mask": mask ^ rare, "base": base}


def _check_indices(shape, indices, values, op):
    if (indices.dtype != np.uint32 or indices.ndim != 1
            or values.dtype != np.float32 or values.shape != indices.shape
            or (indices.size and (int(indices[-1]) >= shape[0] * shape[1]
                                 or np.any(indices[:-1] >= indices[1:])))):
        raise ValueError(f"Niepoprawne indeksy lub wartości {op}.")


def _lookup(words):
    # Słownik porównuje bity, żeby nie połączyć -0.0 i +0.0.
    table = np.empty(0, np.uint32)
    for part in _chunks(words):
        table = np.union1d(table, part)
        if table.size > 65536 or table.nbytes + words.size >= words.nbytes:
            return None
    codes = np.empty(words.shape, dtype=np.uint8 if table.size <= 256 else np.uint16)
    for src, dst in zip(_chunks(words), _chunks(codes), strict=True):
        dst[:] = np.searchsorted(table, src)
    return table.view(np.float32), codes


def _restore(shape, rule, parts):
    if rule.op == "outer" and not rule.attrs:
        return aim_outer25.restore(shape, parts)
    if rule.op == "f32" and not rule.attrs and len(parts) == 1:
        half, = parts
        if half.dtype != np.float16 or half.shape != shape:
            raise ValueError("Oczekiwano macierzy f16 o wymiarach wagi.")
        return half.astype(np.float32)
    if rule.op == "sparse" and not rule.attrs and len(parts) == 2:
        indices, values = parts
        _check_indices(shape, indices, values, rule.op)
        matrix = np.zeros(shape, np.float32)
        matrix.reshape(-1)[indices] = values
        return matrix
    if rule.op == "lookup" and not rule.attrs and len(parts) == 2:
        table, codes = parts
        if (table.dtype != np.float32 or table.ndim != 1 or not 1 <= table.size <= 65536
                or codes.shape != shape or codes.dtype not in (np.uint8, np.uint16)
                or int(codes.max()) >= table.size or not np.isfinite(table).all()):
            raise ValueError("Niepoprawny słownik lub indeksy lookup.")
        values = np.empty(shape, np.float32)
        for idx, dst in zip(_chunks(codes), _chunks(values), strict=True):
            dst[:] = table[idx]
        return values
    if rule.op == "bits" and rule.attrs.keys() == {"mask", "base"} and len(parts) in (1, 3):
        codes = parts[0]
        mask, base = rule.attrs["mask"], rule.attrs["base"]
        count = shape[0] * shape[1]
        if (any(type(v) is not int or not 0 <= v < 2**32 for v in (mask, base))
                or mask & base or not 0 < mask.bit_count() < 32 or codes.dtype != np.uint8
                or codes.shape != (mask.bit_count(), (count + 7) // 8)
                or (count % 8 and np.any(codes[:, -1] >> (count % 8)))):
            raise ValueError("Niepoprawna maska lub kody bits.")
        if len(parts) == 3:
            _check_indices(shape, parts[1], parts[2], rule.op)
        words = np.full(shape, base, np.uint32)
        for i, dst in enumerate(_chunks(words)):
            start = i * (_CHUNK // 8)
            for row, bit in enumerate(_planes(mask)):
                src = codes[row, start:start + _CHUNK // 8]
                dst |= np.unpackbits(src, count=dst.size, bitorder="little").astype(np.uint32) << bit
        if len(parts) == 3:
            words.ravel()[parts[1]] = parts[2].view(np.uint32)
        return words.view(np.float32)
    raise ValueError(f"Nieznana funkcja wagi lub błędne argumenty {rule.op!r}.")


def restore_matrix(shape, rule, parts):
    """Wywołujący sprawdza typ, wymiary i budżet wszystkich wag przed alokacją."""
    attrs = rule.attrs.copy()
    expected = attrs.pop("digest", None)
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"Waga {rule.output!r} wymaga skrótu digest odtworzonych danych.")
    matrix = _restore(shape, replace(rule, attrs=attrs), parts)
    if not all(np.isfinite(a).all() for a in _chunks(matrix)) or sha256(matrix).hexdigest() != expected:
        raise ValueError(f"Niepoprawne dane lub skrót po odtworzeniu wagi {rule.output!r}.")
    return matrix


def _candidates(matrix):
    words = matrix.view(np.uint32)
    base = int(np.bitwise_and.reduce(words.ravel()))
    mask = int(np.bitwise_or.reduce(words.ravel())) ^ base
    count = np.count_nonzero(words)
    if count * 2 < matrix.size and (not mask or count * 8 < mask.bit_count() * ((matrix.size + 7) // 8) + 128):
        indices = _indices(words, 0xffffffff, 0, count)
        yield "sparse", (indices, matrix.ravel()[indices]), {}
        del indices
    factors = aim_outer25.factor(matrix)
    if factors is not None:
        yield "outer", factors, {}
    del factors
    # Zwykłe rzutowanie wystarcza dla wag uprzednio zapisanych jako F16.
    with np.errstate(over="ignore", under="ignore"):
        half = matrix.astype(np.float16)
    if all(np.array_equal(a.astype(np.float32).view(np.uint32), b)
           for a, b in zip(_chunks(half), _chunks(words), strict=True)):
        yield "f32", (half,), {}
    del half
    if mask and mask.bit_count() < 32:
        yield "bits", (_bits(words, mask),), {"mask": mask, "base": base}
    if mask and words.size >= 2048:
        patched = _rare_bits(words, mask, base)
        if patched is not None:
            yield "bits", *patched
        del patched
    if mask and mask.bit_count() <= 8:
        # Słownik użyłby co najmniej tego samego bajtu na element i tabeli.
        return
    lookup = _lookup(words)
    if lookup is not None:
        yield "lookup", lookup, {}


def _choose(name, matrix, reserved):
    if matrix.ndim != 2 or matrix.dtype != np.float32 or matrix.size < 128:
        return None
    prefix = name
    while any(f"{prefix}_{i}" in reserved for i in range(4)):
        prefix += "_"
    best = None
    limit = None
    expected = sha256(matrix).hexdigest()
    for op, parts, attrs in _candidates(matrix):
        if sum(a.nbytes for a in parts) >= (limit or matrix.nbytes):
            continue
        names = tuple(f"{prefix}_{i}" for i in range(len(parts)))
        rule = Step(name, op, names, dict(attrs, digest=expected))
        tensors = dict(zip(names, parts, strict=True))
        cost = len(save(tensors)) + len(" = " + _expression(rule))
        if limit is None:
            limit = len(save({name: matrix}))
        if cost >= limit:
            continue
        restored = restore_matrix(matrix.shape, rule, parts)
        if np.array_equal(matrix.view(np.uint32), restored.view(np.uint32)):
            best, limit = (rule, tensors), cost
        del restored
    return best


def encode_matrices(program, arrays, original, *, enabled):
    """Wybór lokalny, potem kontrola pełnego kosztu ze wspólnym nagłówkiem."""
    report = dict(enabled=enabled, functions=[], plain_file_bytes=len(original),
                  stored_file_bytes=len(original), source_extra_bytes=0, saved_bytes=0)
    if not enabled or not arrays:
        return program, original, report
    stored, recipes, functions = {}, [], []
    reserved = set(arrays)
    for name, array in arrays.items():
        choice = _choose(name, array, reserved)
        if choice is None:
            stored[name] = array
            continue
        rule, parts = choice
        stored.update(parts)
        reserved.update(parts)
        recipes.append(rule)
        functions.append(dict(weight=name, kind=rule.op, raw_bytes=array.nbytes,
                              parameter_bytes=sum(a.nbytes for a in parts.values()),
                              exceptions=parts[rule.args[-2]].size if len(parts) >= 3 else 0))
    if not recipes:
        return program, original, report
    packed = save(stored)
    result = replace(program, recipes=tuple(recipes), weights_sha256=sha256(packed).hexdigest())
    extra = len(format_net(result).encode()) - len(format_net(program).encode())
    savings = len(original) - len(packed) - extra
    if savings <= 0:
        return program, original, report
    report.update(functions=functions, stored_file_bytes=len(packed),
                  source_extra_bytes=extra, saved_bytes=savings)
    return result, packed, report
