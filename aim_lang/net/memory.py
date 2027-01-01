"""Statyczny bilans wag i aktywacji płaskiej sieci AIM przed wydzieleniem funkcji."""

from hashlib import sha256
from math import prod

import numpy as np

from .syntax import Net, Port


def _raw(array):
    # Widok bajtów w kolejności C. Nie przechowujemy bufora kopii obok każdej wagi.
    return memoryview(np.ascontiguousarray(array)).cast("B")


def _weights(arrays):
    buckets = {}
    groups = []
    total = unique = 0
    for name, array in arrays.items():
        total += array.nbytes
        raw = _raw(array)
        key = (array.dtype, array.shape, sha256(raw).digest())
        candidates = buckets.setdefault(key, [])
        for members in candidates:
            # Skrót zawęża porównanie. O równości decydują wszystkie bity, także znak zera.
            if raw == _raw(arrays[members[0]]):
                members.append(name)
                break
        else:
            unique += array.nbytes
            members = [name]
            candidates.append(members)
            groups.append(members)
    duplicates = [{"members": names, "bytes_each": arrays[names[0]].nbytes}
                  for names in groups if len(names) > 1]
    return dict(weights_bytes=total, unique_weights_bytes=unique,
                duplicate_weights_bytes=total - unique, duplicate_groups=duplicates)


def _size(port):
    width = 1 if port.dtype == "bool" else int(port.dtype[1:]) // 8
    return int(prod(port.shape)) * width


def memory_report(net: Net, arrays: dict[str, np.ndarray], ports: dict[str, Port]) -> dict:
    """Rozmiary danych, bez narzutu alokatora, pamięci roboczej i optymalizacji silnika.

    Każde działanie tworzy osobny wynik przed zwolnieniem ostatnich użytych
    argumentów. Dane Constant są już w wagach. Krok 0 oznacza wejście.
    Drugi szczyt zakłada, że wywołujący zachowuje wejście do końca obliczeń.
    """
    last = {arg: i for i, step in enumerate(net.steps, 1) for arg in step.args}
    last.update((p.name, len(net.steps)) for p in net.outputs)
    release = [0] * (len(net.steps) + 1)
    input_bytes = _size(net.input)
    input_last = last.get(net.input.name, 0)
    peak = peak_with_input = total = input_bytes
    peak_step = peak_with_input_step = 0
    release[input_last] = input_bytes
    live = input_bytes - release[0]
    for i, step in enumerate(net.steps, 1):
        if step.op != "constant":
            size = _size(ports[step.output])
            total += size
            live += size
            release[last.get(step.output, i)] += size
        if live > peak:
            peak, peak_step = live, i
        retained = live + (input_bytes if i > input_last else 0)
        if retained > peak_with_input:
            peak_with_input, peak_with_input_step = retained, i
        live -= release[i]
    return dict(kind="static_tensor_bytes", peak_step_scope="expanded", separate_outputs=True,
                **_weights(arrays), activation_bytes=total,
                peak_live_activation_bytes=peak, peak_step=peak_step,
                peak_with_input_bytes=peak_with_input, peak_with_input_step=peak_with_input_step)
