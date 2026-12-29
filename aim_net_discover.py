"""Wydziel powtarzające się obliczenia bez zgadywania znaczenia nazw ani wag."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json

from aim_net import Function, Net, Port, Step
from aim_net_build import DTYPES, OPS


# Stałe granice wyszukiwania. Dłuższy fragment nadal zostaje w net.
MAX_STEPS = 16
MAX_INPUTS = 12


def _layout(port):
    return port.dtype, port.shape


def _candidates(net, ports):
    """Kolejne przedziały z jednym wyjściem, bez zmiany kolejności ONNX.

    Każdy wynik poza ostatnim musi mieć odbiorcę, a ostatnie użycie musi
    przypadać wewnątrz przedziału. Skoro graf jest acykliczny i uporządkowany,
    wszystkie te ścieżki kończą się w ostatnim działaniu.
    """
    steps = net.steps
    last = {arg: i for i, step in enumerate(steps) for arg in step.args}
    last[net.output.name] = len(steps)
    fragments = {g.name for g in net.graphs}
    # Typ liczby i znak zera są istotne w atrybutach ONNX.
    attrs = [json.dumps(s.attrs, sort_keys=True, allow_nan=False) for s in steps]
    types = {name: _layout(p) for name, p in ports.items()}
    for start in range(len(steps) - 1):
        external, internal, body = {}, {}, []
        end_needed = start
        compute = False
        for i in range(start, min(start + MAX_STEPS, len(steps))):
            step = steps[i]
            if step.op in fragments or len(step.args) > 32:
                break
            # Ujemne indeksy oznaczają argumenty w kolejności pierwszego
            # wystąpienia, nieujemne wskazują poprzednie wyniki w funkcji.
            refs = tuple(internal[a] if a in internal else external.setdefault(a, -1 - len(external))
                         for a in step.args)
            if len(external) > MAX_INPUTS:
                break
            internal[step.output] = i - start
            body.append((step.op, refs, attrs[i], types[step.output]))
            compute |= step.op not in ("constant", "identity")
            if i > start and end_needed <= i and compute:
                key = (tuple(types[a] for a in external), tuple(body))
                yield key, start, tuple(external)
            if step.output not in last:
                break
            end_needed = max(end_needed, last[step.output])


def _repetitions(net, ports):
    # Przechowuj pełne opisy tylko dla powtórzeń. Skrót służy wyłącznie
    # do odrzucenia pojedynczych wystąpień. Kolizja nie połączy funkcji.
    counts = Counter(hash(key) for key, _, _ in _candidates(net, ports))
    groups = {}
    if any(n > 1 for n in counts.values()):
        for key, start, args in _candidates(net, ports):
            if counts[hash(key)] > 1:
                groups.setdefault(key, []).append((start, args))
    return groups


def _available(calls, size, occupied):
    """Najwięcej rozłącznych wystąpień tej samej długości, od lewej."""
    end = 0
    for start, args in calls:
        if start >= end and not any(occupied[start:start + size]):
            yield start, args
            end = start + size


def _ranked(groups, occupied):
    ranked = []
    for key, calls in groups.items():
        if len(calls) < 2:
            continue
        size = len(key[1])
        count = sum(1 for _ in _available(calls, size, occupied))
        if count >= 2:
            # Najpierw pokrycie grafu, potem najkrótszy powtarzalny okres.
            # Np. (a b c) × 10 ma pierwszeństwo przed (a b c a b c) × 5.
            # Przy remisie preferuj argumenty pobierane od razu (np. Gemm → Relu).
            first_args = len(set(key[1][0][1]))
            ranked.append(((-size * count, -count, -first_args, calls[0][0]), key))
    return [key for _, key in sorted(ranked, key=lambda item: item[0])]


def _function(name, steps, inputs, ports):
    # Nazwy lokalne są niezależne od eksportera i nazw z pierwszego wystąpienia.
    names = {arg: f"p{i}" if i else "x" for i, arg in enumerate(inputs)}
    params = tuple(replace(ports[arg], name=names[arg]) for arg in inputs)
    body = []
    for i, s in enumerate(steps, 1):
        local = "wynik" if i == len(steps) else f"v{i}"
        body.append(replace(s, output=local, args=tuple(names[arg] for arg in s.args)))
        names[s.output] = local
    return Function(name, params, replace(ports[steps[-1].output], name="wynik"), tuple(body))


def discover_functions(net: Net, ports: dict[str, Port]):
    """Zastąp rozłączne wystąpienia funkcjami z jawnymi argumentami."""
    groups = _repetitions(net, ports)
    occupied = [False] * len(net.steps)
    used = set(ports) | OPS.keys() | DTYPES.keys() | {g.name for g in net.graphs}
    used.update((net.name, "vector_f32"))
    definitions, replacements, report = [], {}, []
    for key in _ranked(groups, occupied):
        size = len(key[1])
        calls = list(_available(groups[key], size, occupied))
        if len(calls) < 2:
            continue
        first, inputs = calls[0]
        body = net.steps[first:first + size]
        stem = "_".join(s.op for s in body[:3])
        name, suffix = stem, 1
        while name in used:
            suffix += 1
            name = f"{stem}_{suffix}"
        used.add(name)
        definitions.append(_function(name, body, inputs, ports))
        for start, args in calls:
            occupied[start:start + size] = [True] * size
            replacements[start] = Step(net.steps[start + size - 1].output, name, args, {})
        signature = json.dumps([net.opset, key], separators=(",", ":")).encode()
        report.append({"name": name, "signature": sha256(signature).hexdigest(),
                       "operators": [s.op for s in body], "calls": len(calls),
                       "start_steps": [start + 1 for start, _ in calls]})
    steps = tuple(replacements.get(i, s) for i, s in enumerate(net.steps)
                  if not occupied[i] or i in replacements)
    return replace(net, steps=steps, functions=tuple(definitions)), report
