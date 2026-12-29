"""Wydziel powtarzające się obliczenia bez zgadywania znaczenia nazw ani wag."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import math

import numpy as np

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


def _suggestion(body, ports, fixed):
    """Rozpoznaj całe wywołanie po walidacji domeny ONNX i inferencji portów."""
    ops = tuple(s.op for s in body)
    if ops not in (("matmul", "sigmoid", "mul"), ("gemm", "relu")):
        return None
    first = body[0]
    dtype, shape = _layout(ports[first.output])
    if (dtype not in ("f16", "f32", "f64")
            or any(ports[a].dtype != dtype for a in first.args)
            or any(s.attrs or _layout(ports[s.output]) != (dtype, shape) for s in body[1:])
            or body[1].args != (first.output,)):
        return None
    if first.op == "matmul":
        if (len(first.args) != 2 or first.attrs
                or body[2].args not in ((first.output, body[1].output), (body[1].output, first.output))):
            return None
        x, w = (ports[a].shape for a in first.args)
        if not x or not w or x[-1] != (w[-2] if len(w) > 1 else w[0]):
            return None
        try:
            batch = np.broadcast_shapes(x[:-2], w[:-2])
        except ValueError:
            return None
        if shape == batch + x[-2:-1] + (w[-1:] if len(w) > 1 else ()):
            return "matmul_silu"
        return None
    if len(first.args) != 3 or first.args[0] in fixed or not set(first.args[1:]) <= fixed:
        return None
    attrs = first.attrs
    if (attrs.keys() - {"transA", "transB", "alpha", "beta"}
            or any(type(attrs.get(k, 0)) is not int or attrs.get(k, 0) not in (0, 1)
                   for k in ("transA", "transB"))
            or any(type(v) not in (float, int) or not v or not math.isfinite(v)
                   for v in (attrs.get("alpha", 1.), attrs.get("beta", 1.)))):
        return None
    x, w, bias = (ports[a].shape for a in first.args)
    x = x[::-1] if attrs.get("transA") else x
    w = w[::-1] if attrs.get("transB") else w
    if (len(x) == len(w) == 2 and x[1] == w[0] and shape == (x[0], w[1])
            and bias in ((w[1],), (1, w[1]))):
        return "affine_relu"
    return None


def discover_functions(net: Net, ports: dict[str, Port]):
    """Zastąp rozłączne wystąpienia funkcjami z jawnymi argumentami."""
    groups = _repetitions(net, ports)
    occupied = [False] * len(net.steps)
    used = set(ports) | OPS.keys() | DTYPES.keys() | {g.name for g in net.graphs}
    used.update((net.name, "vector_f32"))
    fixed = {w.name for w in net.weights}
    for step in net.steps:
        if step.op in ("constant", "identity") and len(step.args) == 1 and step.args[0] in fixed:
            fixed.add(step.output)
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
        # Sygnatura opisuje porty i krawędzie, ale tylko część wywołań
        # może przekazywać stałe wagi. Nazwa musi pasować do wszystkich.
        suggestion = _suggestion(body, ports, fixed)
        if suggestion and all(_suggestion(net.steps[i:i+size], ports, fixed) == suggestion
                              for i, _ in calls[1:]):
            report[-1].update(suggested_name=suggestion, suggestion_source="structure")
    steps = tuple(replacements.get(i, s) for i, s in enumerate(net.steps)
                  if not occupied[i] or i in replacements)
    return replace(net, steps=steps, functions=tuple(definitions)), report
