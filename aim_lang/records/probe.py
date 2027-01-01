"""Lower bounded linear explanations and vote agreement to portable frame operations."""
from pathlib import Path

import numpy as np


def adapter(parser, root):
    from aim_lang.frames.compiler import _load_layers
    name = parser.model_name()
    if name in parser.adapters or name in parser.sizes or name in parser.functions or len(parser.adapters) >= 16:
        parser.error("Podaj unikalną nazwę adaptera. Dozwolonych jest do 16 adapterów.")
    parser.expect("from")
    path = (Path(root) / parser.path()).resolve()
    parser.expect("policy")
    parser.expect("suggest")
    parser.accept(";")
    parser.dependencies.add(path)
    layers, _ = _load_layers(path)
    if len(layers) != 1:
        parser.error("probe wymaga jednej liniowej warstwy.")
    w, b = layers[0]
    if not 2 <= len(b) <= 256:
        parser.error("probe wymaga od 2 do 256 klas.")
    if any(not np.isfinite(a).all() or np.any(a != np.trunc(a)) or np.any(np.abs(a) > 32767)
           for a in (w, b)):
        parser.error("Adapter wymaga całkowitych wag i przesunięć od −32767 do 32767.")
    if not 1 <= w.shape[1] <= 256:
        parser.error("Adapter wymaga od 1 do 256 cech.")
    rows, offsets = w.astype(int).tolist(), b.astype(int).tolist()
    low = min(c + 255*sum(min(x,0) for x in row) for row,c in zip(rows,offsets))
    high = max(c + 255*sum(max(x,0) for x in row) for row,c in zip(rows,offsets))
    if max(abs(low), abs(high), high-low) > 2**31-1:
        parser.error("Wynik lub margines adaptera wykracza poza zakres ramki.")
    parser.adapters[name] = rows, offsets


def _vector(p, active):
    p.expect("(")
    ref = p.expression(active)
    p.expect(")")
    v = p.plan.type(ref)
    if v.kind != "vector" or not v.width:
        p.error("Podaj niepustą tablicę bajtów.")
    if p.plan.ops[ref][0] == "vector":
        return [p.node("field", i) for i in range(v.low, v.high)]
    return [p.node("at", ref, i) for i in range(v.width)]


def probe(p, active):
    name = p.identifier()
    if name not in p.adapters:
        p.error(f"Brak adaptera {name!r}.")
    weights, bias = p.adapters[name]
    x = _vector(p, active)
    if len(x) != len(weights[0]):
        p.error(f"Adapter oczekuje {len(weights[0])} cech.")
    node, const, where = p.node, p.const, p.select
    zero = const(0)

    def term(a, w):
        if not w:
            return zero
        product = a if abs(w) == 1 else node("*", a, const(abs(w)))
        return product if w > 0 else node("-", zero, product)

    contributions = [[term(a, w) for a, w in zip(x, row)] for row in weights]
    scores = []
    for row, b in zip(contributions, bias):
        score = const(b)
        for ref in row:
            if ref != zero:
                score = node("+", score, ref)
        scores.append(score)
    # Strict comparisons retain the earliest label for each tied score.
    flip = node(">", scores[1], scores[0])
    first, second = where(flip, const(1), zero), where(flip, zero, const(1))
    top = where(flip, scores[1], scores[0])
    runner = where(flip, scores[0], scores[1])
    for i, score in enumerate(scores[2:], 2):
        wins, follows = node(">", score, top), node(">", score, runner)
        second = where(wins, first, where(follows, const(i), second))
        runner = where(wins, top, where(follows, score, runner))
        first, top = where(wins, const(i), first), where(wins, score, top)
    # Bounds are checked by Plan even if the labels happen to be equal on some inputs.
    margin = node("abs", node("-", top, runner))

    def gather(label, col):
        result = col[0]
        for i, contribution in enumerate(col[1:], 1):
            result = where(node("==", label, const(i)), contribution, result)
        return result

    best, feature = zero, const(65535)
    for j, col in enumerate(zip(*contributions)):
        if len(set(col)) == 1:
            continue
        value = node("-", gather(first, col), gather(second, col))
        better = node(">", value, best)
        best = where(better, value, best)
        feature = where(better, const(j), feature)
    return dict(first=first, second=second, margin=margin, top_feat=feature)


def agree(p, active):
    votes = _vector(p, active)
    if len(votes) > 256:
        p.error("agree przyjmuje do 256 głosów.")
    missing, vote, conflict = p.const(255), p.const(255), p.false
    for v in votes:
        live = p.node("!=", v, missing)
        seen = p.node("!=", vote, missing)
        different = p.node("!=", vote, v)
        conflict = p.node("or", conflict, p.both(live, p.both(seen, different)))
        vote = p.select(live, v, vote)
    state = p.select(conflict, p.const(2), p.select(p.node("==", vote, missing), p.const(0), p.const(1)))
    return dict(state=state, value=p.select(conflict, missing, vote))
