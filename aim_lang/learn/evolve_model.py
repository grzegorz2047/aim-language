"""AIM 14.2–15.0. Independent forecasts and a bounded decision at one deadline."""
from hashlib import sha256

import numpy as np

from aim_lang.records.extensions import compile_pair
from .generations_model import INDEX, ORDERS, execute, models, simulator, source


BASE = (2, 2, 2, 0)
DOMAIN = len(ORDERS)
EXCEPTION = (0, 4, 3)


def special(order):
    """The fixed, synthetic exception from demos/shadow. Never used with private measurements."""
    return 14 if tuple(order) == EXCEPTION else simulator(order)


def check_order(order):
    if (not isinstance(order, (tuple, list)) or not all(type(n) is int for n in order)
            or tuple(order) not in INDEX):
        raise ValueError("Podaj trzy liczby paczek 0–6, przynajmniej jedną paczkę łącznie.")
    return tuple(order)


def check_deadline(deadline):
    if type(deadline) is not int or not 0 <= deadline <= 255:
        raise ValueError("Termin musi wynosić 0–255 minut.")
    return deadline


def forecasts(weights):
    """Only these hypothetical minutes are used for proposing the next step."""
    pair = compile_pair(source(weights))
    values = execute(models(pair), ORDERS, 1)[:, 0].tolist()
    u, v, w, d = weights
    expected = [u*a + v*b + w*c + d*int(all((a, b, c))) for a, b, c in ORDERS]
    if values != expected:
        raise ValueError("Niezgodna prognoza czasu.")
    return values, fingerprints(pair)


def fingerprints(pair):
    return {name: sha256(raw).hexdigest() for name, raw in
            zip(("safetensors", "onnx"), pair, strict=True)}


def initial(deadline):
    check_deadline(deadline)
    return [2 * sum(order) <= deadline for order in ORDERS]


def _balanced(items):
    if not items:
        return "false"
    if len(items) == 1:
        return items[0]
    mid = len(items)//2
    return f"({_balanced(items[:mid])} || {_balanced(items[mid:])})"


def decision_source(deadline, decisions):
    """Only approved differences from N0. The order number is injective on the guarded domain."""
    base = initial(deadline)
    if len(decisions) != DOMAIN or any(type(x) is not bool for x in decisions):
        raise ValueError("Wymagany jest komplet rozstrzygnięć.")
    keys = [f"(key == {i+1})" for i, decision in enumerate(decisions) if decision != base[i]]
    return f"""# Wynik 1 = tak, 0 = nie. Dla nieobsługiwanego zamówienia wynik jest pusty.
record Order {{ a: u8, b: u8, c: u8, deadline: u8 }}
frame x: Order output 1 {{
    let count = x.a + x.b + x.c
    let key = x.a * 49 + x.b * 7 + x.c
    let exception = x.deadline == {deadline} && {_balanced(keys)}
    if x.a <= 6 && x.b <= 6 && x.c <= 6 && count > 0 {{
        if 2 * count <= x.deadline {{
            if exception {{ emit 0 }} else {{ emit 1 }}
        }} else {{
            if exception {{ emit 1 }} else {{ emit 0 }}
        }}
    }}
}}
"""


def assemble(deadline, decisions):
    code = decision_source(deadline, decisions)
    return code, compile_pair(code)


def verify_program(pair, deadline, decisions):
    """Check all valid orders at ALL byte deadlines, not just the edited slice."""
    check_deadline(deadline)
    engines = models(pair)
    matrix = np.asarray(ORDERS, dtype=np.uint8)
    minutes = matrix.sum(1) * 2
    target = np.asarray(decisions, dtype=np.uint8)
    if target.shape != (DOMAIN,):
        raise ValueError("Brak wyników odniesienia.")
    # Keep temporary tensors small even for a sparse, heavily edited profile.
    for start in range(0, 256, 16):
        thresholds = np.arange(start, start + 16, dtype=np.uint8)
        rows = np.column_stack((np.tile(matrix, (16, 1)), np.repeat(thresholds, DOMAIN)))
        actual = execute(engines, rows, 1)[:, 0].reshape(16, DOMAIN)
        expected = minutes[None, :] <= thresholds[:, None]
        expected[thresholds == deadline] = target
        if not np.array_equal(expected, actual):
            raise ValueError("Złożony program zmienia niezatwierdzoną decyzję lub pomija zatwierdzoną.")
    bad = np.array([(0, 0, 0, deadline), (0, 0, 7, deadline), (255, 0, 0, 255),
                    (0, 7, 0, 0), (0, 1, 255, deadline)], dtype=np.uint8)
    for engine in engines:
        _, n, status = engine.run(bad)
        if np.any(n) or np.any(status):
            raise ValueError("Model przyjmuje dane poza dziedziną.")
    return dict(checked_per_format=DOMAIN * 256, invalid_per_format=len(bad), hashes=fingerprints(pair))


def _dominates(y, x):
    return all(a >= b for a, b in zip(y, x, strict=True))


def _next(rows):
    repeat = [row for row in rows if row["state"] == "repeat"]
    if repeat:
        return dict(order=repeat[0]["order"], reason="Wynik do minuty od progu. Zmierz ponownie.")
    missing = [row["order"] for row in rows if row["state"] == "missing"]
    if not missing:
        return None
    order = min(missing, key=lambda x: (-sum(_dominates(y, x) for y in missing), sum(x), x))
    return dict(order=order, reason="Najwięcej większych składów do porównania. Zgoda dotyczy tylko tej pozycji.")


def _hypothesis(rows):
    measured = [r for r in rows if r["state"] in ("eligible", "keep")]
    for small in measured:
        for large in measured:
            if (not small["observed"] and large["observed"]
                    and _dominates(large["order"], small["order"])):
                return dict(orders=[small["order"], large["order"]],
                            message="Większe zamówienie zmieściło się w terminie, a mniejsze nie. "
                                    "Sprawdź, czy zestaw był już gotowy. To hipoteza bez wpływu na decyzję.")
    return dict(orders=[], message="Brak podstaw do wskazania dodatkowej cechy.")


def contrast(prior, candidate, active, deadline, controls, checked, known=None):
    """Measurements are used for the measured order only. Keep decision and minute metrics apart."""
    before, old_pair = forecasts(prior)
    after, new_pair = forecasts(candidate)
    by_order = {}
    for sample in controls:
        _, a, b, c, value, unit = sample
        by_order.setdefault((a, b, c), []).append(value * (60 if unit == "min" else 1))
    delta = [y-x for x, y in zip(prior, candidate, strict=True)]
    rows = []
    for i, order in enumerate(ORDERS[:checked]):
        previous, proposed = active[i], after[i] <= deadline
        seconds = by_order.get(order, [])
        observed = None
        if previous == proposed:
            state = "same"
        elif not seconds:
            state = "missing"
        elif len({s <= 60*deadline for s in seconds}) > 1 or (known and len(known.get(order, ())) > 1):
            state = "conflict"
        elif abs(seconds[0] - 60*deadline) <= 60 and len(seconds) < 2:
            state = "repeat"
        else:
            observed = seconds[0] <= 60*deadline
            state = "eligible" if observed == proposed else "keep"
        effects = {k: n*v for k, n, v in zip(("a", "b", "c", "full"), (*order, int(all(order))), delta)
                   if n*v}
        rows.append(dict(order=list(order), before=previous, proposed=proposed,
                         before_minutes=before[i], candidate_minutes=after[i], effects=effects,
                         masked=previous != (before[i] <= deadline), state=state,
                         readings=len(seconds), observed=observed))
    counts = {state: sum(r["state"] == state for r in rows)
              for state in ("same", "eligible", "missing", "repeat", "conflict", "keep")}
    return dict(rows=rows, counts=counts, changed_decisions=checked-counts["same"],
                accepted=counts["eligible"],
                changed_minutes=sum(r["before_minutes"] != r["candidate_minutes"] for r in rows),
                before_hashes=old_pair, candidate_hashes=new_pair,
                next=_next(rows), hypothesis=_hypothesis(rows))
