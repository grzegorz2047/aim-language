"""Eksport decyzji na fikcyjnych danych. Nigdy nie aktywuje wersji w profilu."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import shadow
else:
    import shadow

from aim_lang.records.extensions import compile_pair
from aim_lang.learn.generations_model import ORDERS, models

LIMIT = 15


def _source(log):
    """Dokładne trójki z bezpośrednim odczytem. Żadnej interpolacji z większych partii."""
    clauses = []
    for row in log:
        a, b, c = row["order"]
        if row["minutes"] is not None and row["minutes"] > LIMIT:
            clauses.append(f"(x.a == {a} && x.b == {b} && x.c == {c})")
    confirmed = " ||\n        ".join(clauses) or "false"
    return f"""# Fikcyjne dane. Jeden bajt decyzji 1 = tak, 0 = nie. Puste wyjście = odmowa.
record Order {{ a: u8, b: u8, c: u8, deadline: u8 }}
frame x: Order output 1 {{
    let count = x.a + x.b + x.c
    let supported = {confirmed}
    if x.a <= 6 && x.b <= 6 && x.c <= 6 && count > 0 {{
        if x.deadline == {LIMIT} && supported {{
            emit 0
        }} else {{
            if 2 * count <= x.deadline {{ emit 1 }} else {{ emit 0 }}
        }}
    }}
}}
"""


def _check(programs, rows, expected):
    for p in programs:
        data = np.asarray(rows, np.uint8)
        out, lengths, status = p.run(data)
        if np.any(status) or np.any(lengths != int(expected is not None)):
            raise ValueError("Niepoprawny status lub długość wyniku.")
        if expected is not None and not np.array_equal(out[:, 0], expected):
            raise ValueError("Model wydaje decyzję inną niż próba bezpośrednia.")


def assemble(old, new, measure):
    """Zmiany jednostronne, ustalony próg i jedna niezależna obserwacja na rekord."""
    if shadow.DEADLINE != LIMIT or any(old[x] != (2*sum(x) <= LIMIT) for x in ORDERS):
        raise ValueError("Inna wersja podstawowa lub inny termin.")
    log, simulated = shadow.observe(old, new, measure, monotone=False, budget=len(ORDERS))
    code = _source(log)
    pair = compile_pair(code)
    programs = models(pair)
    _check(programs, [(*x, LIMIT) for x in ORDERS], [simulated[x] for x in ORDERS])
    for deadline in (LIMIT-1, LIMIT+1):
        _check(programs, [(*x, deadline) for x in ORDERS], [2*sum(x) <= deadline for x in ORDERS])
    _check(programs, [(0, 0, 0, LIMIT), (7, 1, 0, LIMIT), (0, 255, 0, LIMIT), (0, 0, 7, LIMIT)], None)
    changes = {x for x in ORDERS if old[x] != simulated[x]}
    observed = {r["order"] for r in log if r["minutes"] is not None and r["minutes"] > LIMIT}
    if changes != observed:
        raise ValueError("Decyzja bez własnego pomiaru.")
    return code, pair, simulated, len(log)


def export(destination):
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Podaj nowy katalog docelowy.")
    old, new = shadow.forecasts()
    code, pair, simulated, asked = assemble(old, new, shadow.special)
    changes = sum(simulated[x] != old[x] for x in ORDERS)
    errors = sum(simulated[x] != (shadow.special(x) <= LIMIT) for x in ORDERS)
    report = dict(questions=asked, switched=changes, retained=len(ORDERS)-changes, errors=errors,
                  checked_per_format={str(t): len(ORDERS) for t in (14, 15, 16)}, invalid=4,
                  active="N0", scope="synthetic-demo")
    destination.mkdir(parents=True, exist_ok=False)
    (destination/"deadline.aim").write_text(code, encoding="utf-8", newline="\n")
    for suffix, raw in zip(("safetensors", "onnx"), pair, strict=True):
        (destination/f"deadline.{suffix}").write_bytes(raw)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Nowy katalog na trzy pliki demonstracji")
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.out), ensure_ascii=False, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
