"""Import znalezisk z pliku findings.json i dopasowanie ich do części sieci.

Plik to lista wpisów {"kind", "a", "b", "strength", "certainty", "pass"}. Pole pass mówi,
w którym przebiegu detektora wyszedł wpis (PASSES). Dodatkowe pole "note" jest pokazywane obok.
Wpisy z błędem odrzucamy pojedynczo i podajemy powód. Pozostałe działają.
"""

import json
import math
from pathlib import Path

from .model import Piece, parse_piece


KINDS = {
    "repeated_output": "zapisują to samo",
    "repeated_attention": "patrzą tak samo",
    "repeated_neuron": "powtórzony neuron",
    "copying": "kopiuje słowa",
    "matching": "dopasowuje takie same słowa",
    "connection": "połączenie: a zapisuje, b czyta",
    "shared_direction": "wspólny kierunek",
}
PASSES = {"any": "zwykły przebieg", "own": "przebieg po odjęciu wspólnych kierunków"}
SINGLE = {"copying", "matching"}  # Znalezisko o jednej części. Pole b może być puste.


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"pole {name} musi być liczbą, a jest {value!r}")
    return float(value)


def _entry(row, cfg):
    if not isinstance(row, dict):
        raise ValueError("wpis nie jest obiektem")
    if missing := {"kind", "a", "strength", "certainty", "pass"} - row.keys():
        raise ValueError(f"brakuje pól: {', '.join(sorted(missing))}")
    kind, b = row["kind"], row.get("b")
    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError(f"nieznany rodzaj {kind!r}")
    if not isinstance(row["pass"], str) or row["pass"] not in PASSES:
        raise ValueError(f"pole pass musi mieć wartość any albo own, a jest {row['pass']!r}")
    if b in (None, "") and kind not in SINGLE:
        raise ValueError("brakuje drugiej części b")
    certainty = row["certainty"]
    return {"kind": kind, "label": KINDS[kind], "a": str(parse_piece(row["a"], cfg)),
            "b": None if b in (None, "") else str(parse_piece(b, cfg)),
            "strength": _number(row["strength"], "strength"),
            "certainty": certainty if isinstance(certainty, str) else _number(certainty, "certainty"),
            "pass": row["pass"], "pass_text": PASSES[row["pass"]], "note": str(row.get("note", ""))[:200]}


def related(piece, cfg):
    """Nazwy, pod którymi znalezisko może dotyczyć tej części."""
    names, l, i = {str(piece)}, piece.layer, piece.index
    if piece.kind == "H":
        g = i * cfg.groups // cfg.heads
        names |= {str(Piece(k, l, n)) for k, n in (("Q", i), ("O", i), ("K", g), ("V", g))}
    elif piece.kind in ("Q", "O"):
        names.add(str(Piece("H", l, i)))
    elif piece.kind == "MLP":
        names |= {str(Piece(k, l)) for k in ("gate", "up", "down")}
    elif piece.kind in ("gate", "up", "down"):
        names.add(str(Piece("MLP", l)))
    return names


class Findings:
    def __init__(self, rows=(), rejected=(), source=None):
        self.rows, self.rejected, self.source = list(rows), list(rejected), source

    @classmethod
    def parse(cls, text, cfg, source=None):
        try:
            data = json.loads(text)
        except ValueError as err:
            raise ValueError(f"Plik znalezisk nie jest poprawnym JSON: {err}.") from None
        if not isinstance(data, list):
            raise ValueError("Plik znalezisk musi zawierać listę wpisów.")
        rows, rejected = [], []
        for n, row in enumerate(data):
            try:
                rows.append({"id": n, **_entry(row, cfg)})
            except ValueError as err:
                rejected.append({"id": n, "reason": str(err)})
        rows.sort(key=lambda r: -abs(r["strength"]))
        return cls(rows, rejected, source)

    @classmethod
    def read(cls, path, cfg):
        path = Path(path)
        return cls.parse(path.read_text("utf-8"), cfg, path.name)

    def about(self, piece, cfg):
        piece = parse_piece(piece, cfg) if isinstance(piece, str) else piece
        names = related(piece, cfg)
        return [r for r in self.rows if r["a"] in names or r["b"] in names]
