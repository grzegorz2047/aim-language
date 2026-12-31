"""Shared four-slot policy for checked facts. All ties are visible on the wire."""
from functools import lru_cache

import numpy as np

from aim_lang.records.extensions import compile_pair
from aim_lang.frames.program import FrameProgram

# Host filters dates and explicit revisions before counting slots. Start dates
# are ordinal-compressed (1..4) for this row only. A shared value index means
# byte-for-byte identical canonical values. 0 is padding, 1 a withdrawal.
PROGRAM = """# Kolejność pól w każdym z czterech miejsc: ranga, początek, wyjątek, wartość.
record Fakty {
    brakuje: u8 in 0..=1,
    r1: u8 in 0..=127, d1: u8 in 0..=4, e1: u8 in 0..=1, v1: u8 in 0..=5,
    r2: u8 in 0..=127, d2: u8 in 0..=4, e2: u8 in 0..=1, v2: u8 in 0..=5,
    r3: u8 in 0..=127, d3: u8 in 0..=4, e3: u8 in 0..=1, v3: u8 in 0..=5,
    r4: u8 in 0..=127, d4: u8 in 0..=4, e4: u8 in 0..=1, v4: u8 in 0..=5
}

immutable fn priorytet(r: u8, d: u8, e: u8, v: u8, brak: u8) -> u16 {
    return if v == 0 { 0 } else { r * 16 + d * 2 + (if brak == 0 { e } else { 0 }) + 1 }
}

immutable fn zwyciezca(k: u16, najlepszy: u16) -> u8 {
    return if k > 0 && k == najlepszy { 1 } else { 0 }
}

frame p: Fakty output 2 {
    let a = priorytet(p.r1, p.d1, p.e1, p.v1, p.brakuje)
    let b = priorytet(p.r2, p.d2, p.e2, p.v2, p.brakuje)
    let c = priorytet(p.r3, p.d3, p.e3, p.v3, p.brakuje)
    let d = priorytet(p.r4, p.d4, p.e4, p.v4, p.brakuje)
    let najlepszy = max(max(a, b), max(c, d))
    let w = zwyciezca(a, najlepszy)
    let x = zwyciezca(b, najlepszy)
    let y = zwyciezca(c, najlepszy)
    let z = zwyciezca(d, najlepszy)
    let maska = w + x * 2 + y * 4 + z * 8
    let wybor = max(max(w * p.v1, x * p.v2), max(y * p.v3, z * p.v4))
    let wyjatek = w * p.e1 + x * p.e2 + y * p.e3 + z * p.e4
    if maska == 0 { emit 0 }
    else if p.brakuje == 1 && wyjatek != 0 { emit 2 }
    else if (w == 1 && p.v1 != wybor) || (x == 1 && p.v2 != wybor) || (y == 1 && p.v3 != wybor) || (z == 1 && p.v4 != wybor) { emit 3 }
    else if wybor == 1 { emit 4 }
    else { emit 1 }
    emit maska
}
"""


@lru_cache(maxsize=1)
def policy_pair():
    return compile_pair(PROGRAM)


@lru_cache(maxsize=1)
def _programs():
    return tuple(FrameProgram(blob, ext)
                 for blob, ext in zip(policy_pair(), (".safetensors", ".onnx")))


def policy_row(candidates, missing):
    """Prepare a fresh row for a single question. Never reuse value codes."""
    if len(candidates) > 4:
        raise ValueError("Przekroczono limit czterech twierdzeń.")
    starts = sorted({item["start"] for item in candidates})
    values = {"!cancel": 1}
    row = [int(missing)]
    for item in candidates:
        value = values.setdefault(item["value"], len(values) + 1)
        row.extend((item["rank"], starts.index(item["start"]) + 1,
                    int(item["condition"] != "*"), value))
    return row + [0] * (17 - len(row))


def decide(candidates, missing):
    """Run both representations. Refuse an inconsistent decision."""
    row = np.array([policy_row(candidates, missing)], dtype=np.uint8)
    results = []
    for program in _programs():
        out, count, status = program.run(row)
        if status[0] or count[0] != 2:
            raise ValueError("Niepoprawna ramka programu wyboru źródeł.")
        results.append(tuple(map(int, out[0, :2])))
    if results[0] != results[1]:
        raise ValueError("Niezgodne wyniki modeli SafeTensors i ONNX.")
    code, mask = results[0]
    return code, mask, [c for i, c in enumerate(candidates) if mask & (1 << i)]
