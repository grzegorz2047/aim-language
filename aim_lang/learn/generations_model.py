"""Ograniczona deklaracja generation packing. Modele mają wyłącznie porty tensorowe."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product
import re

import numpy as np

from aim_lang.records.extensions import compile_pair
from aim_lang.frames.program import FrameProgram

DEFAULT = """generation packing {
    base [2, 2, 2]
    target packing.minutes[3] in 1..10
    update step
    verifier order
    compare all Order
    budget rounds 3, examples 64, delta_bytes 65536
    activate confirm
}
"""
FIELDS = "a: u8, b: u8, c: u8"
COUNTS = """let a = job.a % 7
    let b = job.b % 7
    let c = job.c % 7
    let count = a + b + c
    let full = a > 0 && b > 0 && c > 0
    let valid = job.a <= 6 && job.b <= 6 && job.c <= 6 && count > 0"""
VARIABLES = COUNTS + """
    let u = job.u % 10
    let v = job.v % 10
    let w = job.w % 10
    let d = job.d % 4
    let minutes = u * a + v * b + w * c
    let legal = valid && job.u >= 1 && job.u <= 9 && job.v >= 1 && job.v <= 9 &&
        job.w >= 1 && job.w <= 9 && job.d <= 3"""
TRIAL = """record Trial { """ + FIELDS + """, u:u8, v:u8, w:u8, d:u8 }
frame job: Trial output 1 {
    """ + VARIABLES + """
    if legal {
        if full { emit minutes + d } else { emit minutes }
    }
}
"""


def _step():
    """Ten sam graf szacuje czas i wystawia propozycję, gdy otrzyma pomiar."""
    def branch(has_all):
        eta = "minutes + d" if has_all else "minutes"
        steps = []
        for x, p in zip("abc", "uvw"):
            steps.append(f"""if {x} > 0 && inc && {p} < 9 {{ emit {p} + 1 }}
                else {{ if {x} > 0 && dec && {p} > 1 {{ emit ({p} + 255) % 256 }} else {{ emit {p} }} }}""")
        return f"""let eta = {eta}
            let inc = 2 * job.observed > 2 * eta + count
            let dec = 2 * job.observed + count < 2 * eta
            emit eta
            if job.extend == 1 {{
                emit u emit v emit w
                emit (job.observed + 256 - minutes) % 256
            }} else {{
                {' '.join(steps)}
                emit d
            }}"""
    return """record Update { """ + FIELDS + """, u:u8, v:u8, w:u8, d:u8, observed:u8, extend:u8 }
frame job: Update output 5 {
    """ + VARIABLES + """
    if legal && job.observed >= count && job.observed <= count * 9 + 3 &&
       (job.extend == 0 || (job.extend == 1 && full && d == 0 &&
         job.observed > minutes && job.observed <= minutes + 3)) {
        if full { """ + branch(True) + """ } else { """ + branch(False) + """ }
    }
}
"""


STEP = _step()
VERIFIER = """record Check { old:u8, new:u8, truth:u8, deadline:u8 }
frame r: Check output 4 {
    if r.old > r.truth { emit (r.old + 256 - r.truth) % 256 } else { emit (r.truth + 256 - r.old) % 256 }
    if r.new > r.truth { emit (r.new + 256 - r.truth) % 256 } else { emit (r.truth + 256 - r.new) % 256 }
    if r.old > r.deadline && r.new <= r.deadline && r.truth > r.deadline { emit 1 } else { emit 0 }
    if r.old <= r.deadline && r.new > r.deadline && r.truth <= r.deadline { emit 1 } else { emit 0 }
}
"""
ORDERS = tuple(row for row in product(range(7), repeat=3) if any(row))
INDEX = {row: i for i, row in enumerate(ORDERS)}
HYPOTHESES = np.array(list(product(range(1, 10), range(1, 10), range(1, 10), range(4))), np.uint8)
TRAIN = {(1, 3, 0), (0, 3, 0), (0, 0, 2), (0, 0, 5)}
CONTROLS = tuple(row for row in ORDERS if max(row) <= 3 and row not in TRAIN)


@dataclass(frozen=True)
class Declaration:
    base: tuple
    rounds: int
    examples: int
    delta_bytes: int


def parse(source):
    """Jeden zamknięty profil. Nie ma ładowania kodu, weryfikatora ani ścieżki z danych."""
    if not isinstance(source, str) or len(source) > 4096:
        raise ValueError("Deklaracja generation wymaga do 4096 znaków.")
    tokens = re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*|[0-9]+|\.\.|\S", re.sub(r"#[^\n]*", "", source))
    template = ("generation packing { base [ ? , ? , ? ] target packing . minutes [ 3 ] in 1 .. 10 "
                "update step verifier order compare all Order budget rounds ? , examples ? , "
                "delta_bytes ? activate confirm }").split()
    if len(tokens) != len(template) or any(t != want if want != "?" else not re.fullmatch(r"[1-9][0-9]{0,6}", t)
                                           for t, want in zip(tokens, template)):
        raise ValueError("Oczekiwano deklaracji generation packing z update step, verifier order i activate confirm.")
    u, v, w, rounds, examples, size = (int(t) for t, want in zip(tokens, template) if want == "?")
    if max(u, v, w) > 9 or rounds > 16 or examples > 64 or size > 65536:
        raise ValueError("Przekroczono limity generation: 1–9 min, 16 rund, 64 pomiary, 65536 bajtów.")
    return Declaration((u, v, w, 0), rounds, examples, size)


def validate_weights(weights):
    if (not isinstance(weights, (tuple, list)) or len(weights) != 4
            or any(type(w) is not int or not 1 <= w <= 9 for w in weights[:3])
            or type(weights[3]) is not int or not 0 <= weights[3] <= 3):
        raise ValueError("Oczekiwano trzech czasów 1–9 i dodatku 0–3.")
    return tuple(weights)


def source(weights):
    u, v, w, d = validate_weights(weights)
    return """record Order { """ + FIELDS + """ }
frame job: Order output 1 {
    """ + COUNTS + f"""
    let minutes = {u} * a + {v} * b + {w} * c
    if valid {{
        if full {{ emit minutes + {d} }} else {{ emit minutes }}
    }}
}}
"""


RULES = sha256((STEP + VERIFIER + TRIAL + source((2, 2, 2, 0)) +
                "generation.packing/1;strict;no-regression;deadline=15").encode()).hexdigest()


@lru_cache(maxsize=3)
def _constant(code):
    return compile_pair(code)


def trial_pair():
    return _constant(TRIAL)


def models(pair):
    return tuple(FrameProgram(raw, ext) for raw, ext in zip(pair, (".safetensors", ".onnx"), strict=True))


@lru_cache(maxsize=3)
def _fixed(code):
    return models(_constant(code))


def execute(programs, rows, width):
    """Oba formaty muszą zgodzić się co do wszystkich portów i zaakceptować każdy rekord."""
    data = np.asarray(rows, dtype=np.uint8)
    if not len(data):
        raise ValueError("Pusta próba.")
    limit = min(p.limit for p in programs)
    outputs = []
    for pos in range(0, len(data), limit):
        a, b = [m.run(data[pos:pos+limit]) for m in programs]
        if len(a) != 3 or len(b) != 3 or any(
                x.dtype != y.dtype or not np.array_equal(x, y) for x, y in zip(a, b)):
            raise ValueError("Niezgodne porty SafeTensors i ONNX.")
        if np.any(a[2]) or np.any(a[1] != width):
            raise ValueError("Program odrzucił dane. Sprawdź dziedzinę lub warunek rozszerzenia.")
        outputs.append(a[0])
    return np.concatenate(outputs)


def observation(values):
    if (not isinstance(values, (tuple, list)) or len(values) != 4 or
            any(type(x) is not int for x in values) or tuple(values[:3]) not in INDEX):
        raise ValueError("Podaj liczbę paczek każdego typu 0–6, co najmniej jedną, oraz całkowity czas.")
    order = tuple(values[:3])
    if not sum(order) <= values[3] <= sum(order)*9 + 3*int(all(order)):
        raise ValueError("Czas pomiaru jest poza dopuszczalnym zakresem.")
    return order, values[3]


def step(weights, event, *, extend=False):
    """Host sprawdza typ, krok i maskę. Nowe współczynniki wyznacza wyłącznie graf."""
    before = validate_weights(weights)
    order, observed = observation(event)
    row = (*order, *before, observed, int(extend))
    eta, *next_values = execute(_fixed(STEP), [row], 5)[0].tolist()
    after = validate_weights(next_values)
    if extend:
        valid = all(order) and before[:3] == after[:3] and before[3] == 0 < after[3]
    else:
        valid = before[3] == after[3] and all(abs(x-y) <= int(n > 0)
                                               for x, y, n in zip(before, after, order))
    if not valid:
        raise ValueError("Aktualizacja przekroczyła dozwolony krok lub maskę.")
    return eta, after


def simulator(order):
    """Odrębna prawda tylko w jawnie wybranej symulacji."""
    a, b, c = order
    return 2*a + 3*b + 4*c + int(bool(a and b and c))


def verify(before, after, checks, deadline=15):
    """Oddzielny program AIM porównuje skutki. Python sprawdza niezależnie każdy werdykt."""
    observations = [observation(row) for row in checks]
    ids = [INDEX[x] for x, y in observations]
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("Kontrole muszą być niepuste i różne.")
    x = np.asarray(before, dtype=int)[ids]
    y = np.asarray(after, dtype=int)[ids]
    truth = np.array([t for _, t in observations])
    data = np.column_stack((x, y, truth, np.full(len(ids), deadline)))
    output = execute(_fixed(VERIFIER), data, 4)
    predicted = np.column_stack((abs(x-truth), abs(y-truth),
                                 (x > deadline) & (y <= deadline) & (truth > deadline),
                                 (x <= deadline) & (y > deadline) & (truth <= deadline)))
    if not np.array_equal(output, predicted):
        raise ValueError("Weryfikator i niezależna ocena skutków są rozbieżne.")
    previous, current, late, early = output.T
    harms = (current > previous) | (late != 0) | (early != 0)
    return dict(count=len(ids), before=int(previous.sum()), after=int(current.sum()),
                improved=int((current < previous).sum()), regressions=int((current > previous).sum()),
                new_false_yes=int(late.sum()), new_false_no=int(early.sum()),
                counterexamples=[dict(order=ORDERS[ids[i]], old=int(x[i]), new=int(y[i]),
                                      actual=int(truth[i])) for i in np.flatnonzero(harms)],
                passes=bool(current.sum() < previous.sum() and not harms.any()))
