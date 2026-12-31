"""Czy zdążę w 15 minut? Próba agree według pomysłu i symulacji Claude'a."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aim_lang.records.extensions import compile_pair
from examples.roadmap13.paczki import EVENTS, measured
from aim_lang.frames.program import FrameProgram

LIMIT = 15
ORDERS = tuple(x for x in product(range(7), repeat=3) if any(x))
INDEX = {x: i for i, x in enumerate(ORDERS)}
X = np.array([(*x, int(all(x))) for x in ORDERS], np.int16)
H = np.array(list(product(range(1, 10), range(1, 10), range(1, 10), range(4))), np.uint8)

SOURCE = """record Trial { a:u8, b:u8, c:u8, u:u8, v:u8, w:u8, d:u8 }
frame job: Trial output 1 {
    let a = job.a % 7
    let b = job.b % 7
    let c = job.c % 7
    let minutes = a * (job.u % 10) + b * (job.v % 10) + c * (job.w % 10)
    if job.a <= 6 && job.b <= 6 && job.c <= 6 && a + b + c > 0 &&
       job.u >= 1 && job.u <= 9 && job.v >= 1 && job.v <= 9 &&
       job.w >= 1 && job.w <= 9 && job.d <= 3 {
        if a > 0 && b > 0 && c > 0 { emit minutes + (job.d % 4) }
        else { emit minutes }
    }
}
"""


def table():
    """AIM oblicza każdą parę (zamówienie, hipoteza) w dwóch formatach."""
    models = [FrameProgram(raw, suffix) for raw, suffix in
              zip(compile_pair(SOURCE), (".safetensors", ".onnx"), strict=True)]
    estimates = np.empty((len(H), len(X)), np.uint8)
    width = min(m.limit for m in models) // len(X)
    for start in range(0, len(H), width):
        h = H[start:start+width]
        rows = np.empty((len(h), len(X), 7), np.uint8)
        rows[:, :, :3] = X[:, :3]
        rows[:, :, 3:] = h[:, None, :]
        outputs = [m.run(rows.reshape(-1, 7)) for m in models]
        if any(not np.array_equal(a, b) for a, b in zip(*outputs, strict=True)):
            raise ValueError("ONNX i SafeTensors nie zgadzają się.")
        values, lengths, status = outputs[0]
        if np.any(lengths != 1) or np.any(status):
            raise ValueError("AIM odrzucił poprawne dane próby.")
        estimates[start:start+len(h)] = values.reshape(len(h), -1)
    if not np.array_equal(estimates, H @ X.T):
        raise ValueError("Wynik AIM nie odpowiada rodzinie hipotez.")
    return estimates


def agree(eta, events, *, tolerance=0, repeats=1):
    """Czasy całych serii. Jedna tolerancja dotyczy jednego odczytu zegara."""
    if type(repeats) is not int or not 1 <= repeats <= 16:
        raise ValueError("Seria musi obejmować od 1 do 16 identycznych zamówień.")
    if type(tolerance) is not int or not 0 <= tolerance <= 165:
        raise ValueError("Oczekiwano tolerancji 0–165 minut.")
    active = np.ones(len(eta), dtype=bool)
    for event in events:
        if (len(event) != 4 or any(type(i) is not int for i in event)
                or tuple(event[:3]) not in INDEX or not 1 <= event[3] <= 165 * repeats + tolerance):
            raise ValueError("Oczekiwano niepustego zamówienia 0–6 i dodatniego czasu serii.")
        # Odejmowanie na uint8 błędnie zawija ujemne odchylenia przy tolerancji.
        total = eta[:, INDEX[tuple(event[:3])]].astype(np.int32) * repeats
        active &= np.abs(total - event[3]) <= tolerance
    return eta[active]


def clock_trial(eta, truth):
    """Kontrolowane pomyłki i jedna seria przy stałym czasie każdej sztuki."""
    tolerance = 1
    exact = agree(eta, EVENTS)
    noisy = agree(eta, EVENTS, tolerance=tolerance)

    def single(matrix, reading):
        return agree(matrix, [(1, 1, 1, reading)], tolerance=tolerance)

    uncertain = single(exact, 10)
    spread = int(np.ptp(uncertain[:, INDEX[1, 1, 1]]))
    # Warunek ścisły. Dotknięcie przedziałów nadal dopuszcza obie skrajności.
    k = (2 * tolerance) // spread + 1
    cases = dict(all_noisy=noisy, read_9=single(noisy, 9), read_8=single(noisy, 8),
                 read_10=single(noisy, 10), last_noisy=uncertain)
    for observed in (19, 20, 21):
        cases[f"series_{observed}"] = agree(uncertain, [(1, 1, 1, observed)],
                                             tolerance=tolerance, repeats=k)
    return dict(tolerance=tolerance, repeats=k, next_when_all_noisy=choose(noisy),
                cases={name: dict(remaining=len(m), **score(m, truth))
                       for name, m in cases.items()})


def choose(remaining):
    """Największa rozpiętość prognoz, następnie najmniej sztuk i kolejność ABC."""
    if len(remaining) < 2:
        return None
    spread = np.ptp(remaining, axis=0)
    if not spread.max():
        return None
    return min((ORDERS[i] for i in np.flatnonzero(spread == spread.max())), key=lambda o: (sum(o), o))


def score(remaining, truth):
    if not len(remaining):
        yes = no = np.zeros(len(truth), bool)
    else:
        yes, no = remaining.max(0) <= LIMIT, remaining.min(0) > LIMIT
    return dict(yes=int(yes.sum()), no=int(no.sum()), unknown=int((~yes & ~no).sum()),
                false_yes=int((yes & (truth > LIMIT)).sum()),
                false_no=int((no & (truth <= LIMIT)).sum()), conflict=not len(remaining))


def random_checks(eta, truth, repeats=200, seed=13):
    """Te same 4 pomiary i 338 niewidzianych zamówień dla każdej metody w rundzie."""
    rng = np.random.default_rng(seed)
    scores = {name: [] for name in ("agree", "least_squares_3", "least_squares_4")}
    for _ in range(repeats):
        ids = rng.choice(len(X), size=4, replace=False)
        test = np.ones(len(X), bool)
        test[ids] = False
        events = [(*ORDERS[i], int(truth[i])) for i in ids]
        candidates = {"agree": agree(eta, events)}
        for n in (3, 4):
            w = np.linalg.lstsq(X[ids, :n], truth[ids], rcond=None)[0]
            candidates[f"least_squares_{n}"] = np.rint(np.round(X[:, :n] @ w, 8))[None, :]
        for name, result in candidates.items():
            scores[name].append(score(result[:, test], truth[test]))
    totals = {name: {k: sum(row[k] for row in rows) for k in ("false_yes", "false_no", "unknown")}
              for name, rows in scores.items()}
    return dict(seed=seed, repeats=repeats, trials=repeats*(len(X)-4), totals=totals)


def report(eta=None):
    if eta is None:
        eta = table()
    alive = agree(eta, EVENTS)
    order = choose(alive)
    predictions = alive[:, INDEX[order]]
    lo, hi = alive.min(0), alive.max(0)
    undecided = [dict(order=ORDERS[i], interval=[int(lo[i]), int(hi[i])])
                 for i in np.flatnonzero((lo <= LIMIT) & (hi > LIMIT))]
    # Dopiero po wyborze kolejnego pomiaru sięgamy do zewnętrznego symulatora.
    fifth = (*order, measured(order))
    truth = np.array([measured(o) for o in ORDERS])
    bad = (*order, fifth[-1] - 1)
    cases = dict(first=alive, fifth=agree(eta, (*EVENTS, fifth)),
                 missing_feature=agree(eta[H[:, 3] == 0], EVENTS),
                 wrong_label=agree(eta, (*EVENTS, bad)),
                 conflict=agree(eta, (*EVENTS, bad, fifth)))
    return dict(hypotheses=len(H), orders=len(X), measurements=EVENTS, undecided=undecided,
                next_order=order, interval=[int(predictions.min()), int(predictions.max())],
                observed=fifth[-1], wrong_observation=bad[-1],
                cases={k: dict(remaining=len(v), **score(v, truth)) for k, v in cases.items()},
                clock=clock_trial(eta, truth), random=random_checks(eta, truth))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
