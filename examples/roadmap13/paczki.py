"""AIM 11.0.1 probe. A frame returns its estimate and proposed next coefficients.
The host owns the event list, fixed checks, compiler, persistence and activation.
Run: python examples/roadmap13/paczki.py [--out dist/paczki]
"""
import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aim_lang.records.extensions import Artifact, compile_pair

BASE = (2, 2, 2)
# Three kinds of packages. Counts, measured minutes. Only synthetic measurements.
EVENTS = ((1, 3, 0, 11), (0, 3, 0, 9), (0, 0, 2, 8), (0, 0, 5, 20))
TRAIN = {row[:3] for row in EVENTS}
ORDERS = [x for x in product(range(7), repeat=3) if any(x) and x not in TRAIN]
CONTROL = [x for x in ORDERS if max(x) <= 3]
TEST = [x for x in ORDERS if max(x) > 3]


def measured(order):
    """External simulator. It never writes weights or reads proposed times."""
    a, b, c = order
    return 2*a + 3*b + 4*c + int(bool(a and b and c))


def source(weights):
    if len(weights) != 3 or not all(type(w) is int and 1 <= w <= 9 for w in weights):
        raise ValueError("Oczekiwano trzech całkowitych czasów od 1 do 9.")
    terms = " + ".join(f"{w} * {x}" for w, x in zip(weights, "abc"))
    steps = []
    for x, w in zip("abc", weights):
        steps.append(f"""        if {x} > 0 && inc {{ emit {min(w + 1, 9)} }} else {{
            if {x} > 0 && dec {{ emit {max(w - 1, 1)} }} else {{ emit {w} }}
        }}""")
    return """record Order { a: u8, b: u8, c: u8, observed: u8, learn: u8 }
frame job: Order output 4 {
    let a = job.a % 7
    let b = job.b % 7
    let c = job.c % 7
    let count = a + b + c
    let eta = """ + terms + """
    let valid = job.a <= 6 && job.b <= 6 && job.c <= 6 && count > 0 && job.learn <= 1 &&
        ((job.learn == 0 && job.observed == 0) ||
         (job.learn == 1 && job.observed >= count && job.observed <= count * 9))
    let inc = job.learn == 1 && 2 * job.observed > 2 * eta + count
    let dec = job.learn == 1 && 2 * job.observed + count < 2 * eta
    if valid {
        emit eta
""" + "\n".join(steps) + """
    }
}
"""


@dataclass
class Program:
    weights: tuple
    code: str
    pair: tuple
    models: tuple

    @classmethod
    def build(cls, weights):
        code = source(weights)
        pair = compile_pair(code, Path(__file__).resolve().parent)
        models = tuple(Artifact(raw, ext) for raw, ext in zip(pair, (".safetensors", ".onnx")))
        return cls(weights, code, pair, models)

    def evaluate(self, rows):
        if not rows or any(len(row) != 5 or any(type(x) is not int or not 0 <= x <= 255
                                               for x in row) for row in rows):
            raise ValueError("Podaj pięć bajtów w każdym wierszu.")
        data = np.asarray(rows, dtype=np.uint8)
        first, second = [m.run(data) for m in self.models]
        if len(first) != 3 or len(second) != 3 or any(
                not np.array_equal(a, b) for a, b in zip(first, second)):
            raise ValueError("Niezgodne formaty wag.")
        output, length, status = first
        if np.any(length != 4) or np.any(status):
            raise ValueError("Model odrzucił zamówienie lub pomiar.")
        return output.tolist()

    def predict(self, orders):
        rows = self.evaluate([(*order, 0, 0) for order in orders])
        if any(tuple(row[1:]) != self.weights for row in rows):
            raise ValueError("Zmiana parametrów podczas odczytu.")
        return [r[0] for r in rows]

    def propose(self, event):
        row, = self.evaluate([(*event, 1)])
        next_weights = tuple(row[1:])
        if any(abs(old-new) > 1 or (not x and old != new)
               for old, new, x in zip(self.weights, next_weights, event[:3])):
            raise ValueError("Zmiana poza dozwolonym zakresem.")
        return Program.build(next_weights)


def errors(predictions, orders):
    return [abs(p - measured(x)) for p, x in zip(predictions, orders, strict=True)]


def check_candidate(active, candidate, deadline=15):
    old = active.predict(CONTROL)
    new = candidate.predict(CONTROL)
    before, after = errors(old, CONTROL), errors(new, CONTROL)
    regressions = sum(a < b for a, b in zip(before, after))
    broken = [x for x, a, b in zip(CONTROL, old, new, strict=True)
              if b <= deadline < measured(x) and a > deadline]
    return dict(parent=active.weights, proposal=candidate.weights,
                error_before=sum(before), error_after=sum(after),
                regressions=regressions, new_false_promises=broken,
                applied=sum(after) < sum(before) and not regressions and not broken)


def replay(omit=()):
    """Controlled simulation only. The test panel is never consulted here."""
    active = Program.build(BASE)
    versions, history = [active], []
    for i, event in enumerate(EVENTS, 1):
        if i in omit:
            continue
        candidate = active.propose(event)
        verdict = check_candidate(active, candidate)
        history.append(dict(event=i, **verdict))
        if verdict["applied"]:
            active = candidate
            versions.append(active)
    return versions, history


def compare(base, candidate, deadline=15):
    """Describe every resulting decision change over this *finite* domain."""
    domain = [row for row in product(range(7), repeat=3) if any(row)]
    initial, final = base.predict(domain), candidate.predict(domain)
    changes, misses = [], []
    for order, old, new in zip(domain, initial, final, strict=True):
        if (old <= deadline) != (new <= deadline):
            changes.append(dict(order=order, before=old, after=new))
        if new <= deadline < measured(order):
            misses.append(order)
    return dict(domain=len(domain), deadline=deadline,
                changed_times=sum(a != b for a, b in zip(initial, final)),
                changed_decisions=len(changes), changes=changes, still_late=misses)


def report(out=None):
    versions, history = replay()
    # Independent, cheaper estimator from the first pure measurement of each type.
    simple = list(BASE)
    seen = set()
    for a, b, c, minutes in EVENTS:
        counts = (a, b, c)
        if counts.count(0) == 2:
            index = counts.index(max(counts))
            if index not in seen:
                simple[index] = round(minutes / counts[index])
                seen.add(index)
    results = {f"N{i}": version.predict(TEST) for i, version in enumerate(versions)}
    results["simple"] = [sum(k*w for k, w in zip(x, simple)) for x in TEST]
    scores = {}
    for key, predictions in results.items():
        diff = errors(predictions, TEST)
        scores[key] = dict(exact=diff.count(0), mean_abs_minutes=round(sum(diff)/len(TEST), 3),
                           max_abs_minutes=max(diff))
    alternate = Program.build((2, 4, 5))
    boundary = check_candidate(alternate, alternate.propose((0, 1, 1, 7)))
    data = dict(deadline_counterexample=boundary, training=len(EVENTS), control=len(CONTROL), test=len(TEST),
                history=history, test_results=scores, simple_weights=simple,
                comparison=compare(versions[0], versions[-1]))
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        for i, version in enumerate(versions):
            (out/f"N{i}.aim").write_text(version.code, encoding="utf-8", newline="\n")
            for ext, raw in zip(("safetensors", "onnx"), version.pair):
                (out/f"N{i}.{ext}").write_bytes(raw)
        (out/"report.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Nowy katalog na pliki .aim, obydwa modele i raport")
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.out), indent=2))
    except FileExistsError:
        parser.error("Wybierz nową nazwę katalogu.")
