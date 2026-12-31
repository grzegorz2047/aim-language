"""AIM 13.0. Ile etykiet wymaga obserwacja jednej decyzji? Wyłącznie symulacja."""
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))

from aim_lang.learn.diff import compare
from aim_lang.learn.generations import Project
from aim_lang.learn.generations_model import ORDERS, compile_pair, execute, models, simulator, source

DEADLINE = 15
EXCEPTION = (0, 4, 3)


def forecasts():
    """Prywatny profil bez panelu 342 pomiarów. Kandydat pozostaje kopią."""
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        folder = Path(tmp)/"test"
        p = Project.create(folder)
        proposal = p.propose((0, 3, 0, 9), confirm=True)
        review = p.compare(proposal["id"], confirm=True)
        if review["eligible"] or review["receipt"] or Project(folder).status()["active"] != "N0":
            raise ValueError("Zmieniła się reguła aktywacji AIM 13.")
        pairs = [compile_pair(source(proposal[key])) for key in ("before", "candidate")]
        outputs = [execute(models(pair), ORDERS, 1)[:, 0].tolist() for pair in pairs]
        delta = compare(*pairs, domain="order", deadline=DEADLINE)
        if not delta["complete"] or delta["changed_decisions"] != review["diff"]["changed_decisions"]:
            raise ValueError("Niepełne lub rozbieżne porównanie.")
    return [dict(zip(ORDERS, (v <= DEADLINE for v in column), strict=True)) for column in outputs]


def dominates(y, x):
    return all(a >= b for a, b in zip(y, x, strict=True))


def observe(old, new, measure, *, monotone, budget):
    """Polityka widzi odpowiedź tylko na zadane pytanie. Nie dostaje tablicy prawdy."""
    if type(budget) is not int or budget < 0:
        raise ValueError("Budżet wymaga nieujemnej liczby całkowitej.")
    pending = {x for x in ORDERS if old[x] != new[x]}
    if any(new[x] for x in pending):
        raise ValueError("Ta próba bada wyłącznie przejścia TAK → NIE.")
    questions, approved = [], set()
    while pending and len(questions) < budget:
        def covers(x):
            return {y for y in pending if dominates(y, x)}

        x = min(pending, key=lambda x: (-len(covers(x)), sum(x), x))
        answer = measure(x)
        if answer is not None and (type(answer) is not int or answer <= 0):
            raise ValueError("Potrzebny jest pomiar w pełnych minutach.")
        supported = set()
        if answer is not None and answer > DEADLINE:
            supported = covers(x) if monotone else {x}
            approved.update(supported)
        pending.difference_update(supported | {x})
        questions.append(dict(order=x, minutes=answer, supported=sorted(supported)))
    return questions, {x: new[x] if x in approved else old[x] for x in ORDERS}


def evaluate(old, new, measure, *, monotone, budget):
    questions, result = observe(old, new, measure, monotone=monotone, budget=budget)
    # Prawda spoza próby służy wyłącznie do retrospektywnego audytu.
    actual = {x: measure(x) <= DEADLINE for x in ORDERS}
    affected = {x for x in ORDERS if old[x] != new[x]}
    asked = {q["order"] for q in questions}
    approved = {x for x in affected if result[x] == new[x]}
    wrong = {x for x in ORDERS if result[x] != actual[x]}
    return dict(questions=len(questions), answers_for_candidate=len(asked & approved),
                switched=len(approved), repaired=len(approved - wrong),
                regressions=sorted(approved & wrong), retained=len(affected - approved),
                errors=len(wrong), errors_unasked=len(wrong - asked), log=questions)


def scenario(old, new, measure):
    truth = {x: measure(x) <= DEADLINE for x in ORDERS}
    changed = {x for x in ORDERS if old[x] != new[x]}

    def audit(group):
        return dict(size=len(group), n0_errors=sum(old[x] != truth[x] for x in group),
                    n1_errors=sum(new[x] != truth[x] for x in group),
                    n1_false_yes=sum(new[x] and not truth[x] for x in group),
                    n1_false_no=sum(not new[x] and truth[x] for x in group))

    return dict(all=audit(ORDERS), changed=audit(changed), unchanged=audit(set(ORDERS)-changed),
                strategies={f"{key}_{limit}": evaluate(old, new, measure, monotone=rule, budget=limit)
                            for key, rule in (("direct", False), ("monotone", True))
                            for limit in (5, len(changed))})


def special(order):
    """Wyjątek poza założeniami: gotowy zestaw siedmiu sztuk."""
    return 14 if order == EXCEPTION else simulator(order)


def report():
    old, new = forecasts()
    return dict(deadline=DEADLINE, active="N0", regular=scenario(old, new, simulator),
                exception=scenario(old, new, special))


if __name__ == "__main__":
    result = report()
    if "--details" not in sys.argv:
        for name in ("regular", "exception"):
            for row in result[name]["strategies"].values():
                row.pop("log")
    print(json.dumps(result, indent=2))
