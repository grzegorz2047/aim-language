"""Finite inbox rules. AIM reduces votes, the host keeps opt-in labels and review limits."""
import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
import json
import secrets

import numpy as np

from .extensions import compile_pair
from aim_lang.frames.program import FrameProgram

BOUNDS = (6, 12, 2, 2)
MESSAGES = tuple(product(*(range(n) for n in BOUNDS)))
_INDEX = {m: i for i, m in enumerate(MESSAGES)}
SOURCE = """record Inbox { votes: [u8; 32] }
frame q: Inbox output 2 {
    let a = agree(q.votes)
    emit a.state
    emit a.value
}
"""
WIDTH = 32
LIMIT = 576
ABSENT = 255
NO_RULE, ONE, MANY = 0, 1, 2


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} wymaga liczby całkowitej z zakresu {low}–{high}.")
    return value


def _message(data):
    if not isinstance(data, (tuple, list)) or len(data) != 4:
        raise ValueError("Podaj cztery wartości wiadomości. Brak danych nie oznacza zera.")
    for value, maximum, name in zip(data, BOUNDS, ("Nadawca", "Rozmiar", "Załącznik", "Weekend")):
        _integer(value, 0, maximum-1, name)
    return tuple(data)


@lru_cache(maxsize=1)
def _family():
    sender, size, attached, weekend = np.asarray(MESSAGES).T
    # -1 is the wildcard. The size interval has two inclusive bounds.
    rows = []
    for who, low in product(range(-1, 6), range(12)):
        for high in range(low, 12):
            matches = ((who < 0) | (sender == who)) & (low <= size) & (size <= high)
            for file, day in product((-1, 0, 1), repeat=2):
                rows.append(matches & ((file < 0) | (attached == file))
                            & ((day < 0) | (weekend == day)))
    table = np.ascontiguousarray(rows, dtype=np.uint8)
    table.flags.writeable = False
    return table


@lru_cache(maxsize=1)
def _models():
    return tuple(FrameProgram(raw, suffix) for suffix, raw in
                 zip((".safetensors", ".onnx"), compile_pair(SOURCE), strict=True))


def _aggregate(votes):
    """Reduce any number of binary voters. A conflicting group must retain both votes."""
    records = len(votes)
    while True:
        groups = max(1, (votes.shape[1]+WIDTH-1)//WIDTH)
        padded = np.full((records, groups*WIDTH), ABSENT, dtype=np.uint8)
        padded[:, :votes.shape[1]] = votes
        rows = padded.reshape(-1, WIDTH)
        outputs = []
        for graph in _models():
            chunks = []
            for start in range(0, len(rows), graph.limit):
                out, length, status = graph.run(rows[start:start+graph.limit])
                if np.any(length != 2) or np.any(status):
                    raise ValueError("Niepoprawny wynik programu agree.")
                chunks.append(out)
            outputs.append(np.concatenate(chunks))
        if not np.array_equal(*outputs):
            raise ValueError("Wyniki ONNX i SafeTensors są różne.")
        if groups == 1:
            return outputs[0]
        state, value = outputs[0].T
        votes = np.column_stack((np.where(state == MANY, 0, value),
                                 np.where(state == MANY, 1, ABSENT))).reshape(records, -1)


@dataclass(frozen=True)
class Lesson:
    id: int
    message: tuple
    label: int


@dataclass(frozen=True)
class Decision:
    message: tuple
    status: str
    value: int | None
    no: int
    yes: int
    audit: bool = False


class Agreement:
    """One local session. Only an explicit learn() operation creates a lesson."""

    def __init__(self, *, budget=0, audit_percent=10):
        self._left = _integer(budget, 0, 20, "Limit kontroli")
        self._rate = _integer(audit_percent, 0, 100, "Procent kontroli")
        self._lessons = []
        self._serial = 0
        self._active = np.ones(len(_family()), dtype=bool)

    @property
    def remaining(self):
        return int(self._active.sum())

    @property
    def budget(self):
        return self._left

    @property
    def lessons(self):
        return tuple(self._lessons)

    def _matching(self, lesson):
        return _family()[:, _INDEX[lesson.message]] == lesson.label

    def _replay(self):
        self._active[:] = True
        for lesson in self._lessons:
            self._active &= self._matching(lesson)

    def learn(self, message, label):
        """Add a confirmed example. Conflicts suspend decisions until a lesson is withdrawn."""
        row = _message(message)
        _integer(label, 0, 1, "Ocena")
        if self.remaining == 0:
            raise ValueError("Konflikt. Wycofaj sporną lekcję przed dalszą nauką.")
        for old in self._lessons:
            if old.message == row and old.label == label:
                return old.id
        if len(self._lessons) >= LIMIT:
            raise ValueError("Wyczerpano limit lekcji.")
        self._serial += 1
        lesson = Lesson(self._serial, row, label)
        self._lessons.append(lesson)
        self._active &= self._matching(lesson)
        return lesson.id

    def forget(self, lesson_id):
        """Rebuild exclusively from surviving examples. No undo stack of deleted data."""
        if type(lesson_id) is not int or not any(r.id == lesson_id for r in self._lessons):
            raise ValueError("Nie znaleziono takiej lekcji.")
        self._lessons = [r for r in self._lessons if r.id != lesson_id]
        self._replay()

    def undo(self):
        if not self._lessons:
            raise ValueError("Brak lekcji do cofnięcia.")
        self.forget(self._lessons[-1].id)

    def conflict(self):
        """Return one irreducible set of conflicting labels, not necessarily the shortest."""
        if self.remaining:
            return ()
        # Represent a whole family as bits only for finding contradictory evidence.
        # The actual votes are always processed by both AIM graphs.
        masks = {r.id: int.from_bytes(np.packbits(self._matching(r)), "little")
                 for r in self._lessons}
        for eid in list(masks):
            possible = -1
            for other, mask in masks.items():
                if eid != other:
                    possible &= mask
            if possible == 0:
                del masks[eid]
        return tuple(r for r in self._lessons if r.id in masks)

    def _read(self, messages):
        ids = [_INDEX[m] for m in messages]
        votes = _family()[np.ix_(self._active, ids)].T
        answers = _aggregate(votes)
        result = []
        for m, (state, value), count in zip(messages, answers, votes.sum(axis=1), strict=True):
            yes = int(count)
            no = votes.shape[1] - yes
            # The host verifies the graph by counting both kinds of vote independently.
            expected = int(yes > 0) + int(no > 0)
            if state != expected or value != (int(yes > 0) if expected == ONE else ABSENT):
                raise ValueError("Stan agree jest niezgodny z liczbą głosów.")
            result.append(Decision(m, ("CONFLICT", "AGREE", "ASK")[state],
                                   int(value) if state == ONE else None, no, yes))
        return result

    def ask(self, message):
        """Ask for an optional audit only for unanimous decisions, within the explicit budget."""
        decision, = self._read([_message(message)])
        if (decision.status == "AGREE" and self._left and self._rate
                and secrets.randbelow(100) < self._rate):
            self._left -= 1
            return Decision(decision.message, "AUDIT", None, decision.no, decision.yes, True)
        return decision

    def inspect(self):
        """Check all 288 states without consuming the interactive audit budget."""
        return tuple(self._read(MESSAGES))

    def report(self, *, include_all=False):
        rows = self.inspect()
        counts = {name: sum(r.status == name for r in rows) for name in ("AGREE", "ASK", "CONFLICT")}
        # Most even split, ties settled by the order of message tuples.
        question = max((r for r in rows if r.status == "ASK"),
                       key=lambda r: min(r.no, r.yes), default=None)
        result = dict(remaining=self.remaining, lessons=[asdict(r) for r in self.lessons],
                      conflict=[r.id for r in self.conflict()], counts=counts,
                      budget=self.budget, audit_percent=self._rate,
                      next=question.message if question else None)
        if include_all:
            result["rows"] = [asdict(r) for r in rows]
        return result


class _Step(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        steps = getattr(namespace, "steps", None)
        if steps is None:
            steps = namespace.steps = []
        if len(steps) >= 1024:
            raise argparse.ArgumentError(self, "Dozwolone są najwyżej 1024 kroki.")
        steps.append((self.dest, values))


def register(commands):
    p = commands.add_parser("agree", allow_abbrev=False,
                            help="Sprawdź reguły oznaczania wiadomości na 288 rekordach")
    p.add_argument("--learn", type=int, nargs=5, action=_Step,
                   metavar=("NADAWCA", "ROZMIAR", "PLIK", "WEEKEND", "OCENA"),
                   help="Dodaj potwierdzoną lekcję, ocena 0 lub 1")
    p.add_argument("--ask", type=int, nargs=4, action=_Step,
                   metavar=("NADAWCA", "ROZMIAR", "PLIK", "WEEKEND"), help="Zapytaj o jeden rekord")
    p.add_argument("--forget", type=int, action=_Step, metavar="ID", help="Wycofaj wybraną lekcję")
    p.add_argument("--undo", nargs=0, action=_Step, help="Wycofaj ostatnią aktywną lekcję")
    p.add_argument("--budget", type=int, default=0, help="Limit losowych kontroli 0–20")
    p.add_argument("--audit-percent", type=int, default=10, help="Szansa losowej kontroli 0–100")
    p.add_argument("--all", action="store_true", help="Pokaż 288 końcowych decyzji")
    p.add_argument("--json", action="store_true", help="Wynik do dalszego przetwarzania")
    return p


def command(args):
    trial = Agreement(budget=args.budget, audit_percent=args.audit_percent)
    log = []
    for kind, data in getattr(args, "steps", ()):
        if kind == "learn":
            entry = {"id": trial.learn(data[:4], data[4])}
        elif kind == "ask":
            entry = asdict(trial.ask(data))
        elif kind == "forget":
            trial.forget(data)
            entry = {"id": data}
        elif kind == "undo":
            before = trial.lessons
            trial.undo()
            entry = {"id": before[-1].id}
        log.append(dict(step=kind, remaining=trial.remaining, **entry))
    report = trial.report(include_all=args.all)
    if args.json:
        print(json.dumps(dict(log=log, **report), ensure_ascii=False))
        return 0
    for step in log:
        if step["step"] == "ask":
            _show(step)
        else:
            action = "Lekcja" if step["step"] == "learn" else "Wycofanie"
            print(f"{action} {step['id']} · pozostało reguł {step['remaining']}")
    counts = report["counts"]
    print(f"Reguły {trial.remaining} · zgodne {counts['AGREE']} · do wyjaśnienia {counts['ASK']} · "
          f"konflikt {counts['CONFLICT']} · pozostałe kontrole {trial.budget}")
    if report["conflict"]:
        print("Sprawdź lekcje o numerach", *report["conflict"])
    elif report["next"]:
        print("Proponowane następne pytanie", *report["next"])
    for row in report.get("rows", ()):
        _show(row)
    return 0


def _show(row):
    outcome = row["status"] + (f" {row['value']}" if row["value"] is not None else "")
    print(*row["message"], f"→ {outcome} · nie {row['no']} · tak {row['yes']}")
