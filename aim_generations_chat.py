"""Wybór pomiaru dla pakowania. Hipotezy liczy AIM, zakresy i pytania wyznacza host."""
from functools import lru_cache
import re

import numpy as np

from aim_lang.chat.model import key
from aim_generations_model import (HYPOTHESES, INDEX, ORDERS, execute, models, observation, trial_pair)


@lru_cache(maxsize=1)
def _table():
    """Wyłącznie stała tablica publicznej rodziny. Bez historii użytkownika."""
    programs = models(trial_pair())
    result = np.empty((len(HYPOTHESES), len(ORDERS)), np.int16)
    for start in range(0, len(result), 64):
        h = HYPOTHESES[start:start+64]
        data = np.empty((len(h), len(ORDERS), 7), np.uint8)
        data[:, :, :3] = ORDERS
        data[:, :, 3:] = h[:, None, :]
        times = execute(programs, data.reshape(-1, 7), 1)
        result[start:start+len(h)] = times.reshape(len(h), -1)
    result.flags.writeable = False
    return result


def _check(number, low, high, name):
    if type(number) is not int or not low <= number <= high:
        raise ValueError(f"{name} wymaga liczby całkowitej {low}–{high}.")


def _index(order):
    if (not isinstance(order, (tuple, list)) or not all(type(x) is int for x in order)
            or tuple(order) not in INDEX):
        raise ValueError("Podaj liczbę sztuk A, B i C od 0 do 6, co najmniej jedną łącznie.")
    return INDEX[tuple(order)]


def _validate(tolerance, scope, repeats, unit):
    _check(tolerance, 0, 165, "Tolerancja")
    _check(repeats, 1, 16, "Liczba powtórzeń")
    if scope not in ("clock", "process", "unknown") or unit != "min":
        raise ValueError("Wymagam minut (min) i przyczyny clock, process albo unknown.")


def _filter(events, tolerance, scope, unit):
    table = _table()
    alive = np.ones(len(table), bool)
    unknown = scope == "unknown"
    for measurement in events:
        row = measurement if isinstance(measurement, dict) else {"event": measurement}
        event = row.get("event")
        error, cause = row.get("tolerance", tolerance), row.get("scope", scope)
        n = row.get("repeats", 1)
        _validate(error, cause, n, row.get("unit", unit))
        if not isinstance(event, (list, tuple)) or len(event) != 4:
            raise ValueError("Podaj A, B, C i czas całej serii w minutach.")
        index = _index(event[:3])
        _check(event[3], 1, 165*n, "Czas serii")
        unknown |= cause == "unknown"
        bound = error if cause == "clock" else n*error
        alive &= abs(table[:, index]*n-event[3]) <= bound
    return alive, unknown


def _question(lo, hi, tolerance, scope, repeats, minutes, first_mix=None):
    # Stały błąd zegara jest wspólny dla całej serii. Rozrzut pracy rośnie z jej długością.
    options = []
    for i, order in enumerate(ORDERS):
        spread = int(hi[i] - lo[i])
        if spread <= 0:
            continue
        n = (2*tolerance)//spread+1 if scope == "clock" else 1
        if n > repeats or n * int(hi[i]) > minutes:
            continue
        if scope == "process" and spread <= 2*tolerance:
            continue
        priority = -first_mix[order.index(1)] if first_mix and sum(order) == 1 else 0
        options.append((priority, n, -spread, sum(order), order, i))
    if not options:
        return None
    _, n, _, _, order, index = min(options)
    a, b, c = order
    if n == 1 and order == (1, 1, 1):
        text = "Ile minut zajmuje jedna zwykła, jedna krucha i jedna prezentowa razem?"
    elif n == 1:
        text = f"Ile minut zajmuje zamówienie A={a}, B={b}, C={c}?"
    else:
        text = (f"Czy możesz zmierzyć jednym odczytem {n} osobne zamówienia z identycznym "
                f"składem A={a}, B={b}, C={c}? Limit {minutes} min.")
    return dict(order=order, repeats=n, interval=[n*int(lo[index]), n*int(hi[index])], text=text)


def advise(events, *, order=(1, 3, 1), deadline=15, tolerance=0, scope="clock",
           repeats=1, minutes=165, unit="min", current_bonus=0):
    """Wiersze [a,b,c,minuty] lub słowniki: event, repeats, tolerance, unit, scope."""
    _validate(tolerance, scope, repeats, unit)
    _check(deadline, 0, 255, "Termin")
    _check(current_bonus, 0, 3, "Dodatek")
    _check(minutes, 1, 2640, "Budżet minut")
    index = _index(order)
    if not isinstance(events, (tuple, list)) or len(events) > 64:
        raise ValueError("Przekaż do 64 pomiarów.")
    alive, uncertain = _filter(events, tolerance, scope, unit)
    count = int(alive.sum())
    if not count:
        return dict(hypotheses=0, yes=0, no=0, unknown=len(ORDERS), interval=None,
                    verdict="CONFLICT", extension=False, question=None,
                    message="Sprzeczne pomiary lub zbyt wąska rodzina. Sprawdź odczyty i jednostki.")
    remaining = _table()[alive]
    lo, hi = remaining.min(0), remaining.max(0)
    slack = tolerance if scope != "clock" else 0
    lower, upper = np.maximum(0, lo-slack), hi+slack
    interval = [int(lower[index]), int(upper[index])]
    if uncertain:
        return dict(hypotheses=count, yes=0, no=0, unknown=len(ORDERS), interval=interval,
                    verdict="UNKNOWN", extension=False, question=None,
                    message=f"Warunkowo {interval[0]}–{interval[1]} min. Ustal, czy zmienny jest czas pracy czy odczyt.")
    yes, no = upper <= deadline, lower > deadline
    unknown = len(ORDERS) - int(yes.sum()) - int(no.sum())
    verdict = "YES" if yes[index] else "NO" if no[index] else "UNKNOWN"
    answer = {"YES": "Tak", "NO": "Nie", "UNKNOWN": "Brak rozstrzygnięcia"}[verdict]
    bonuses = sorted(set(HYPOTHESES[alive, 3].tolist()))
    extension = current_bonus == 0 and 0 not in bonuses
    mix = None
    if len(events) == 1:
        event = events[0]["event"] if isinstance(events[0], dict) else events[0]
        if sum(v > 0 for v in event[:3]) > 1:
            mix = event[:3]
    question = _question(lo, hi, tolerance, scope, repeats, minutes, mix) if unknown else None
    message = (f"{answer} przy założonym modelu. Zakres {interval[0]}–{interval[1]} min, "
               f"termin {deadline} min. Zgodnych hipotez {count}.")
    if not events:
        message += " Brak pomiarów w tym projekcie."
    if extension:
        message += (f" Same trzy czasy nie wystarczą. Sprawdź dodatek {bonuses} min za komplet "
                    "trzech rodzajów na świeżych kontrolach.")
    if question:
        message += " " + question["text"]
    elif unknown:
        message += " Wstrzymuję pytania. W tym budżecie nie rozdzielę prognoz mimo błędu pomiaru."
    return dict(hypotheses=count, yes=int(yes.sum()), no=int(no.sum()), unknown=unknown,
                interval=interval, verdict=verdict, extension=extension, bonuses=bonuses,
                question=question, message=message)


HELP = """Skład paczek A zwykłe, B kruche, C prezentowe. Użyj „termin 0 3 0 8” albo „pytanie”.
Pomiar „pomiar 0 3 0 9” lub „Zajęło mi dziewięć minut” po pytaniu o termin.
„seria 1 1 1 2 20” ocenia dwa osobne zamówienia z jednym odczytem, bez zapisu.
„Tak, sprawdź poprawkę” zapisuje tylko zapowiedziany pomiar. „/porownaj ID” ocenia kopię.
„/przyjmij KWIT” włącza dokładnie obejrzany wariant. /koniec zamyka rozmowę."""
NUMBERS = "zero jedna dwie trzy cztery piec szesc siedem osiem dziewiec dziesiec jedenascie dwanascie".split()


def _normalize(text):
    text = key(text)
    for n, word in enumerate(NUMBERS):
        text = re.sub(rf"\b{word}\b", str(n), text)
    return text


class Chat:
    """Kontrolowane polecenia. Odpowiedź programu nigdy nie tworzy pomiaru za użytkownika."""

    def __init__(self, project, **options):
        self.project = project
        self.options = options
        self.order = self.pending = None

    def send(self, text):
        pending, self.pending = self.pending, None
        if not isinstance(text, str) or not text.isprintable() or len(text) > 200:
            raise ValueError("Podaj krótkie pytanie o pakowanie.")
        q = _normalize(text.strip())
        if q == "/pomoc":
            return dict(message=HELP)
        if q.rstrip(".!") in ("tak, sprawdz poprawke", "/sprawdz") and pending is not None:
            event, parent = pending
            if parent != self.project.status()["revision"]:
                raise ValueError("Zmieniona wersja projektu. Powtórz próbę.")
            proposal = self.project.propose(event, confirm=True,
                                            tolerance=self.options.get("tolerance", 0),
                                            scope=self.options.get("scope", "clock"))
            return dict(proposal=proposal, message=(
                f"Pomiar zapisany. Dla tej samej próby prognoza zmienia się z {proposal['estimate_before']} "
                f"na {proposal['estimate_after']} min. To nie jest niezależny test. "
                f"Jeśli zezwalasz na porównanie, wpisz /porownaj {proposal['id']}."))
        match = re.fullmatch(r"/porownaj ([0-9a-f]{16})", q)
        if match or q.rstrip(".") == "pokaz, co sie zmieni przy terminie 15 minut":
            eid = match[1] if match else self.project.status()["pending"]
            report = self.project.compare(eid, confirm=True)
            changes = report["diff"]["changed_decisions"]
            message = f"Przy terminie 15 min zmieni się {changes} z 342 odpowiedzi. "
            if report["controls"]:
                c = report["controls"]
                message += (f"Kontrole {c['count']}, błąd {c['before']} → {c['after']} min, "
                            f"pogorszenia {c['regressions']}. ")
            if report["eligible"]:
                message += (f"Zmiana {report['before']} → {report['candidate']}. "
                            f"Po sprawdzeniu wpisz /przyjmij {report['receipt']}.")
            else:
                message += f"Pozostawiam obecne wagi. Powody {report['blocks']}."
            return dict(message=message, comparison=report)
        match = re.fullmatch(r"/przyjmij ([0-9a-f]{64})", q)
        if match:
            state = self.project.activate(match[1])
            return dict(message=f"Aktywna wersja {state['active']}.", state=state)
        if q.rstrip("?") in ("pytanie", "o co zapytasz", "co zmierzyc"):
            return self._advise(self.order or (1, 3, 1))
        series = re.fullmatch(r"seria ([0-6]) ([0-6]) ([0-6]) ([0-9]{1,2}) ([0-9]{1,4})", q)
        if series:
            a, b, c, n, observed = map(int, series.groups())
            _check(n, 1, self.options.get("repeats", 1), "Seria w bieżącym budżecie")
            return self._advise(self.order or (1, 3, 1), extra=dict(event=[a, b, c, observed], repeats=n))
        match = re.fullmatch(r"pomiar ([0-6]) ([0-6]) ([0-6]) ([0-9]{1,3})", q)
        time = re.fullmatch(r"zajelo mi ([0-9]{1,3}) minut(?:y|e)?[.!]?", q)
        if match or time and self.order:
            event = tuple(map(int, match.groups())) if match else (*self.order, int(time[1]))
            observation(event)
            state = self.project.status()
            self.pending = (event, state["revision"])
            return dict(event=event, message=(
                f"Zapisać skład {event[:3]} i czas {event[3]} min do próby w projekcie {state['project']} "
                f"na {state['ttl_days']} dni? "
                "Treść rozmowy nie zostanie zapisana. Potwierdź „Tak, sprawdź poprawkę”."))
        match = re.fullmatch(r"termin ([0-6]) ([0-6]) ([0-6])(?: ([0-9]{1,3}))?\??", q)
        phrase = re.fullmatch(r"czy zdaze spakowac ([1-6]) (zwykle|kruche|prezentowe) paczki w ([0-9]{1,3}) minut\?", q)
        if match or phrase:
            if match:
                order = tuple(map(int, match.groups()[:3]))
                deadline = match[4]
            else:
                order = tuple(int(phrase[1]) if k == phrase[2] else 0 for k in ("zwykle", "kruche", "prezentowe"))
                deadline = phrase[3]
            args = dict(self.options)
            if deadline:
                args["deadline"] = int(deadline)
            eta = self.project.predict(order)
            reply = self._advise(order, args)
            self.order = order
            return dict(reply, estimate=eta, message=f"Aktywny model szacuje {eta} min. " + reply["message"])
        self.order = None
        return dict(message="Nie wykonuję tej prośby. Wpisz /pomoc.")

    def _advise(self, order, options=None, extra=None):
        state = self.project.status()
        if state["weights"] is None:
            raise ValueError("Sprawdź zegar i wersję programu.")
        rows = state["rows"]
        if extra is not None:
            rows.append(extra)
        return advise(rows, order=order, current_bonus=state["weights"][3], **(options or self.options))
