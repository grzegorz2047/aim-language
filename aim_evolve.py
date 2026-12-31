"""AIM 14.1–15.0. Project-scoped observation, review, bounded release and withdrawal."""
from copy import deepcopy
import csv
from html import escape
from io import StringIO
import json
import os
from pathlib import Path
import re
import tempfile
import time

from aim_evolve_model import (BASE, DOMAIN, ORDERS, assemble, check_deadline, check_order, contrast,
                              decision_source, initial, special, verify_program)
from aim_generations import (_digest, _environment, _must, _now, _serialize, _tag, _transaction, _yes)
from aim_generations_model import INDEX, execute, models, observation, step
from aim_lang.chat.memory import DAY, MAX_FILE, _lock, _read, _write


SCHEMA = "evolve.packing/2"
REPORT = "aim.evolve.report/2"
MAX_ROUNDS = 4
MAX_SAMPLES = 2048
DEFAULT_LIMIT = 65536
LABELS = {"same": "Bez zmiany", "eligible": "Pomiar za kandydatem", "keep": "Pomiar za bazą",
          "repeat": "Potrzebna powtórka", "conflict": "Sprzeczne pomiary", "missing": "Brak pomiaru"}
BLOCKS = {"other_deadline": "inny termin niż w profilu", "partial": "niepełne porównanie",
          "incomplete_controls": "brak kompletu pomiarów lub powtórek",
          "no_supported_change": "brak potwierdzonej zmiany"}


def _address(folder):
    return _digest(os.path.normcase(os.fspath(folder.resolve())))


def _valid_id(token, size=16):
    return isinstance(token, str) and bool(re.fullmatch("[0-9a-f]{%d}" % size, token))


def _limit(n):
    _must(type(n) is int and 1 <= n <= DEFAULT_LIMIT, "Ustaw limit 1–65536.")
    return min(n, DOMAIN)


def _reading(order, value, unit):
    check_order(order)
    _must(unit in ("min", "s") and type(value) is int and 1 <= value <= 86400,
          "Pomiar wymaga dodatniej liczby całkowitej i jednostki min lub s.")
    seconds = value * (60 if unit == "min" else 1)
    _must(seconds <= 86400, "Pomiar przekracza dobę.")
    return seconds


def _event(stage, deadline):
    a, b, c, value, unit, repeat = stage["lesson"]
    seconds = _reading((a, b, c), value, unit)
    _must(seconds % 60 == 0, "Krok nauki wymaga pełnych minut. Nie zaokrąglam pomiaru.")
    if repeat is not None:
        other = _reading((a, b, c), repeat, unit)
        _must((other <= deadline*60) == (seconds <= deadline*60), "Niezgodne powtórki lekcji.")
    _must(abs(seconds - deadline*60) > 60 or repeat is not None,
          "Przy progu wymagany jest drugi niezależny pomiar --repeat w tej samej jednostce.")
    values = (a, b, c, seconds//60)
    observation(values)
    return values


def _stages(data):
    return data["line"] + ([data["pending"]] if data["pending"] is not None else [])


def _validate(data, folder):
    _must(set(data) == {"schema", "profile", "location", "environment", "ttl", "deadline", "simulator",
                        "line", "pending", "paused", "last", "revision", "rounds"})
    _must(data["schema"] == SCHEMA and _valid_id(data["profile"]) and _valid_id(data["revision"]))
    _must(data["location"] == _address(folder), "Katalog nie odpowiada zapisanemu projektowi.")
    _must(type(data["last"]) is int and 0 <= data["last"] < 32503680000)
    _must(type(data["simulator"]) is bool and type(data["paused"]) is bool)
    _must(type(data["ttl"]) is int and 1 <= data["ttl"] <= 365, "Zgoda obowiązuje od 1 do 365 dni.")
    deadline = check_deadline(data["deadline"])
    _must(type(data["line"]) is list and type(data["rounds"]) is int
          and len(data["line"]) <= data["rounds"] <= MAX_ROUNDS)
    ids, samples, previous = set(), set(), data["profile"]
    for i, stage in enumerate(_stages(data)):
        _must(set(stage) == {"id", "parent", "at", "until", "lesson", "extend", "controls", "review"})
        _must(_valid_id(stage["id"]) and stage["id"] not in ids and stage["parent"] == previous)
        previous = stage["id"]
        ids.add(previous)
        _must(type(stage["at"]) is int and 0 <= stage["at"] <= data["last"] and
              type(stage["until"]) is int and stage["until"] == stage["at"] + data["ttl"] * DAY)
        _must(type(stage["extend"]) is bool and type(stage["lesson"]) is list)
        event = _event(stage, deadline)
        if data["simulator"]:
            _must(special(event[:3]) == event[3], "Pomiar lekcji nie zgadza się z symulatorem.")
        _must(type(stage["controls"]) is list)
        for row in stage["controls"]:
            _must(type(row) is list and len(row) == 6, "Wymagany pomiar id,a,b,c,czas,jednostka.")
            tag, a, b, c, value, unit = row
            _must(isinstance(tag, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", tag),
                  "Identyfikator pomiaru wymaga 1–32 znaków ASCII, liter, cyfr, - lub _.")
            _must(tag not in samples and tag not in ids, "Powtórzony identyfikator pomiaru.")
            samples.add(tag)
            seconds = _reading((a, b, c), value, unit)
            if data["simulator"]:
                _must(seconds == special((a, b, c))*60, "Odczyt nie zgadza się z symulatorem.")
        review = stage["review"]
        if review is not None:
            _must(set(review) == {"token", "limit", "deadline", "measured_only", "receipt"})
            _must(_valid_id(review["token"]) and type(review["measured_only"]) is bool)
            _must(review["receipt"] is None or _valid_id(review["receipt"], 64))
            _limit(review["limit"])
            check_deadline(review["deadline"])
        if i < len(data["line"]):
            _must(review and review["receipt"])
    _must(len(samples) <= MAX_SAMPLES, "Przekroczono limit pomiarów projektu.")


def _options(deadline, limit=DEFAULT_LIMIT, measured_only=False, *, token=None):
    _limit(limit)
    check_deadline(deadline)
    _must(type(measured_only) is bool)
    return dict(token=token, limit=limit, deadline=deadline, measured_only=measured_only, receipt=None)


def _evaluate(data, level, weights, active, stage, options):
    """Pure replay. A receipt covers the complete report except the receipt itself."""
    deadline = options["deadline"]
    checked = _limit(options["limit"])
    scope = deadline == data["deadline"]
    if not scope:
        active = initial(deadline)
    _, candidate = step(weights, _event(stage, data["deadline"]), extend=stage["extend"])
    _must(candidate != weights, "Ten pomiar nie zmienia wag. Zachowano obecną wersję.")
    controls = stage["controls"] if scope else []
    # A previous measurement or the lesson may veto an inconsistent change.
    # It never counts as independent evidence for a new release.
    known = {}
    for previous in [*data["line"][:level], stage]:
        for sample in [previous["lesson"][:5], *(r[1:] for r in previous["controls"])]:
            key = tuple(sample[:3])
            known.setdefault(key, set()).add(_reading(key, *sample[3:]) <= deadline*60)
    report = contrast(weights, candidate, active, deadline, controls, checked, known)
    approved = active.copy()
    for i, row in enumerate(report["rows"]):
        if row["state"] == "eligible":
            approved[i] = row["proposed"]
    blocks = []
    if not scope:
        blocks.append("other_deadline")
        report["next"] = None
    if checked < DOMAIN:
        blocks.append("partial")
    if not options["measured_only"] and (report["counts"]["missing"] or report["counts"]["repeat"]):
        blocks.append("incomplete_controls")
    if not report["accepted"]:
        blocks.append("no_supported_change")
    report.update(schema=REPORT, profile=data["profile"], parent=stage["parent"], candidate=stage["id"],
                  base=f"N{level}", target=f"N{level+1}", simulator=data["simulator"],
                  environment=data["environment"], expires=stage["until"], step=stage["lesson"],
                  extend=stage["extend"], issued=stage["at"], controls=controls,
                  before_weights=list(weights), candidate_weights=list(candidate),
                  base_source=_digest(decision_source(deadline, active)),
                  result_source=_digest(decision_source(deadline, approved)), token=options["token"],
                  kind="fits", unit="min", deadline=deadline, profile_deadline=data["deadline"],
                  scope="orders:[0,6]^3,nonempty", total=DOMAIN, checked=checked, limit=options["limit"],
                  measured_only=options["measured_only"], complete=checked == DOMAIN,
                  selection="direct/v2;repeat-within-60s;threshold-side;conflicts-keep-base",
                  eligible=not blocks, blocks=blocks, receipt=None)
    if report["eligible"] and options["token"] is not None:
        report["receipt"] = _digest(report)
    return report, candidate, approved


def _restore(data, depth=None):
    """Replay each dependency, never deserialize executable weights from a private file."""
    weights, active = BASE, initial(data["deadline"])
    for i, stage in enumerate(data["line"][:depth]):
        report, weights, active = _evaluate(data, i, weights, active, stage, stage["review"])
        _must(report["eligible"] and report["receipt"] == stage["review"]["receipt"],
              "Nie można odtworzyć aktywnej wersji z zatwierdzonych kontroli.")
    return weights, active


class Project:
    """One bounded sequence of decision changes. Separate from generation.packing/1."""

    @classmethod
    def create(cls, folder, *, deadline=15, simulator=False, ttl_days=30, clock=time.time):
        folder = Path(folder).absolute()
        state = dict(schema=SCHEMA, profile=_tag(), location=_address(folder), environment=_environment(),
                     ttl=ttl_days, deadline=deadline, simulator=simulator, line=[], pending=None,
                     paused=False, last=_now(clock), revision=_tag(), rounds=0)
        _validate(state, folder)
        folder.mkdir(parents=True, exist_ok=False, mode=0o700)
        (folder/"retired").mkdir(mode=0o700)
        path = folder / "evolve.json"
        with _transaction(path, writing=True):
            _write(path, None, _serialize(state))
        return cls(folder, clock=clock)

    def __init__(self, folder, *, clock=time.time):
        self.folder = Path(folder).absolute()
        self.path = self.folder/"evolve.json"
        self.retired = self.folder/"retired"
        self.clock = clock
        _must(self.retired.is_dir() and not self.retired.is_symlink() and not self.folder.is_symlink(),
              "Nie znaleziono kompletnego profilu. Użyj evolve init w nowym katalogu.")
        if os.path.lexists(_lock(self.path)):
            with _transaction(self.path):
                pass
        self.raw = _read(self.path)
        _must(self.raw is not None, "Nie znaleziono pliku projektu.")
        try:
            self.data = json.loads(self.raw.decode("utf8"))["data"]
            _must(_serialize(self.data) == self.raw)
            _validate(self.data, self.folder)
        except (KeyError, TypeError, IndexError, UnicodeError, RecursionError, AttributeError) as exc:
            raise ValueError("Nie można odtworzyć profilu.") from exc
        self._sync(maintenance=True)

    def _expired(self, state, now):
        for i, stage in enumerate(_stages(state)):
            if stage["until"] <= now or os.path.lexists(self.retired/stage["id"]):
                return i
        return None

    def _current(self):
        _must(_serialize(self.data) == self.raw and _read(self.path) == self.raw
              and not os.path.lexists(_lock(self.path)), "Stan projektu zmienił się. Otwórz projekt ponownie.")
        _must(self.retired.is_dir() and not self.retired.is_symlink()
              and self.path.stat().st_nlink == 1, "Nieprawidłowy katalog lub plik projektu.")

    def _void(self, review):
        return self.retired/("review-"+review["token"])

    def _save(self, data, *, withdrawn=(), reset_clock=False):
        with _transaction(self.path, writing=True):
            self._current()
            now = _now(self.clock)
            if not withdrawn and not reset_clock:
                _must(now >= self.data["last"] and self._expired(data, now) is None,
                      "Zegar lub zgoda zmieniły się podczas operacji.")
            data.update(last=now if reset_clock else max(now, self.data["last"]), revision=_tag())
            _validate(data, self.folder)
            raw = _serialize(data)
            _must(len(raw) <= MAX_FILE, "Profil przekroczył 256 KiB.")
            # A revocation marker survives restoration of an outdated session or evolve.json.
            # A marker for the oldest withdrawn consent vetoes the entire dependent suffix.
            markers = [self.retired/token for token in withdrawn]
            old = self.data["pending"]
            if old and old["review"] and old["review"]["receipt"]:
                if data["pending"] and data["pending"]["review"] != old["review"]:
                    markers.append(self._void(old["review"]))
                elif len(data["line"]) > len(self.data["line"]):
                    _must(not os.path.lexists(self._void(old["review"])), "Unieważniony kwit.")
            for marker in markers:
                if not os.path.lexists(marker):
                    with marker.open("xb") as file:
                        file.flush()
                        os.fsync(file.fileno())
            _write(self.path, self.raw, raw)
            self.data, self.raw = data, raw

    def _remove(self, depth):
        data = deepcopy(self.data)
        ids = [r["id"] for r in _stages(data)[depth:]]
        data.update(line=data["line"][:depth], pending=None)
        self._save(data, withdrawn=ids)
        return len(ids)

    def _sync(self, *, maintenance=False, observing=False):
        self._current()
        now = _now(self.clock)
        expired = self._expired(self.data, now)
        if expired is not None:
            self._remove(expired)
        if not maintenance:
            _must(now >= self.data["last"], "Zegar jest wcześniejszy niż zapis. Możesz wycofać zgodę.")
            _must(self.data["environment"] == _environment(), "Inne środowisko. Możesz wycofać zgodę.")
        if observing:
            _must(not self.data["paused"], "Obserwacja wstrzymana. Użyj evolve resume.")

    def _pending(self, token):
        self._sync(observing=True)
        stage = self.data["pending"]
        _must(stage and token == stage["id"], "Brakuje wskazanej propozycji w tym projekcie.")
        return stage

    def status(self):
        self._sync(maintenance=True)
        data = self.data
        stage = data["pending"]
        ready = _now(self.clock) >= data["last"] and data["environment"] == _environment()
        return dict(profile=data["profile"], active=f"N{len(data['line'])}", paused=data["paused"],
                    ready=ready, deadline=data["deadline"], simulator=data["simulator"],
                    revision=data["revision"] if ready else None, rounds_used=data["rounds"],
                    versions=[s["id"] for s in data["line"]], pending=stage["id"] if stage else None,
                    reviewed=bool(stage and stage["review"] and not os.path.lexists(self._void(stage["review"]))),
                    consents=[dict(id=s["id"], until=s["until"], controls=len(s["controls"]))
                              for s in _stages(data)])

    def reset_clock(self, *, confirm=False):
        _yes(confirm)
        self._sync(maintenance=True)
        data = deepcopy(self.data)
        ids = [row["id"] for row in _stages(data)]
        data.update(line=[], pending=None)
        self._save(data, withdrawn=ids, reset_clock=True)
        return dict(self.status(), removed=len(ids))

    def pause(self):
        self._sync(maintenance=True)
        data = deepcopy(self.data)
        data["paused"] = True
        if data["pending"]:
            data["pending"]["review"] = None
        self._save(data)
        return self.status()

    def resume(self, *, confirm=False):
        _yes(confirm)
        self._sync()
        data = deepcopy(self.data)
        data["paused"] = False
        self._save(data)
        return self.status()

    def correct(self, event, *, unit):
        """One-off answer, even when observation has been disabled. No learning."""
        self._sync()
        a, b, c, value = event
        seconds = _reading((a, b, c), value, unit)
        return dict(order=[a, b, c], fits=seconds <= self.data["deadline"]*60, saved=False,
                    deadline=self.data["deadline"], value=value, unit=unit)

    def propose(self, event, *, unit, confirm=False, repeat=None, extend=False):
        _yes(confirm)
        self._sync(observing=True)
        _must(not self.data["pending"], "Wycofaj lub oceń poprzednią propozycję.")
        _must(self.data["rounds"] < MAX_ROUNDS, "Wyczerpano budżet aktywacji.")
        data = deepcopy(self.data)
        now = _now(self.clock)
        stage = dict(id=_tag(), at=now, until=now + data["ttl"]*DAY, lesson=[*event, unit, repeat],
                     parent=data["line"][-1]["id"] if data["line"] else data["profile"],
                     extend=extend, controls=[], review=None)
        data.update(pending=stage, last=now)
        _validate(data, self.folder)
        weights, active = _restore(data)
        report, after, _ = _evaluate(data, len(data["line"]), weights, active, stage,
                                     _options(data["deadline"]))
        self._save(data)
        return dict(id=stage["id"], active=report["base"], candidate=report["target"],
                    before=list(weights), proposed=list(after), changed_minutes=report["changed_minutes"],
                    changed_decisions=report["changed_decisions"], next=report["next"], until=stage["until"])

    def predict(self, order, *, deadline=None, shadow=False):
        self._sync(observing=shadow)
        order = check_order(order)
        data = self.data
        limit = data["deadline"] if deadline is None else check_deadline(deadline)
        weights, active = _restore(data)
        _, pair = assemble(data["deadline"], active)
        value = bool(execute(models(pair), [(*order, limit)], 1)[0, 0])
        expected = active[INDEX[order]] if limit == data["deadline"] else 2*sum(order) <= limit
        _must(value == expected, "Niezgodna decyzja aktywnego modelu.")
        result = dict(order=list(order), deadline=limit, fits=value, active=f"N{len(data['line'])}",
                      revision=data["revision"])
        if shadow:
            _must(data["pending"], "Brak propozycji do porównania.")
            report, _, _ = _evaluate(data, len(data["line"]), weights, active,
                                     data["pending"], _options(limit))
            result["shadow"] = report["rows"][INDEX[order]]
        self._current()
        _must(self._expired(data, _now(self.clock)) is None, "Zgoda wygasła podczas wykonywania.")
        return result

    def diff(self, *, deadline=None, limit=DEFAULT_LIMIT):
        self._sync(observing=True)
        data = self.data
        level = len(data["line"]) - int(data["pending"] is None)
        _must(level >= 0, "Najpierw zapisz propozycję przez evolve propose.")
        stage = _stages(data)[level]
        measured_only = bool(stage["review"] and stage["review"]["measured_only"])
        options = _options(data["deadline"] if deadline is None else deadline, limit, measured_only)
        report, _, _ = _evaluate(data, level, *_restore(data, level), stage, options)
        report["archived"] = data["pending"] is None
        self._current()
        return deepcopy(report)

    def measure(self, token, sample, *, confirm=False):
        _yes(confirm)
        self._pending(token)
        data = deepcopy(self.data)
        stage = data["pending"]
        stage["controls"].append(list(sample))
        stage["review"] = None
        self._save(data)
        return self.status()

    def review(self, token, *, confirm=False, checks=(), simulate=False, measured_only=False,
               limit=DEFAULT_LIMIT, deadline=None):
        _yes(confirm)
        self._pending(token)
        if deadline is not None and check_deadline(deadline) != self.data["deadline"]:
            _must(not checks and not simulate, "Podgląd innego terminu nie zapisuje kontroli.")
            return self.diff(deadline=deadline, limit=limit)
        data = deepcopy(self.data)
        stage = data["pending"]
        options = _options(data["deadline"] if deadline is None else deadline, limit, measured_only, token=_tag())
        stage["review"] = options
        stage["controls"].extend(list(s) for s in checks)
        _validate(data, self.folder)
        weights, active = _restore(data)
        if simulate:
            _must(data["simulator"] and options["deadline"] == data["deadline"],
                  "Symulator wymaga oddzielnego projektu i jego ustalonego terminu.")
            first, _, _ = _evaluate(data, len(data["line"]), weights, active, stage, options)
            for row in first["rows"]:
                if row["state"] not in ("missing", "repeat"):
                    continue
                x = row["order"]
                minutes = special(x)
                count = 1 + int(abs(minutes - data["deadline"]) <= 1) - row["readings"]
                for _ in range(count):
                    stage["controls"].append([_tag(), *x, minutes, "min"])
            _validate(data, self.folder)
        report, _, _ = _evaluate(data, len(data["line"]), weights, active, stage, options)
        options["receipt"] = report["receipt"]
        self._save(data)
        return deepcopy(report)

    def activate(self, *, confirm, replace=False):
        _must(replace is True, "Zmiana istniejącej odpowiedzi wymaga dodatkowego --replace.")
        self._sync(observing=True)
        data = deepcopy(self.data)
        stage = data["pending"]
        _must(stage and stage["review"] and _valid_id(confirm, 64)
              and stage["review"]["receipt"] == confirm, "Brak aktualnego kwitu v2 dla tego projektu.")
        _must(not os.path.lexists(self._void(stage["review"])), "Unieważniony kwit.")
        report, _, active = _evaluate(data, len(data["line"]), *_restore(data), stage, stage["review"])
        _must(report["eligible"] and report["receipt"] == confirm,
              "Powtórzone porównanie różni się od zatwierdzonego raportu.")
        _, pair = assemble(data["deadline"], active)
        verification = verify_program(pair, data["deadline"], active)
        data["line"].append(stage)
        data.update(pending=None, rounds=data["rounds"]+1)
        self._save(data)
        return dict(self.status(), verification=verification, switched=report["accepted"])

    def revoke(self, token, *, confirm=False):
        _yes(confirm)
        if _read(self.path) != self.raw:
            # Refresh once. Never transfer withdrawal to another project or a different consent.
            fresh = Project(self.folder, clock=self.clock)
            _must(fresh.data["profile"] == self.data["profile"], "Inny profil pod tą ścieżką.")
            self.raw, self.data = fresh.raw, fresh.data
        self._sync(maintenance=True)
        ids = [s["id"] for s in _stages(self.data)]
        _must(token in ids, "Nie ma takiej zgody.")
        removed = self._remove(ids.index(token))
        return dict(self.status(), removed=removed)

    def _verified(self):
        _, active = _restore(self.data)
        code, pair = assemble(self.data["deadline"], active)
        audit = verify_program(pair, self.data["deadline"], active)
        return {"deadline.aim": code.encode(), "deadline.onnx": pair[1], "deadline.safetensors": pair[0]}, audit

    def export(self, destination, *, confirm):
        self._sync()
        _must(confirm == self.data["revision"], "Eksport wymaga bieżącej rewizji z evolve status.")
        destination = Path(destination)
        _must(not destination.resolve().is_relative_to(self.folder.resolve()),
              "Zapisz niezależną kopię poza profilem.")
        if os.path.lexists(destination):
            raise FileExistsError("Wybierz nowy katalog docelowy.")
        files, audit = self._verified()
        with tempfile.TemporaryDirectory(prefix=".aim-evolve-", dir=destination.parent) as temp:
            bundle = Path(temp)/"model"
            bundle.mkdir(mode=0o700)
            for name, content in files.items():
                with (bundle/name).open("xb") as output:
                    output.write(content)
                    output.flush()
                    os.fsync(output.fileno())
            with _transaction(self.path):
                self._current()
                now = _now(self.clock)
                _must(now >= self.data["last"] and self._expired(self.data, now) is None,
                      "Zgoda zmieniła się. Sprawdź stan.")
                if os.path.lexists(destination):
                    raise FileExistsError("Wybierz nowy katalog docelowy.")
                bundle.rename(destination)
        return dict(audit, export=str(destination), version=f"N{len(self.data['line'])}")

    def verify(self, destination):
        self._sync()
        files, audit = self._verified()
        for name, content in files.items():
            path = Path(destination)/name
            _must(path.is_file() and not path.is_symlink() and path.stat().st_size == len(content)
                  and path.read_bytes() == content, f"Inny lub niepełny plik {name}.")
        self._current()
        return audit


def project_diff(folder, *, limit=DEFAULT_LIMIT, deadline=None):
    """Preview only. Opening a profile still purges expired consents."""
    return Project(folder).diff(limit=limit, deadline=deadline)


def summary(report):
    counts = report["counts"]
    heading = "Archiwalne porównanie" if report.get("archived") else "Porównanie"
    notice = ["Symulator" if report["simulator"] else "Pomiary użytkownika",
              f"{heading} {report['base']} → {report['target']} przy {report['deadline']} min.",
              f"Sprawdzono {report['checked']}/{report['total']} składów. "
              f"Zmiany prognozy minut {report['changed_minutes']}, decyzji {report['changed_decisions']}.",
              f"Za propozycją {report['accepted']}, za bazą {counts['keep']}, do zmierzenia {counts['missing']}, "
              f"do powtórzenia {counts['repeat']}, sprzeczne {counts['conflict']}.",
              report["hypothesis"]["message"]]
    if report["next"]:
        notice.append("Następny pomiar " + " ".join(map(str, report["next"]["order"])) +
                      ". " + report["next"]["reason"])
    if report["blocks"]:
        notice.append("Aktywacja zablokowana przez " + ", ".join(BLOCKS[k] for k in report["blocks"]) + ".")
    elif report["receipt"]:
        notice.append("Kwit v2 " + report["receipt"])
    else:
        notice.append("Podgląd bez kwitu. Nie zmieniono programu.")
    return "\n".join(notice)


def _effect(row):
    parts = [f"{k} {v:+d}" for k, v in row["effects"].items()]
    if row["masked"]:
        parts.append("wcześniejsza decyzja zachowana")
    return ", ".join(parts) or "—"


def write_html(report, path):
    """An inert offline review. No receipt, external URLs, scripts, or stored measurement IDs."""
    path = Path(path)
    _must(path.suffix.lower() == ".html", "Wybierz nowy plik .html.")
    header = escape(summary(dict(report, receipt=None)))
    rows = []
    measurements = {}
    for _, a, b, c, value, unit in report["controls"]:
        measurements.setdefault((a, b, c), []).append(f"{value} {unit}")
    for r in report["rows"]:
        order = tuple(r["order"])
        answers = ["tak" if v else "nie" for v in (r["before"], r["proposed"])]
        columns = [" / ".join(map(str, order)), f"{r['before_minutes']} → {r['candidate_minutes']}",
                   _effect(r), " → ".join(answers), ", ".join(measurements.get(order, [])) or "—",
                   LABELS[r["state"]]]
        html = "".join("<td>" + escape(value) + "</td>" for value in columns)
        rows.append((r["state"] == "same", f"<tr>{html}</tr>"))
    rows.sort(key=lambda pair: pair[0])
    result = f"""<!doctype html>
<html lang="pl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>AIM • Porównanie zamówień</title>
<style>
body{{margin:2rem auto;padding:0 1rem;max-width:70rem;font:1rem/1.5 system-ui;color:#162636}}
h1{{line-height:1.15}} h2{{font-size:1.2rem}} section{{overflow:auto;max-height:70vh}}
table{{width:100%;border-spacing:0;text-align:left}} th,td{{padding:.5rem .75rem;white-space:nowrap}}
th{{background:#133954;color:white;position:sticky;top:0}} tr:nth-child(even){{background:#eef6fa}}
pre{{white-space:pre-wrap;font:inherit;border-left:4px solid #08786d;padding-left:1rem}}
@media print{{section{{overflow:visible;max-height:none}}th,td{{white-space:normal}}}}
</style></head>
<body><h1>Czy zdążę na czas?</h1><pre>{header}</pre>
<p>Porównujesz prognozę z poprzednią prognozą, a propozycję decyzji z aktywnym programem.
Wkład a, b i c oznacza zmianę liczby minut za dany typ paczki. Pole full oznacza dodatek za komplet.</p>
<p>Raport jest kopią pomiarów. Nie wydaje zgody, nie uruchamia programu i nie aktualizuje się po wycofaniu.</p>
<h2>Najpierw zmienione decyzje</h2><section tabindex="0" aria-label="Tabela porównania">
<table><thead><tr><th>A / B / C</th><th>Prognozy (min)</th><th>Wkład (min)</th>
<th>Decyzje</th><th>Kontrole</th><th>Ocena</th></tr></thead>
<tbody>{''.join(html for _, html in rows)}</tbody></table></section></body></html>"""
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(result)


def _read_checks(path):
    if path is None:
        return []
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_FILE+1)
    _must(len(raw) <= MAX_FILE, "CSV przekracza 256 KiB.")
    rows = []
    try:
        table = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        _must(next(table, None) == ["id", "a", "b", "c", "value", "unit"],
              "Oczekiwano nagłówka id,a,b,c,value,unit.")
        for row in table:
            _must(len(row) == 6 and all(re.fullmatch(r"[0-9]{1,5}", s) for s in row[1:5]),
                  f"Nieprawidłowy wiersz pomiaru {table.line_num}.")
            rows.append([row[0], *map(int, row[1:5]), row[5]])
    except csv.Error as exc:
        raise ValueError("Nieprawidłowy CSV.") from exc
    _must(1 <= len(rows) <= MAX_SAMPLES, "Niewłaściwa liczba kontroli.")
    return rows


def register(commands):
    root = commands.add_parser("evolve", help="Sprawdź i włącz poprawki decyzji dla jednego projektu")
    actions = root.add_subparsers(dest="action", required=True)

    def action(name, hint, *, confirm=False, token=False):
        parser = actions.add_parser(name, help=hint, description=hint)
        parser.add_argument("folder", type=Path, help="katalog profilu")
        if token:
            parser.add_argument("id", help="identyfikator zgody z propose")
        if confirm:
            parser.add_argument("--confirm", action="store_true", help="potwierdź wyłącznie tę czynność")
        parser.add_argument("--json", action="store_true")
        return parser

    p = action("init", "Utwórz nowy profil pytania o termin")
    p.add_argument("--deadline", type=int, default=15, help="termin w minutach")
    p.add_argument("--ttl-days", type=int, default=30)
    p.add_argument("--simulator", action="store_true", help="fikcyjny magazyn z gotowym zestawem")
    action("status", "Pokaż wersję i identyfikatory zgód")
    action("pause", "Wstrzymaj obserwację i anuluj oczekujący kwit")
    action("reset-clock", "Wycofaj wszystkie zgody, wróć do N0 i przyjmij obecny zegar", confirm=True)
    action("resume", "Wznów obserwację", confirm=True)
    p = action("predict", "Zapytaj aktywny program o trzy liczby paczek")
    p.add_argument("order", type=int, nargs=3)
    p.add_argument("--deadline", type=int)
    p.add_argument("--shadow", action="store_true", help="pokaż także propozycję")
    for name, hint in [("correct", "Skoryguj jedną sprawę bez nauki"),
                       ("propose", "Zapisz lekcję i przygotuj kandydata"),
                       ("measure", "Zapisz niezależną kontrolę dla bieżącej propozycji")]:
        p = action(name, hint, confirm=name != "correct", token=name == "measure")
        p.add_argument("event", type=int, nargs=4, help="a b c czas")
        p.add_argument("--unit", choices=("s", "min"), required=True)
        if name == "propose":
            p.add_argument("--repeat", type=int, help="drugi pomiar w tej samej jednostce")
            p.add_argument("--extend", action="store_true", help="zaproponuj dodatek za komplet")
        if name == "measure":
            p.add_argument("--sample", required=True, help="unikalny identyfikator kontroli")
    p = action("review", "Oceń zmiany i zapisz kwit porównania v2", token=True, confirm=True)
    p.add_argument("--checks", type=Path, help="dodaj niezależne kontrole CSV")
    p.add_argument("--simulate", action="store_true", help="uzupełnij kontrole tylko w symulacji")
    p.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    p.add_argument("--deadline", type=int, help="inny termin daje tylko podgląd")
    p.add_argument("--measured-only", action="store_true", help="ogranicz propozycję do potwierdzonych przypadków")
    p = action("activate", "Odtwórz raport i zastąp wyłącznie sprawdzone decyzje")
    p.add_argument("--confirm", required=True, help="kwit v2 z review")
    p.add_argument("--replace", action="store_true", help="zezwól na zmianę odpowiedzi")
    action("revoke", "Wycofaj zgodę wraz ze wszystkimi zależnościami", confirm=True, token=True)
    p = action("export", "Zapisz program i oba modele w nowym katalogu")
    p.add_argument("destination", type=Path)
    p.add_argument("--confirm", required=True, help="bieżąca rewizja z status")
    p = action("verify", "Porównaj eksport z aktywnym programem dla wszystkich terminów")
    p.add_argument("destination", type=Path)


def command(args):
    action = args.action
    if action == "init":
        result = Project.create(args.folder, deadline=args.deadline,
                                ttl_days=args.ttl_days, simulator=args.simulator).status()
    else:
        p = Project(args.folder)
        if action == "status":
            result = p.status()
        elif action == "pause":
            result = p.pause()
        elif action == "reset-clock":
            result = p.reset_clock(confirm=args.confirm)
        elif action == "resume":
            result = p.resume(confirm=args.confirm)
        elif action == "predict":
            result = p.predict(args.order, deadline=args.deadline, shadow=args.shadow)
        elif action == "correct":
            result = p.correct(args.event, unit=args.unit)
        elif action == "propose":
            result = p.propose(args.event, unit=args.unit, repeat=args.repeat,
                               extend=args.extend, confirm=args.confirm)
        elif action == "measure":
            result = p.measure(args.id, [args.sample, *args.event, args.unit], confirm=args.confirm)
        elif action == "review":
            result = p.review(args.id, confirm=args.confirm, limit=args.limit, deadline=args.deadline,
                              measured_only=args.measured_only, checks=_read_checks(args.checks),
                              simulate=args.simulate)
        elif action == "activate":
            result = p.activate(confirm=args.confirm, replace=args.replace)
        elif action == "revoke":
            result = p.revoke(args.id, confirm=args.confirm)
        elif action == "export":
            result = p.export(args.destination, confirm=args.confirm)
        elif action == "verify":
            result = p.verify(args.destination)
        else:
            raise ValueError("Nieznana czynność evolve.")
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    elif action == "review":
        print(summary(result))
    elif action in ("predict", "correct"):
        print("Tak." if result["fits"] else "Nie.")
        if "shadow" in result:
            row = result["shadow"]
            print("Propozycja w tle • " + ("tak" if row["proposed"] else "nie") +
                  " • " + LABELS[row["state"]])
        if action == "correct":
            print("Tylko tym razem. Nie zapisano lekcji.")
    elif action == "propose":
        print(f"Propozycja {result['candidate']} • ID {result['id']} • działa {result['active']}.")
        print(f"Zmiany prognoz {result['changed_minutes']}, decyzji {result['changed_decisions']}.")
        if result["next"]:
            print("Następny pomiar " + " ".join(map(str, result["next"]["order"])) + ".")
    elif action in ("export", "verify"):
        print(f"Sprawdzono {result['checked_per_format']} wejść w każdym formacie.")
        if action == "export":
            print("Niezależna kopia " + result["export"])
    else:
        mode = "Symulator" if result["simulator"] else "Profil prywatny"
        print(f"{mode} • działa {result['active']} • termin {result['deadline']} min.")
        if not result["ready"]:
            print("Użycie zablokowane. Sprawdź zegar i wersje zależności.")
        if result["paused"]:
            print("Obserwacja wstrzymana.")
        if action == "activate":
            print(f"Zmieniono {result['switched']} decyzji.")
        if action in ("revoke", "reset-clock"):
            print(f"Usunięte zgody wraz z zależnościami • {result['removed']}.")
        for i, token in enumerate(result["versions"], 1):
            print(f"N{i} • ID {token}")
        if result["pending"]:
            print("Propozycja • ID " + result["pending"])
        if result["revision"]:
            print("Rewizja " + result["revision"])
    return 2 if action == "review" and not result["complete"] else 0
