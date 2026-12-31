"""Prywatne, liniowe pokolenia programu packing. Zapis dotyczy jednego projektu."""
from copy import deepcopy
from contextlib import contextmanager
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import secrets
import time

import numpy as np

from . import diff as comparison
from .generations_model import (CONTROLS, DEFAULT, INDEX, ORDERS, RULES, compile_pair, execute,
                                   models, observation, parse, simulator, source, step, verify)
from aim_lang.chat.memory import DAY, MAX_FILE, _lock, _read, _write

SCHEMA = "generation.packing/1"
LIMIT_SECONDS = 30


@contextmanager
def _transaction(path, *, writing=False):
    """System zwalnia blokadę po śmierci procesu. Bajt 1 identyfikuje własny niedokończony zapis."""
    guard = path.with_name("history.guard")
    if guard.is_symlink() or guard.exists() and not guard.is_file():
        raise ValueError("Nieprawidłowy plik blokady projektu.")
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(guard, flags, 0o600), "r+b", buffering=0) as handle:
        fd = handle.fileno()
        try:
            if os.name == "nt":
                import msvcrt
                # Blokada drugiego bajtu nie obejmuje znacznika na pozycji zero.
                handle.seek(1)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Inna sesja zapisuje projekt. Spróbuj ponownie.") from exc
        if os.fstat(fd).st_nlink != 1 or not os.path.samestat(guard.lstat(), os.fstat(fd)):
            raise ValueError("Zmieniono plik blokady projektu.")
        handle.seek(0)
        marker = handle.read(2)
        if marker not in (b"", b"0", b"1"):
            raise ValueError("Nieznany znacznik zapisu projektu.")
        staging = _lock(path)
        if os.path.lexists(staging):
            if marker != b"1" or staging.is_symlink() or not staging.is_file():
                raise ValueError("Obca blokada. Nie usunięto pliku.")
            # Nigdy nie kończymy zapisu za operatora. Zachowujemy ostatni atomowo zapisany stan.
            staging.unlink()
        if writing or marker == b"1":
            handle.seek(0)
            handle.write(b"1" if writing else b"0")
            os.fsync(fd)
        try:
            yield
        finally:
            if writing and not os.path.lexists(staging):
                handle.seek(0)
                handle.write(b"0")


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(obj):
    return sha256(_encode(obj)).hexdigest()


def _serialize(data):
    return _encode(dict(data=data, checksum=_digest(data))) + b"\n"


def _must(ok, why="Niespójna historia pokoleń."):
    if not ok:
        raise ValueError(why)


def _environment():
    import onnx
    import onnxruntime
    return dict(python=platform.python_version(), numpy=np.__version__, onnx=onnx.__version__,
                runtime=onnxruntime.__version__, rules=RULES)


def _yes(confirm):
    _must(confirm is True, "Wymagana odrębna zgoda --confirm na tę operację.")


def _tag():
    return secrets.token_hex(8)


def _now(clock):
    now = int(clock())
    _must(0 <= now < 32503680000, "Sprawdź zegar komputera.")
    return now


def _read_checks(path):
    if path is None:
        return None
    with Path(path).open("rb") as stream:
        raw = stream.read(16385)
    _must(len(raw) <= 16384, "Plik kontroli przekracza 16 KiB.")
    rows = []
    for row in csv.reader(raw.decode("utf-8-sig").splitlines()):
        _must(len(row) == 4 and all(re.fullmatch(r"[0-9]{1,3}", v) for v in row),
              "Kontrole CSV bez nagłówka wymagają a,b,c,minuty.")
        values = list(map(int, row))
        observation(values)
        rows.append(values)
    _must(1 <= len(rows) <= len(ORDERS), "Oczekiwano 1–342 niezależnych kontroli.")
    return rows


def _build(weights):
    """Bez wspólnej pamięci podręcznej wersji prywatnych."""
    import onnx
    from aim_lang.core.contracts import load_tensors, save_tensors
    from aim_lang.frames.program import metadata
    safe, raw = compile_pair(source(weights))
    name = "aim.generation"
    graph = onnx.load_model_from_string(raw)
    graph.metadata_props.add(key=name, value=SCHEMA)
    pair = (save_tensors(load_tensors(safe), {**metadata(safe, ".safetensors"), name: SCHEMA}),
            graph.SerializeToString())
    values = execute(models(pair), ORDERS, 1)[:, 0].astype(int)
    return pair, values


def _artifacts(pair):
    return {ext: dict(bytes=len(data), sha256=sha256(data).hexdigest())
            for ext, data in zip(("safetensors", "onnx"), pair)}


def _simple(base, rows):
    """Pojedynczy czysty pomiar danego typu, bez danych z panelu kontroli."""
    simple, used = list(base[:3]), set()
    for r in rows:
        counts = r["event"][:3]
        if counts.count(0) == 2:
            index = counts.index(max(counts))
            if index not in used:
                simple[index] = round(r["event"][3] / counts[index])
                used.add(index)
    return np.array([sum(c*w for c, w in zip(row, simple)) for row in ORDERS])


def _quality(predictions, checks):
    return int(sum(abs(predictions[INDEX[tuple(x[:3])]] - x[3]) for x in checks))


def _version(data):
    return f"N{len(data['line'])}"


def _parent(data):
    return data["line"][-1] if data["line"] else data["project"]


def _prune(data, depth, removed):
    """Po odcięciu gałęzi pozostają wyłącznie niezależne pomiary, bez zgody na ponowną aktywację."""
    retained = data["line"][:depth]
    permitted = {data["project"], *retained}
    keep = []
    for entry in data["rows"]:
        if entry["id"] in removed or entry["derived"] and entry["parent"] not in permitted:
            continue
        if entry["id"] not in retained:
            if entry["parent"] not in permitted:
                entry["parent"] = None
            entry["approval"] = None
        keep.append(entry)
    discarded = len(data["rows"]) - len(keep)
    data.update(line=retained, rows=keep, pending=None, review=None)
    return discarded


class Project:
    """Każdy zapis odczytuje poprzedni stan i sprawdza jego aktualność pod blokadą."""

    @classmethod
    def create(cls, folder, *, declaration=DEFAULT, simulator=False, ttl_days=30, clock=time.time):
        parse(declaration)
        _must(type(ttl_days) is int and 1 <= ttl_days <= 365 and type(simulator) is bool,
              "Zgoda obowiązuje od 1 do 365 dni.")
        now = _now(clock)
        data = dict(schema=SCHEMA, project=_tag(), declaration=declaration, simulator=simulator,
                    ttl=ttl_days, environment=_environment(), last=now, rounds=0, examples=0,
                    rows=[], line=[], pending=None, review=None)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        with _transaction(folder / "history.json", writing=True):
            _write(folder / "history.json", None, _serialize(data))
        return cls(folder, clock=clock)

    def __init__(self, folder, *, clock=time.time):
        self.path = Path(folder).absolute() / "history.json"
        self.clock = clock
        if os.path.lexists(_lock(self.path)):
            with _transaction(self.path):
                pass
        self.raw = _read(self.path)
        _must(self.raw is not None, "Nie znaleziono historii projektu. Użyj generation init.")
        try:
            self.data = json.loads(self.raw.decode("utf8"))["data"]
            _must(_serialize(self.data) == self.raw)
            self.spec = parse(self.data["declaration"])
            self._validate(self.data)
        except (KeyError, TypeError, IndexError, UnicodeError, RecursionError, AttributeError) as exc:
            raise ValueError("Nie można odtworzyć projektu.") from exc
        self._sync(maintenance=True)

    def _validate(self, data):
        _must(data["schema"] == SCHEMA and type(data["simulator"]) is bool)
        _must(type(data["last"]) is int and type(data["ttl"]) is int and 1 <= data["ttl"] <= 365)
        _must(re.fullmatch("[0-9a-f]{16}", data["project"]))
        line = data["line"]
        _must(type(data["rounds"]) is int and len(set(line)) == len(line) <= data["rounds"] <= self.spec.rounds)
        _must(type(data["examples"]) is int and len(data["rows"]) <= data["examples"] <= self.spec.examples)
        previous, accepted, ids = data["project"], [], set()
        for row in data["rows"]:
            _must(set(row) == {"id", "event", "derived", "parent", "extend", "at", "until",
                                "tolerance", "scope", "approval"})
            eid = row["id"]
            _must(re.fullmatch("[0-9a-f]{16}", eid) and eid not in ids)
            ids.add(eid)
            order, observed = observation(row["event"])
            _must(not data["simulator"] or observed == simulator(order))
            _must(type(row["derived"]) is bool and type(row["extend"]) is bool)
            _must(type(row["at"]) is int and 0 <= row["at"] <= data["last"] and
                  row["until"] == row["at"] + data["ttl"] * DAY)
            _must(type(row["tolerance"]) is int and 0 <= row["tolerance"] <= 165 and
                  row["scope"] in ("clock", "process", "unknown"))
            if eid in line:
                _must(row["parent"] == previous and re.fullmatch("[0-9a-f]{64}", row["approval"]))
                accepted.append(eid)
                previous = eid
            else:
                _must(row["approval"] is None)
                _must(row["parent"] in (None, data["project"], *accepted))
        _must(accepted == line)
        if data["pending"] is not None:
            row = data["rows"][-1]
            _must(row["id"] == data["pending"] and row["parent"] == previous and row["id"] not in line)
        if data["review"] is not None:
            _must(data["pending"] and re.fullmatch("[0-9a-f]{64}", data["review"]))

    def _save(self, data, *, maintenance=False):
        now = _now(self.clock)
        if not maintenance:
            _must(now >= self.data["last"] and all(r["until"] > now for r in data["rows"]),
                  "Zegar lub zgoda zmieniły się podczas operacji. Powtórz próbę.")
        data["last"] = max(now, data["last"])
        self._validate(data)
        raw = _serialize(data)
        _must(len(raw) <= MAX_FILE, "Historia przekroczyła limit.")
        with _transaction(self.path, writing=True):
            _write(self.path, self.raw, raw)
        self.data, self.raw = data, raw

    def _sync(self, *, maintenance=False):
        _must(_read(self.path) == self.raw and not _lock(self.path).exists(),
              "Projekt zmienił się albo jest zablokowany. Otwórz go ponownie.")
        now = _now(self.clock)
        expired = {r["id"] for r in self.data["rows"] if r["until"] <= now}
        if expired:
            self._remove(expired)
        if not maintenance:
            _must(now >= self.data["last"], "Zegar jest wcześniejszy niż zapis. Możesz wycofać zgodę.")
            _must(self.data["environment"] == _environment(),
                  "Zmienione środowisko lub reguły. Nie aktywuję wcześniejszej decyzji.")

    def _remove(self, ids):
        data = deepcopy(self.data)
        depth = next((i for i, eid in enumerate(data["line"]) if eid in ids), len(data["line"]))
        removed = _prune(data, depth, ids)
        self._save(data, maintenance=True)
        return removed

    def _versions(self):
        weights = [self.spec.base]
        for row in self.data["rows"]:
            if row["id"] in self.data["line"]:
                _, after = step(weights[-1], row["event"], extend=row["extend"])
                _must(after != weights[-1])
                weights.append(after)
        return weights

    def _active(self):
        self._sync()
        return self._versions()[-1]

    def _revision(self):
        return _digest([self.data["project"], self.data["line"], self.data["rounds"],
                        self.data["declaration"], self.data["environment"]])

    def status(self):
        self._sync(maintenance=True)
        data = self.data
        ready = _now(self.clock) >= data["last"] and data["environment"] == _environment()
        return dict(project=data["project"], simulator=data["simulator"], ttl_days=data["ttl"], active=_version(data),
                    revision=self._revision() if ready else None,
                    weights=self._versions()[-1] if ready else None,
                    versions=data["line"][:], pending=data["pending"], reviewed=data["review"] is not None,
                    rounds_used=data["rounds"], examples_used=data["examples"],
                    budget=dict(rounds=self.spec.rounds, examples=self.spec.examples,
                                delta_bytes=self.spec.delta_bytes), rows=deepcopy(data["rows"]))

    def predict(self, order):
        _must(isinstance(order, (tuple, list)) and all(type(n) is int for n in order)
              and tuple(order) in INDEX, "Zamówienie ma 1–18 sztuk, po 0–6 każdego typu.")
        weights = self._active()
        return int(_build(weights)[1][INDEX[tuple(order)]])

    def propose(self, event, *, confirm=False, derived=False, extend=False, tolerance=0, scope="clock"):
        _yes(confirm)
        current = self._active()
        order, minutes = observation(event)
        data = deepcopy(self.data)
        _must(data["examples"] < self.spec.examples and data["rounds"] < self.spec.rounds,
              "Wyczerpano budżet pomiarów albo aktywacji.")
        _must(type(tolerance) is int and 0 <= tolerance <= 165 and scope in ("clock", "process", "unknown"),
              "Podaj tolerancję 0–165 minut i źródło rozrzutu.")
        _must(type(derived) is bool and type(extend) is bool)
        _must(not data["simulator"] or simulator(order) == minutes, "Pomiar różni się od symulatora.")
        _must(not any(r["event"] == list(event) and r["scope"] == scope and r["tolerance"] == tolerance
                      and (r["id"] in data["line"] or r["id"] == data["pending"])
                      and r["extend"] == extend for r in data["rows"]),
              "Ten pomiar już zgłoszono. Użyj nowego pomiaru albo wycofaj poprzedni.")
        eta, proposal = step(current, event, extend=extend)
        pair, values = _build(proposal)
        size = sum(map(len, pair))
        _must(size <= self.spec.delta_bytes, "Para nowych modeli przekracza limit delta_bytes.")
        now = _now(self.clock)
        row = dict(id=_tag(), event=list(event), at=now, until=now + data["ttl"]*DAY,
                   parent=_parent(data), derived=derived, extend=extend, tolerance=tolerance, scope=scope,
                   approval=None)
        data["rows"].append(row)
        data.update(pending=row["id"], review=None, examples=data["examples"]+1)
        self._save(data)
        return dict(id=row["id"], active=_version(data), before=current, candidate=proposal, bytes=size,
                    estimate_before=eta, estimate_after=int(values[INDEX[order]]), until=row["until"],
                    changed=current != proposal, simulator=data["simulator"])

    def _evaluate(self, eid, checks, limit):
        started = time.monotonic()
        self._sync()
        data = self.data
        _must(eid and data["pending"] == eid, "To nie jest bieżąca propozycja.")
        row = data["rows"][-1]
        previous = self._versions()
        current = previous[-1]
        old, before = _build(current)
        eta, candidate = step(current, row["event"], extend=row["extend"])
        new, after = _build(candidate)
        _must(eta == int(before[INDEX[tuple(row["event"][:3])]]))
        _must(type(limit) is int and 1 <= limit <= comparison.MAX_ROWS,
              "Porównanie wymaga limitu od 1 do 65536 rekordów.")
        diff = comparison.compare(old, new, domain="order", limit=min(len(ORDERS), limit))
        _must(sum(map(len, new)) <= self.spec.delta_bytes, "Budżet delta_bytes.")
        blocks = []
        if not diff["complete"]:
            blocks.append("partial")
        if candidate == current:
            blocks.append("unchanged")
        if data["simulator"]:
            _must(checks is None, "Tryb symulatora ma własną, stałą ocenę.")
            checks = [(*x, simulator(x)) for x in ORDERS]
            controls = [(*x, simulator(x)) for x in CONTROLS]
        else:
            checks = [] if checks is None else list(checks)
            _must(len(checks) <= len(ORDERS), "Za dużo pozycji kontrolnych.")
            for values in checks:
                observation(values)
            checks = sorted(tuple(x) for x in checks)
            controls = checks
            if len(checks) != len(ORDERS):
                blocks.append("no_independent_census")
        if any(r["scope"] == "unknown" or r["tolerance"] for r in data["rows"]):
            blocks.append("uncertain_measurement")
        panel = verify(before, after, controls) if controls else None
        whole = verify(before, after, checks) if checks else None
        if checks:
            observed = {tuple(x[:3]): x[3] for x in checks}
            if any(observed.get(tuple(r["event"][:3]), r["event"][3]) != r["event"][3]
                   for r in data["rows"]):
                blocks.append("measurement_conflict")
            if not panel["passes"] or not whole["passes"]:
                blocks.append("verifier")
        baselines = None
        if controls:
            errors = [_quality(_build(w)[1], controls) for w in previous[:-1]] + [panel["before"]]
            baselines = dict(initial=errors[0], best=min(errors),
                             simple=_quality(_simple(self.spec.base, data["rows"]), controls))
        _must(time.monotonic() - started <= LIMIT_SECONDS, "Limit czasu oceny przekroczony.")
        return dict(id=eid, parent=self._revision(), active=_version(data), before=current, candidate=candidate,
                    artifacts=_artifacts(new), review_rules=RULES, checks_digest=_digest(checks),
                    simulator=data["simulator"], diff=diff, controls=panel, census=whole, baselines=baselines,
                    eligible=not blocks, blocks=blocks)

    def compare(self, eid, *, confirm=False, checks=None, limit=comparison.MAX_ROWS):
        _yes(confirm)
        started = time.monotonic()
        report = self._evaluate(eid, checks, limit)
        data = deepcopy(self.data)
        data["review"] = _digest(report) if report["eligible"] else None
        self._save(data)
        return dict(report, receipt=data["review"], elapsed_ms=round((time.monotonic()-started)*1000, 3))

    def activate(self, receipt, *, checks=None):
        self._sync()
        _must(receipt and receipt == self.data["review"], "Brak ważnej zgody na dokładnie obejrzany raport.")
        report = self._evaluate(self.data["pending"], checks, comparison.MAX_ROWS)
        _must(report["eligible"] and _digest(report) == receipt,
              "Zmieniony raport, rodzic lub dane kontrolne. Ponów porównanie.")
        data = deepcopy(self.data)
        _must(data["rounds"] < self.spec.rounds, "Wyczerpano budżet aktywacji.")
        data["line"].append(data["pending"])
        data["rows"][-1]["approval"] = receipt
        data.update(review=None, pending=None, rounds=data["rounds"]+1)
        self._save(data)
        return self.status()

    def rollback(self, version, *, confirm=False):
        _yes(confirm)
        self._sync()
        _must(isinstance(version, str) and re.fullmatch("N[0-9]{1,2}", version), "Podaj numer np. N1.")
        depth = int(version[1:])
        _must(depth < len(self.data["line"]), "Możesz wrócić tylko do wcześniejszego dozwolonego przodka.")
        data = deepcopy(self.data)
        removed = _prune(data, depth, set())
        self._save(data)
        return dict(self.status(), removed=removed)

    def revoke(self, eid, *, confirm=False):
        _yes(confirm)
        self._sync(maintenance=True)
        _must(any(eid == row["id"] for row in self.data["rows"]), "Nie ma takiego pomiaru.")
        removed = self._remove({eid})
        return dict(self.status(), removed=removed)

    def export(self, target, *, confirm=None):
        weights = self._active()
        _must(confirm and confirm == self._revision(), "Potwierdź dokładną rewizję widoczną w status.")
        target = Path(target)
        extensions = (".safetensors", ".onnx")
        _must(target.suffix.lower() in extensions, "Wybierz nazwę .onnx albo .safetensors.")
        pair, _ = _build(weights)
        raw = pair[extensions.index(target.suffix.lower())]
        self._sync()
        _must(confirm == self._revision(), "Zmiana wersji przed eksportem.")
        with _transaction(self.path):
            _must(_read(self.path) == self.raw, "Zmieniony projekt przed eksportem.")
            now = _now(self.clock)
            _must(self.data["last"] <= now and all(r["until"] > now for r in self.data["rows"]),
                  "Zgoda lub zegar zmieniły się podczas eksportu.")
            _write(target, None, raw)
        return dict(output=str(target), version=_version(self.data), sha256=sha256(raw).hexdigest())


def _help_json(parser):
    parser.add_argument("--json", action="store_true", help="Wynik w jednym dokumencie JSON")


def _uncertainty(parser):
    parser.add_argument("--scope", choices=("clock", "process", "unknown"), default="clock",
                        help="Błąd stopera, zmienność pracy albo przyczyna nieznana")
    parser.add_argument("--tolerance", type=int, default=0, help="Dopuszczalny błąd w minutach")


def register(subparsers):
    comparison.register(subparsers)
    root = subparsers.add_parser("generation", help="Prywatne próby aktualizacji programu pakowania")
    commands = root.add_subparsers(dest="action", required=True)

    def action(name, text):
        p = commands.add_parser(name, help=text)
        p.add_argument("folder", type=Path, help="Katalog prywatnego projektu")
        _help_json(p)
        return p

    def consent(parser):
        parser.add_argument("--confirm", action="store_true", required=True, help="Zezwól na tę operację")

    p = action("init", "Utwórz projekt w nowym katalogu")
    p.add_argument("--source", type=Path, help="Deklaracja generation packing")
    p.add_argument("--simulator", action="store_true", help="Wyłącznie fikcyjne czasy symulatora")
    p.add_argument("--ttl-days", type=int, default=30)
    action("status", "Zgody, archiwum, bieżące wagi i rewizja")
    p = action("predict", "Oszacuj czas aktywnym modelem")
    p.add_argument("order", type=int, nargs=3, metavar="N")
    p = action("propose", "Użyj pomiaru do obliczenia propozycji")
    p.add_argument("event", type=int, nargs=4, metavar="N", help="Zwykłe, kruche, prezentowe, minuty")
    p.add_argument("--derived", action="store_true", help="Pomiar powiązany z aktywną wersją")
    p.add_argument("--extend", action="store_true", help="Sprawdź dodatek za komplet")
    _uncertainty(p)
    consent(p)
    p = action("compare", "Sprawdź skutki propozycji bez aktywacji")
    p.add_argument("id", help="ID z propose")
    p.add_argument("--checks", type=Path, help="Oddzielne kontrole CSV")
    p.add_argument("--limit", type=int, default=comparison.MAX_ROWS)
    consent(p)
    p = action("activate", "Zastosuj dokładnie sprawdzony wariant")
    p.add_argument("--checks", type=Path, help="Ten sam plik kontroli, co przy compare")
    p.add_argument("--confirm", required=True, metavar="RECEIPT", help="Identyfikator pełnej oceny")
    p = action("rollback", "Przywróć dozwolonego przodka")
    p.add_argument("version", help="Wersja, np. N1")
    consent(p)
    p = action("revoke", "Usuń pomiar i wyłącz zależne wersje")
    p.add_argument("id")
    consent(p)
    p = action("export", "Zapisz samodzielny model aktywnej wersji")
    p.add_argument("output", type=Path)
    p.add_argument("--confirm", required=True, metavar="REVISION", help="Rewizja z generation status")
    p = action("chat", "Zapytaj o termin i następny rozstrzygający pomiar")
    p.add_argument("--ask", action="append", help="Można podać kolejno kilka wypowiedzi")
    p.add_argument("--deadline", type=int, default=15)
    p.add_argument("--minutes", type=int, default=165, help="Najdłuższy dopuszczalny czas dodatkowego pomiaru")
    p.add_argument("--repeats", type=int, default=1, help="Maksimum 1–16 zamówień w jednej serii")
    _uncertainty(p)


def _dispatch(args):
    a = args.action
    if a == "init":
        declaration = args.source.read_text("utf-8-sig") if args.source else DEFAULT
        return Project.create(args.folder, declaration=declaration, simulator=args.simulator,
                              ttl_days=args.ttl_days).status()
    p = Project(args.folder)
    if a == "status":
        return p.status()
    if a == "predict":
        return dict(minutes=p.predict(args.order))
    if a == "propose":
        return p.propose(args.event, confirm=args.confirm, derived=args.derived, extend=args.extend,
                         tolerance=args.tolerance, scope=args.scope)
    if a == "compare":
        return p.compare(args.id, confirm=args.confirm, checks=_read_checks(args.checks), limit=args.limit)
    if a == "activate":
        return p.activate(args.confirm, checks=_read_checks(args.checks))
    if a == "rollback":
        return p.rollback(args.version, confirm=args.confirm)
    if a == "revoke":
        return p.revoke(args.id, confirm=args.confirm)
    if a == "export":
        return p.export(args.output, confirm=args.confirm)
    from .generations_chat import Chat
    chat = Chat(p, tolerance=args.tolerance, scope=args.scope, deadline=args.deadline,
                minutes=args.minutes, repeats=args.repeats)
    if args.ask:
        return dict(answers=[chat.send(text) for text in args.ask])
    _must(not args.json, "Przy --json podaj --ask.")
    print(chat.send("/pomoc")["message"])
    while True:
        try:
            text = input("> ")
        except EOFError:
            break
        if text.strip() == "/koniec":
            break
        try:
            print(chat.send(text)["message"])
        except ValueError as exc:
            print(f"AIM · {exc}")
    return None


def command(args):
    if args.command == "diff":
        return comparison.command(args)
    report = _dispatch(args)
    if report is None:
        return 0
    if args.action == "chat" and not args.json:
        print("\n".join(row["message"] for row in report["answers"]))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=None if args.json else 2))
    return 0
