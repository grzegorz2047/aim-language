"""Private assistant projects. Only explicitly accepted records enter a student's memory."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import time
import zlib
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, BadZipFile

from aim_semantic20 import SemanticStudent, normalize
import aim_sources19 as facts

MEMORY = "memory.aimzip"
MANIFEST = "sources.json"
SETTINGS = "assistant.json"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, limit=2**20):
    check(not path.is_symlink() and path.is_file(), f"Niedostępny plik {path.name}.")
    with path.open("rb") as file:
        data = file.read(limit + 1)
    check(len(data) <= limit, "Plik przekracza limit rozmiaru.")
    return data


def decode(raw):
    def pairs(items):
        obj = dict(items)
        check(len(items) == len(obj), "Powtórzone pole JSON.")
        return obj
    return json.loads(raw.decode("utf8"), object_pairs_hook=pairs)


@contextmanager
def _file_lock(path):
    # Keep one stable inode for all writers. The OS releases a process's
    # advisory lock on close and on abrupt exit. No stale PID to recover.
    check(not path.is_symlink(), "Niepoprawna blokada zapisu.")
    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Projekt jest w trakcie zapisu. Ponów po zakończeniu operacji.") from exc
        yield


def atomic(path, data):
    # Direct Python calls can write without the CLI's outer transaction lock.
    with _file_lock(path.parent / ".aim-swap.lock"):
        # Only names generated here qualify for cleanup. Never unlink unrelated
        # files with a similar prefix, directories or symbolic links.
        for stale in path.parent.glob(".aim-tmp-*.part"):
            if (re.fullmatch(r"\.aim-tmp-[a-f0-9]{32}\.part", stale.name)
                    and not stale.is_symlink() and stale.is_file()):
                stale.unlink()
        tmp = path.parent / (".aim-tmp-" + secrets.token_hex(16) + ".part")
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            # Short-lived readers on Windows may temporarily deny replacement.
            for attempt in range(7):
                try:
                    os.replace(tmp, path)
                    break
                except OSError as exc:
                    if getattr(exc, "winerror", None) != 5 or attempt == 6:
                        raise
                    time.sleep(0.005 * 2**attempt)
        finally:
            tmp.unlink(missing_ok=True)


def locked(root):
    return _file_lock(root / ".aim-transaction.lock")


def _id(name):
    check(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", name), "Niepoprawna nazwa.")
    return name


def _guard_key(text):
    return " ".join(re.findall(r"[^\W_]+", normalize(text)))


# Applied to a single word after folding accents. The browser compiles the same pattern.
# "mają" must not become the Polish month "maja" during normalization.
CONTEXT_WORDS = (
    "nie|bez|oprocz|zamiast|jesli|jezeli|gdyby|jutro|dzisiaj|dzis|wczoraj|"
    "pojutrze|przedwczoraj|tydzien|tygod.*|miesiac.*|miesie.*|nastepn.*|przyszl.*|"
    "poniedzi.*|wtore.*|wtork.*|srod[aeoy]|srodzie|czwart(?:ek|k.*)|piate.*|piatk.*|sobot.*|"
    "niedziel.*|weekend.*|today|yesterday|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    "grup.*|stycz.*|lut(?:y|ego|ym|ow.*)|marzec|marc.*|kwie.*|maj|maju|majow.*|czerw.*|lipc.*|lipiec|"
    "sierp.*|wrze.*|pazdzier.*|listopad.*|grud.*|not|except|unless|tomorrow|"
    "ostatni.*|kolejn.*|jutrzejsz.*|dzisiejsz.*|wczorajsz.*|wczesniej|pozniej|rano|wieczorem|feri.*|"
    "dn(?:i|ia|iach)|(?:pierwsz|drug|trzeci|czwart|piat|szost|siodm|osm|dziewiat|dziesiat|"
    "jedenast|dwunast|trzynast|czternast|pietnast|szesnast|siedemnast|osiemnast|dziewietnast|"
    "dwudziest|trzydziest)ego|pon|wt|sr|czw|pt|sob|niedz"
)


def _variable_question(text, scopes=()):
    import unicodedata
    words = _guard_key(text)
    scope_text = re.sub(r"^A\s+(?=\w)", "", text.strip())
    for name in scopes:
        flags = 0 if len(name) == 1 else re.IGNORECASE
        if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", scope_text, flags):
            return True
        if re.search(r"\b(?:dla|z|w)\s+" + re.escape(name.casefold()) + r"\b", words):
            return True
    if not words or any(ch.isnumeric() for ch in text):
        return True
    for word in words.split():
        folded = unicodedata.normalize("NFD", word.replace("ł", "l"))
        raw = "".join(c for c in folded if not unicodedata.combining(c))
        if word == "maja" or re.fullmatch(CONTEXT_WORDS, raw):
            return True
    return False


def initial():
    return dict(version=20, revision=0, batches=[], inbox=[], rejected=0)


def initialize(path):
    """Fictitious course. Settings and documents are ordinary editable UTF-8 files."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    scope_names = ["A", "B"]
    routes = {
        "sala": {"label": "Sala", "intent": "sala", "subject": "pracownia"},
        "termin": {"label": "Termin zajęć", "intent": "termin", "subject": "pracownia"},
        "koszt": {"label": "Koszt kursu", "intent": "koszt", "subject": "pracownia"},
    }
    config = dict(version=20, routes=routes, day="2027-01-11", scopes=scope_names, feeds={},
                  guards=["Nie pytam o miejsce.", "Ile osób jest w grupie?", "Kiedy zapisy na luty?"],
                  lessons=[{"text": text, "intent": intent} for intent, text in [
                      ("sala", "Gdzie jest pracownia?"), ("termin", "Kiedy są zajęcia?"),
                      ("koszt", "Ile kosztuje kurs?"), (None, "Gdzie jest sekretariat?")]])
    manifest = dict(version=19, units={"sala": "text", "termin": "date", "koszt": "PLN"}, sources=[])
    def row(id_, group, goal, value, **kw):
        return dict(id=id_, scope=group, intent=goal, subject="pracownia", condition="*",
                    start="2027-01-01", end="2027-01-31", unit=manifest["units"][goal],
                    value=value, replaces="") | kw
    def add(id_, scopes, rows, **kw):
        data = encode(rows)
        target = path / (id_ + ".json")
        target.write_bytes(data)
        manifest["sources"].append(dict(id=id_, scopes=scopes, rank=5, path=target.name,
            checked="2025-01-01", expires="2099-12-31", sha256=digest(data)) | kw)
        return digest(data)
    plan = add("plan", scope_names, [row("P"+k, k, "sala", "Sala 12") for k in scope_names] +
               [row("T"+k, k, "termin", "2027-01-11") for k in scope_names])
    add("cennik", scope_names, [row("C"+k, k, "koszt", "49.50") for k in scope_names])
    add("zmiany", ["B"], [row("ZB", "B", "sala", "Sala 7", start=config["day"], end=config["day"],
                                 replaces="PB@"+plan)], can_replace=["plan"])
    # This fixture is not in the live manifest. Opt in through the refresh command.
    (path / "nowa-sala.json").write_bytes((path / "zmiany.json").read_bytes().replace(b"Sala 7", b"Sala 21"))
    (path / MANIFEST).write_bytes(encode(manifest))
    (path / SETTINGS).write_bytes(encode(config))
    start(path)
    return {"project": str(path), "example": "Gdzie jest pracownia?", "scopes": scope_names}


def start(path):
    path = Path(path)
    with locked(path):
        check(not (path / MEMORY).exists(), "Projekt ma już pamięć.")
        project = Project(path, creating=True)
        reviewed = facts.review(project.manifest)
        today = date.today().isoformat()
        warnings = []
        for entry in reviewed["sources"]:
            state = entry["state"]
            if state == "READ" and not entry["checked"] <= today <= entry["expires"]:
                state = "STALE_SOURCE"
            if state != "READ":
                warnings.append(f"{entry['source_id']}: {state}")
        project.save(initial())
    return {"project": str(path), "scopes": project.scopes, "warnings": warnings}


def _records(config, state, scope):
    # Explicit changes mask a previous record only in this scope.
    rows = {normalize(row["text"]): row for row in config["lessons"]}
    for batch in state["batches"]:
        if batch["scope"] == scope:
            for text in batch["texts"]:
                rows[normalize(text)] = dict(text=text, intent=batch["intent"])
    for guard in config["guards"]:
        rows.setdefault(normalize(guard), dict(text=guard, intent=None))
    return list(rows.values())


class Project:
    def __init__(self, path, *, creating=False):
        self.root = Path(path).resolve()
        self.manifest = self.root / MANIFEST
        cfg = self.config = decode(read(self.root / SETTINGS))
        check(set(cfg) == {"version", "routes", "day", "scopes", "guards", "lessons", "feeds"}
              and cfg["version"] == 20, "Wymagany assistant.json w wersji 20.")
        facts._day(cfg["day"])
        self.routes = cfg["routes"]
        self.scopes = cfg["scopes"]
        check(isinstance(self.scopes, list) and 1 <= len(self.scopes) <= 16 and
              len({_id(s).lower() for s in self.scopes}) == len(self.scopes), "Wymagane 1–16 różnych zakresów.")
        check(isinstance(self.routes, dict) and 1 <= len(self.routes) <= 32, "Wymagane 1–32 cele.")
        for name, route in self.routes.items():
            _id(name)
            check(set(route) == {"intent","subject","label"} and all(
                isinstance(s, str) and s.isprintable() and 0 < len(s) <= 100 for s in route.values()),
                "Każdy cel musi wskazywać intent, subject i label.")
        check(isinstance(cfg["guards"], list) and 3 <= len(cfg["guards"]) <= 64,
              "Dodaj przynajmniej trzy pułapki kontrolne.")
        check(isinstance(cfg["lessons"], list) and len(cfg["lessons"]) <= 128 and
              all(row["intent"] is None or row["intent"] in self.routes for row in cfg["lessons"]),
              "Niepoprawny cel początkowej lekcji.")
        SemanticStudent(cfg["lessons"])
        mapping = {k: cfg[k] for k in ("lessons", "scopes", "guards")}
        mapping["routes"] = {name: {"intent": route["intent"], "subject": route["subject"]}
                             for name, route in self.routes.items()}
        self.binding = digest(encode(mapping))
        self.guard_keys = {_guard_key(t) for t in cfg["guards"]} | {
            _guard_key(r["text"]) for r in cfg["lessons"] if r["intent"] is None}
        check(not any(r["intent"] and _guard_key(r["text"]) in self.guard_keys for r in cfg["lessons"]),
              "Początkowa lekcja pokrywa się z chronionym pytaniem.")
        self.memory = self.root / MEMORY
        self.state = initial()
        self.raw = b""
        if self.memory.exists() or self.memory.is_symlink():
            self.raw = read(self.memory, 32 * 2**20)
            try:
                with ZipFile(io.BytesIO(self.raw)) as f:
                    info = f.getinfo("lessons.json")
                    check(info.file_size <= 2**20 and len(f.namelist()) == len(set(f.namelist())),
                          "Uszkodzona pamięć projektu.")
                    self.state = decode(f.read(info))
            except (BadZipFile, KeyError, RuntimeError, zlib.error, EOFError) as error:
                raise ValueError("Nie można odczytać pamięci projektu.") from error
            check(self.state["version"] == 20 and len(self.state["batches"]) <= 256,
                  "Niewłaściwa wersja pamięci.")
            # Early 20.0 previews also bound display labels. Only accept an exact
            # match for that older mapping. An approved save upgrades the binding.
            legacy = digest(encode({k: cfg[k] for k in ("routes", "lessons", "scopes", "guards")}))
            check(self.state.get("binding") in (self.binding, legacy),
                  "Zmieniła się mapa celów, pytań lub zakresów. Skopiuj ustawienia i źródła do "
                  "nowego katalogu bez memory.aimzip i uruchom aim assistant start. "
                  "Zapisane lekcje pozostaną w starym projekcie i nie przeniosą się automatycznie.")
        else:
            check(creating, "W projekcie brakuje pamięci. Skorzystaj z assistant start.")
        self.revision = digest(self.raw + encode(cfg))

    def student(self, scope, state=None):
        check(scope in self.scopes, "Wybierz zakres z assistant.json.")
        entries = _records(self.config, self.state if state is None else state, scope)
        check(all(r["intent"] is None or r["intent"] in self.routes for r in entries),
              "W konfiguracji brakuje używanego celu.")
        candidate = SemanticStudent(entries)
        if state is not None or not self.raw:
            return candidate
        # The archive is private. Never extract paths supplied by its directory.
        try:
            with ZipFile(io.BytesIO(self.raw)) as f, TemporaryDirectory() as temp:
                for name in ("manifest.json", "intencje.onnx", "intencje.safetensors"):
                    info = f.getinfo(f"{scope}/{name}")
                    check(info.file_size <= 2 * 2**20, "Za duży plik wag.")
                    (Path(temp) / name).write_bytes(f.read(info))
                stored = SemanticStudent.load(temp)
        except (BadZipFile, KeyError, RuntimeError, zlib.error, EOFError) as error:
            raise ValueError("Brak poprawnych wag dla zakresu.") from error
        check(stored.fingerprint == candidate.fingerprint,
              "Zmieniono wzorce, zabezpieczenia lub wagi. Sprawdź projekt i odbuduj ucznia.")
        return stored

    def verify(self, state, scope):
        model = self.student(scope, state)
        entries = _records(self.config, state, scope)
        items = [r["text"] for r in entries]
        check(model.predict_many(items) == [r["intent"] for r in entries], "Regresja rozpoznawania przyjętej lekcji.")
        bad = [text for text in self.config["guards"] if model.exact(text) is not None]
        check(not bad, "Propozycja trafiła w zakazany kontrprzykład.")
        return model

    def save(self, state):
        check(len(state["batches"]) <= 256, "Historia pełna. Usuń niepotrzebne lekcje.")
        blob = io.BytesIO()
        with ZipFile(blob, "w") as archive, TemporaryDirectory() as temp:
            state = dict(state, binding=self.binding)
            payload = encode(state)
            check(len(payload) <= 2**20, "Przekroczono limit historii.")
            archive.writestr("lessons.json", payload)
            for i, scope in enumerate(self.scopes):
                model = self.verify(state, scope)
                folder = Path(temp) / str(i)
                files = model.export(folder)
                check(model.fingerprint == SemanticStudent.load(folder).fingerprint, "Błąd eksportu ucznia.")
                for file in files:
                    archive.writestr(f"{scope}/{file}", (folder/file).read_bytes())
        check(blob.tell() <= 32 * 2**20, "Pamięć projektu przekroczyła 32 MiB.")
        check(Project(self.root, creating=not self.raw).revision == self.revision, "Wersja zmieniła się podczas zapisu.")
        atomic(self.memory, blob.getvalue())
        self.state = state
        self.raw = blob.getvalue()
        self.revision = digest(self.raw + encode(self.config))

    def fact(self, route, scope, day=None, condition="?", *, manifest=None):
        check(route in self.routes, "Nieznany cel odpowiedzi.")
        r = self.routes[route]
        return facts.query(manifest or self.manifest, intent=r["intent"], subject=r["subject"],
                           day=day or self.config["day"], scope=scope, condition=condition)

    def _prior_fact(self, intent, scope, day, condition):
        # A previous answer is context for the user, never proof of a new fact.
        try:
            return self.fact(intent, scope, day, condition)
        except (ValueError, OSError) as exc:
            return dict(decision="ASK", reason="SOURCE_ERROR", value=None, evidence=[],
                        message="".join(c if c.isprintable() else " " for c in str(exc))[:512])

    def ask(self, text, scope=None, *, day=None, condition="?", shadow=False):
        normalize(text)
        if _guard_key(text) in self.guard_keys:
            return dict(decision="ASK", reason="CONTROL", options=[], evidence=[], intent_id=None)
        if not scope:
            return dict(decision="CLARIFY", reason="MISSING_SCOPE", missing_field="scope",
                        options=list(self.scopes), evidence=[])
        model = self.student(scope)
        route = model.exact(text)
        # Any untested new wording can only cause a question, never a factual reply.
        if route is None:
            if _variable_question(text, self.scopes):
                return dict(decision="ASK", reason="SEPARATE_CONTEXT", options=[], evidence=[],
                            intent_id=None, student_sha256=model.fingerprint)
            negative = any(
                normalize(row["text"]) == normalize(text) for row in _records(self.config, self.state, scope))
            result = dict(decision="ASK" if negative else "CLARIFY",
                          reason="CONTROL" if negative else "UNKNOWN_QUESTION", evidence=[],
                          options=[] if negative else list(self.routes), missing_field="intent")
            if shadow and not negative:
                result["suggestion"] = model.predict(text)
        else:
            check(model.predict(text) == route, "Uczeń nie potwierdził przyjętej lekcji.")
            result = self.fact(route, scope, day, condition)
        return result | dict(intent_id=route, student_sha256=model.fingerprint)

    def update(self, mode, *, scope=None, texts=(), intent=None, day=None, condition="?",
               confirm=None, replace=False, omitted=()):
        """Repeat the preview against current bytes under the writer lock on commit."""
        from copy import deepcopy
        for current in self.scopes:
            self.student(current)  # Check every archive member before rebuilding from the history.
        state = deepcopy(self.state)
        info = {"action": mode, "revision": state["revision"], "scope": scope}
        texts = list(texts)
        if mode in ("learn", "note", "forget"):
            check(scope in self.scopes, "Wybierz zakres.")
            check(1 <= len(texts) <= (5 if mode == "learn" else 1), "Wybierz od jednej do pięciu parafraz.")
            keys = {normalize(t) for t in texts}
            check(len(keys) == len(texts), "Powtórzone pytanie.")
            if omitted:
                check(mode == "learn" and all(1 <= i <= len(texts) for i in omitted), "Niepoprawny numer parafrazy.")
                texts = [t for i,t in enumerate(texts, 1) if i not in omitted]
                check(texts, "Odznaczono wszystkie pytania.")
                keys = {normalize(t) for t in texts}
            info["texts"] = texts
        if mode == "learn":
            check(len(state["batches"]) < 256, "Historia pełna. Usuń niepotrzebne lekcje.")
            check(intent in self.routes, "Nieznany cel lekcji.")
            check(len(texts) == 1 or state["rejected"] < 2, "Wstrzymano pakiety. Zatwierdź jedną lekcję.")
            before = self.student(scope)
            existing = {normalize(r["text"]): r["intent"] for r in _records(self.config, state, scope)}
            known = keys & existing.keys()
            check(not known or (len(texts) == 1 and replace),
                  "Znana wypowiedź wymaga oddzielnej lekcji z --replace.")
            check(not replace or bool(known), "Zmiana wymaga wcześniejszej lekcji.")
            check(not any(existing[k] in (None, intent) for k in known),
                  "Odmowy kontrolnej lub identycznej lekcji nie można nadpisać.")
            check(not {_guard_key(t) for t in texts} & self.guard_keys, "To chroniony kontrprzykład.")
            check(not any(_variable_question(t, self.scopes) for t in texts),
                  "Lekcja ma dotyczyć jednego celu bez negacji, daty i grupy. Podaj je osobno.")
            fact = self.fact(intent, scope, day, condition)
            check(fact["decision"] == "HIT", "Potrzebna jest potwierdzona odpowiedź dla tego zakresu. " + fact["reason"])
            old = before.exact(texts[0]) if known else None
            if known:
                info["previous"] = self._prior_fact(old, scope, day, condition)
            batch = {"texts": texts, "intent": intent, "scope": scope,
                     "proof": digest(encode(fact)), "day": fact["query"]["day"],
                     "condition": condition, "revision": state["revision"]+1}
            state["batches"].append(batch)
            after = self.verify(state, scope)
            check(all(after.predict(t) == intent for t in texts), "Uczeń nie rozpoznał propozycji.")
            guards = self.config["guards"]
            shadow = after.predict_many(guards)
            info["preview"] = f"{fact['value']} · zakres {scope} · na {fact['query']['day']} · warunek {condition}"
            info.update(intent=intent, answer=fact, before=before.fingerprint, after=after.fingerprint,
                        changed_approved=int(bool(known)), guards=[
                            dict(text=t, decision="ASK", experimental_suggestion=v)
                            for t,v in zip(guards, shadow)])
            # A suggestion never bypasses the direct ASK policy. Require the candidate itself
            # to refuse all declared traps as well.
            check(not any(shadow), "Uczeń myli jedno z pytań kontrolnych. Zapis zatrzymany.")
            state["inbox"] = [q for q in state["inbox"] if q["scope"] != scope or normalize(q["text"]) not in keys]
        elif mode == "undo":
            check(state["batches"], "Brak lekcji do cofnięcia.")
            last = state["batches"].pop()
            info["batch"] = last
            info["current_source"] = self._prior_fact(last["intent"], last["scope"],
                                                     last["day"], last["condition"])
        elif mode == "forget":
            count = 0
            for batch in state["batches"]:
                if batch["scope"] == scope:
                    previous = batch["texts"]
                    batch["texts"] = [t for t in previous if normalize(t) not in keys]
                    count += len(previous) - len(batch["texts"])
            state["batches"] = [b for b in state["batches"] if b["texts"]]
            inbox = state["inbox"]
            state["inbox"] = [q for q in inbox if q["scope"] != scope or normalize(q["text"]) not in keys]
            info["removed"] = count + len(inbox) - len(state["inbox"])
            info["restored_default"] = self.student(scope, state).exact(texts[0])
            check(info["removed"], "Nie znaleziono zapisanej lekcji. Wzorce początkowe są w assistant.json.")
        elif mode == "note":
            result = self.ask(texts[0], scope)
            check(result["reason"] == "UNKNOWN_QUESTION", "Zapisz tylko pytanie bez rozpoznanego celu.")
            for row in state["inbox"]:
                if row["scope"] == scope and normalize(row["text"]) in keys:
                    row["count"] += 1
                    break
            else:
                check(len(state["inbox"]) < 64, "Skrzynka jest pełna.")
                state["inbox"].append(dict(scope=scope, text=texts[0], count=1))
        else:
            raise ValueError("Nieznany typ aktualizacji.")
        state["revision"] += 1
        if mode == "learn":
            ratio = len(set(omitted)) / (len(texts) + len(set(omitted)))
            state["rejected"] = state["rejected"] + 1 if ratio > .2 else 0
        token = digest(encode([self.revision, info, state]))[:20]
        if confirm is None:
            return dict(info, confirm=token, saved=False)
        check(confirm == token, "Nieaktualne potwierdzenie. Ponów podgląd po zmianie projektu lub źródeł.")
        if mode == "learn":
            check(self.fact(intent, scope, day, condition) == fact, "W międzyczasie zmieniły się źródła.")
        self.save(state)
        return dict(info, saved=True, revision=state["revision"])

    def export(self, scope, destination):
        """Export the model only. Local questions and sources stay in the project."""
        return self.student(scope).export(destination)

    def suggestions(self, scope):
        model = self.student(scope)
        return [dict(row, suggestion=model.predict(row["text"])) for row in
                sorted(self.state["inbox"], key=lambda r: -r["count"]) if row["scope"] == scope]

    def history(self):
        for scope in self.scopes:
            self.student(scope)
        for batch in self.state["batches"]:
            check(isinstance(batch, dict) and set(batch) == {
                "scope", "intent", "texts", "day", "condition", "proof", "revision"
            } and batch["scope"] in self.scopes and batch["intent"] in self.routes
                and type(batch["revision"]) is int and isinstance(batch["texts"], list)
                and 1 <= len(batch["texts"]) <= 5 and all(
                    isinstance(value, str) and value.isprintable()
                    for value in (batch["day"], batch["condition"], batch["proof"], *batch["texts"])),
                "Uszkodzona historia lekcji.")
        check(type(self.state["revision"]) is int, "Uszkodzony numer wersji historii.")
        return {"revision": self.state["revision"], "batches": self.state["batches"],
                "pending": len(self.state["inbox"]), "group_paused": self.state["rejected"] >= 2}
