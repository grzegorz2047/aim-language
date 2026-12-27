"""Jawny profil jednego projektu i jednej wersji planu. Bez zapisu treści rozmów."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import time

from aim_chat_model import RULE_ID, SLOTS, WIDTH, WORDS, encoded, valid_word, vocabulary

DAY = 86400
MAX_FILE = 256 * 1024
MAX_GRANTS = WIDTH - len(WORDS)
MAX_CLOSED = 512
KINDS = {"lesson": "lekcja", "default": "domyślny wyjazd", "grant": "kandydat"}
ACTIONS = {"accepted": "zgoda", "withdrawn": "wycofanie", "expired": "wygaśnięcie",
           "undo": "cofnięcie", "replaced": "zastąpienie"}


def utc(when):
    return datetime.fromtimestamp(when, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _require(ok):
    if not ok:
        raise ValueError("Niespójny lub nieobsługiwany profil czatu.")


def _token(value, length):
    return isinstance(value, str) and len(value) == length and re.fullmatch("[0-9a-f]+", value)


def _time(value):
    return type(value) is int and 0 <= value < 32_503_680_000


def _read(path):
    if path.is_symlink() or path.exists() and not path.is_file():
        raise ValueError("Wskaż zwykły plik profilu.")
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_FILE + 1)
    except FileNotFoundError:
        return None
    if len(raw) > MAX_FILE:
        raise ValueError("Profil jest większy niż 256 KiB.")
    return raw


def _write(path, before, raw):
    """Współpracujący autorzy używają tej samej krótkiej blokady podczas zamiany."""
    lock = path.with_name(path.name + ".lock")
    try:
        with lock.open("xb"):
            pass
    except FileExistsError:
        raise ValueError("Profil zablokowany. Sprawdź drugi proces lub przerwany zapis.") from None
    try:
        if _read(path) != before:
            raise ValueError("Inna sesja zmieniła profil. Otwórz go ponownie.")
        if raw is None:
            if before is not None:
                path.unlink()
            return
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            try:
                tmp.write(raw)
                tmp.flush()
                os.fsync(tmp.fileno())
            except BaseException:
                tmp.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            if before is None:
                os.link(temporary, path)  # utworzenie bez nadpisywania obcego pliku
            else:
                os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        lock.unlink(missing_ok=True)


class Profile:
    """Profil ładuje tylko deklaracje. Wagi i reguły są odtwarzane lokalnie."""

    def __init__(self, path, project, source_hash, aliases, ttl_days=30, clock=time.time):
        if (path is None) != (project is None):
            raise ValueError("Podaj równocześnie --profile i --project albo pomiń oba.")
        if project is not None and (not isinstance(project, str) or not re.fullmatch(
                r"[\w.-]{1,48}", project)):
            raise ValueError("Nazwa projektu wymaga 1–48 liter, cyfr lub znaków _.-.")
        if type(ttl_days) is not int or not 1 <= ttl_days <= 365:
            raise ValueError("Ważność wpisów to od 1 do 365 dni.")
        self.ttl_days, self.clock = ttl_days, clock
        self.path = Path(path).absolute() if path is not None else None
        self.aliases = {a: t.line for a, t in aliases.items()}
        self.header = {"schema": "aim.chat.profile/1", "project": project,
                       "source": source_hash, "rules": RULE_ID}
        self._data = {**self.header, "items": [], "history": []}
        self._raw = _read(self.path) if self.path is not None else None
        if self._raw is not None:
            try:
                doc = json.loads(self._raw.decode("utf-8"))
                _require(type(doc) is dict and self._serialize(doc.get("profile")) == self._raw)
                data = doc["profile"]
                self._validate(data)
            except (TypeError, RecursionError, UnicodeError, KeyError, json.JSONDecodeError):
                raise ValueError("Nie można odczytać profilu czatu. Plik pozostał bez zmian.") from None
            self._data = data
            self.refresh()

    @staticmethod
    def _serialize(data):
        return encoded({"profile": data, "sha256": sha256(encoded(data)).hexdigest()}) + b"\n"

    def _validate(self, data):
        _require(type(data) is dict and set(data) == set(self.header) | {"items", "history"})
        if data["project"] != self.header["project"] or data["source"] != self.header["source"]:
            raise ValueError("Profil jest przypisany do innego projektu lub wersji planu.")
        _require(all(data[k] == v for k, v in self.header.items()))
        items, history = data["items"], data["history"]
        _require(type(items) is list and type(history) is list)
        _require(len(items) <= 1 + MAX_GRANTS + WIDTH - len(WORDS))
        _require(len(history) <= len(items) + 2 * MAX_CLOSED)
        active, seen, retired = {}, set(), set()
        for event in history:
            _require(type(event) is dict and set(event) == {"id", "kind", "at", "action"})
            eid, kind, at, action = (event[k] for k in ("id", "kind", "at", "action"))
            _require(_token(eid, 12) and isinstance(kind, str) and kind in KINDS and _time(at))
            _require(isinstance(action, str) and action in ACTIONS)
            if action == "accepted":
                _require(eid not in active and eid not in retired)
                active[eid] = (kind, at)
            else:
                _require(eid in active and active[eid][0] == kind)
                del active[eid]
                retired.add(eid)
        _require(len(active) == len(items) and len(retired) <= MAX_CLOSED)
        lessons, grants, defaults = [], 0, 0
        for eid, row in zip(active, items, strict=True):
            _require(type(row) is dict)
            kind, at = active[eid]
            fields = {"id", "kind", "at", "until", "version", "origin"}
            fields |= ({"topic", "line"} if kind == "default" else {"word", "label"})
            if kind == "lesson":
                fields.add("column")
            _require(set(row) == fields)
            _require(row["id"] == eid and row["kind"] == kind and _time(row["at"]) and
                     row["at"] == at and _time(row["until"]) and
                     DAY <= row["until"] - at <= 365 * DAY and (row["until"] - at) % DAY == 0)
            _require(row["origin"] == "operator" and _token(row["version"], 64))
            if kind == "default":
                defaults += 1
                _require(isinstance(row["topic"], str) and type(row["line"]) is int and
                         self.aliases.get(row["topic"]) == row["line"])
            else:
                word, label = row["word"], row["label"]
                _require(valid_word(word) and word not in self.aliases and word not in seen)
                _require(type(label) is int and 1 <= label <= len(SLOTS))
                seen.add(word)
                if kind == "lesson":
                    lessons.append((word, label, row["column"]))
                else:
                    grants += 1
        vocabulary(lessons)
        _require(defaults <= 1 and grants <= MAX_GRANTS)

    def now(self):
        stamp = int(self.clock())
        _require(_time(stamp))
        return stamp

    @property
    def scope(self):
        return self.header["project"] or "tylko ta sesja"

    def rows(self, kind=None):
        return tuple(r.copy() for r in self._data["items"] if kind is None or r["kind"] == kind)

    @property
    def history(self):
        return tuple(event.copy() for event in self._data["history"])

    @property
    def lessons(self):
        return tuple((r["word"], r["label"], r["column"]) for r in self.rows("lesson"))

    def proposal(self, kind, version, **fields):
        at = self.now()
        return dict(id=secrets.token_hex(6), kind=kind, at=at, until=at+self.ttl_days*DAY,
                    version=version, origin="operator", **fields)

    def refresh(self):
        if self.path is not None and _read(self.path) != self._raw:
            raise ValueError("Profil zmieniono poza sesją. Otwórz go ponownie.")
        at = self.now()
        expired = {r["id"] for r in self.rows() if r["until"] <= at}
        if expired:
            self.change(remove=expired, action="expired")
        return bool(expired)

    def change(self, *, add=None, remove=(), action="withdrawn"):
        """Jedna transakcja, także przy zastępowaniu wartości domyślnej."""
        at = self.now()
        items, history = [], list(self.history)
        for row in self.rows():
            if row["id"] in remove:
                history.append(dict(id=row["id"], kind=row["kind"], at=at, action=action))
            else:
                items.append(row)
        if add is not None:
            _require(add["at"] <= at < add["until"])
            items.append(add.copy())
            history.append(dict(id=add["id"], kind=add["kind"], at=add["at"], action="accepted"))
        # Najstarsze zakończone pary znikają razem. Wszystkie aktywne zgody zostają.
        closed = [e["id"] for e in history if e["action"] != "accepted"]
        discard = set(closed[:-MAX_CLOSED])
        data = {**self.header, "items": items,
                "history": [e for e in history if e["id"] not in discard]}
        self._validate(data)
        raw = self._serialize(data)
        _require(len(raw) <= MAX_FILE)
        if self.path is not None:
            _write(self.path, self._raw, raw)
        self._raw, self._data = raw, data

    def erase(self):
        if self.path is not None:
            _write(self.path, self._raw, None)
        self._raw = None
        self._data = {**self.header, "items": [], "history": []}
