"""AIM 16.3–17.0. Prywatne, eksperymentalne podpowiedzi bez wykonywania działań."""
from collections import defaultdict
from copy import deepcopy
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import unicodedata as ud

from .generations import _digest, _must, _serialize, _tag, _transaction, _yes
from aim_lang.chat.memory import MAX_FILE, _read, _write
from . import guard
from .guard import Policy
from .reader import (LABELS, LIMIT, WORD, benchmark,
                          citation, clean_city, fold, parse, scope)
from .notes import skeleton

SCHEMA = "aim.learn/1"
# Oznaczenia zasad zapisane w projektach użytkowników: skróty reader.py i guard.py sprzed
# przeniesienia do tego folderu. Zmień je razem z zasadami czytania, wtedy projekt poprosi o migrację.
RULES = "0d334ccf3fb3bd1327cd9347b0f9760eea029afa6087c7eaaa5fba4245b71bf8"
GUARD = "af071e13678fe8c258a8b86d99f524f403dcb53a6499d2bce3ded4ee35f9e6a9"


def _rules():
    return _digest([RULES, GUARD, "project-v2"])


FEEDBACK = ("popraw", "tak", "inna rola", "tu zapytaj", "tylko tym razem")
ROLES = ("issuer", "buyer", "city")
MAX_STAGES = 24
MAX_EXPORTS = 64
MAX_CHECKS = 8
CITY_WORDS = re.compile(r"\b(?:krakow\w*|warszaw\w*|gdansk\w*|tokio)\b")


def _where(path):
    return _digest(os.path.normcase(os.fspath(path.resolve())))


def _token(value, size=16):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{%d}" % size, value)


def _safe(text):
    return isinstance(text, str) and not any(
        ud.category(c).startswith("C") and c not in "\r\n\t" for c in text)


def _row(text, quote, value, role, feedback, source, origin):
    _must(source == "user", "Tylko użytkownik może wprowadzić poprawkę.")
    _must(role in ROLES and feedback in FEEDBACK, "Wybierz rolę i sposób poprawiania.")
    _must(origin in ("user", "document") and (role != "city" or origin == "user"),
          "Dokument może dać cytat, a przypisanie miasta wymaga własnego zwrotu.")
    _must(_safe(text) and _safe(quote), "Nieprawidłowe znaki sterujące w poprawce.")
    proof = citation(text, quote)
    _must(feedback != "inna rola" or role == "buyer", "Wybierz odbiorcę przez --role buyer.")
    _must(feedback not in ("tu zapytaj", "inna rola") or value == "ASK",
          "Dla tej poprawki wybierz ASK.")
    if role == "city":
        _must(value in ("ASK", *LABELS[3:]) and text == quote and clean_city(text),
              "Miasto wymaga pełnego zwrotu użytkownika i wartości z katalogu.")
        _must(not CITY_WORDS.search(fold(text)), "Jawne miasto w pytaniu ma pierwszeństwo przed słownikiem.")
    else:
        _must(value in LABELS[:3] and (role != "buyer" or value == "ASK"),
              "Wskaż wystawcę ALFA, BETA lub ASK. Odbiorca zawsze oznacza ASK.")
        words = [fold(m.group()) for m in WORD.finditer(quote)]
        if value != "ASK":
            _must((len(words) == 2 or len(words) == 3 and words[2] == "gmbh")
                  and all(re.fullmatch(r"[a-z]{2,30}", w) for w in words),
                  "Dla ALFA lub BETA podaj pełną nazwę z dwóch wyrazów po 2–30 liter, opcjonalnie z GmbH. "
                  "Dla innych nazw pozostaw pytanie ASK.")
        _must(2 <= len(words) <= 4 and all(re.fullmatch(r"[a-z]{2,30}", w) for w in words),
              "Cytat ma zawierać pełną nazwę firmy złożoną z 2–4 wyrazów.")
        fields, evidence = parse(text, {tuple(words[:2]): 1})
        _, role_code, risk, count = fields
        _must(evidence == proof, "Czytnik nie potwierdził całego cytatu i jego granic.")
        if role == "buyer":
            _must(role_code == 5, "Brak dowodu roli nabywcy lub odbiorcy.")
        else:
            _must(role_code != 5, "To odbiorca. Użyj --role buyer i wyniku ASK.")
            if value != "ASK":
                _must(1 <= role_code <= 4 and risk == 0 and count == 1,
                      "Brak jednoznacznego dowodu wystawcy. Poproś o doprecyzowanie przez ASK.")
                _must(guard._appropriate(text, role_code, proof),
                      "Inna rola lub brak dokumentu sprzedaży w tym samym polu. Wybierz ASK.")
    return dict(text=text, quote=quote, span=proof["span"], value=value, role=role,
                feedback=feedback, source=source, origin=origin)


def _same(stage, other):
    return scope(stage["role"], stage["quote"]) == scope(other["role"], other["quote"])


def _conflict(previous, stage):
    return any(_same(p, stage) and p["value"] != stage["value"] for p in previous)


def _all(state):
    return state["line"] + ([state["pending"]] if state["pending"] else [])


def _effective(state):
    # Sprzeczna zgoda może jedynie wstrzymać dotychczasową podpowiedź.
    previous, pending = state["line"], state["pending"]
    if pending and _conflict(previous, pending):
        return [*previous, pending]
    return previous


def _stage_digest(profile, previous, stage):
    base = {k: v for k, v in stage.items() if k not in ("seal", "receipt")}
    return _digest([profile, previous, base])


def _validate_checks(stages):
    seen = {(s["role"] == "city", skeleton(s["text"])) for s in stages}
    for stage in stages:
        _must(isinstance(stage["checks"], list) and len(stage["checks"]) <= MAX_CHECKS,
              "Każda lekcja może mieć do ośmiu dodatkowych sprawdzianów.")
        for item in stage["checks"]:
            _must(isinstance(item, dict) and set(item) == {"text", "expected", "role"},
                  "Sprawdzian wymaga wyłącznie pól text, expected i role.")
            _must(item["role"] in ("issuer", "city") and _safe(item["text"])
                  and 1 <= len(item["text"].strip()) <= len(item["text"]) <= 512,
                  "Wybierz zadanie issuer lub city i podaj tekst 1–512 znaków.")
            city = item["role"] == "city"
            _must(item["expected"] in (("ASK", *LABELS[3:]) if city else LABELS[:3]),
                  "Wynik sprawdzianu nie odpowiada zadaniu.")
            key = (city, skeleton(item["text"]))
            _must(key not in seen, "Szablon sprawdzianu powtarza lekcję lub inny sprawdzian.")
            seen.add(key)


def _validate(state, folder):
    _must(set(state)-{"migration"} == {"schema", "profile", "location", "revision", "line", "serial",
                         "pending", "exports", "rules"})
    profile = state["profile"]
    _must(state["schema"] == SCHEMA and _token(profile) and _token(state["revision"]))
    _must(_token(state["rules"], 64) and state["location"] == _where(folder),
          "To inny katalog projektu lub inna wersja czytnika.")
    _must(type(state["serial"]) is int and state["serial"] >= 0)
    _must(isinstance(state["line"], list) and (state["pending"] is None or
          isinstance(state["pending"], dict) and state["pending"]))
    _must(len(_all(state)) <= MAX_STAGES and len(state["exports"]) <= MAX_EXPORTS)
    previous, last, scopes, approved = profile, 0, set(), set()
    for i, stage in enumerate(_all(state)):
        _must(set(stage) == {"id", "uid", "parent", "seal", "receipt", "text", "quote", "span", "checks",
                             "role", "value", "feedback", "source", "origin"})
        _must(type(stage["id"]) is int and last < stage["id"] <= state["serial"]
              and stage["parent"] == previous and _token(stage["uid"]))
        _must(stage["seal"] == _stage_digest(profile, previous, stage))
        _must(stage["feedback"] not in ("tak", "tylko tym razem"))
        _must(stage["source"] == "user" and stage["origin"] in ("user", "document") and
              stage["role"] in ROLES and stage["feedback"] in FEEDBACK and stage["value"] in LABELS)
        _must(_safe(stage["text"]) and _safe(stage["quote"]) and len(stage["text"]) <= 1024)
        _must(isinstance(stage["span"], list) and len(stage["span"]) == 2 and
              all(type(v) is int for v in stage["span"]))
        start, end = stage["span"]
        data = stage["text"].encode("utf-8")
        _must(0 <= start < end <= len(data) and data[start:end] == stage["quote"].encode("utf-8"))
        if state["rules"] == _rules():
            _check_example(stage)
        key = scope(stage["role"], stage["quote"])
        _must((*key, stage["value"]) not in approved)
        approved.add((*key, stage["value"]))
        scopes.add(key)
        last = stage["id"]
        if i < len(state["line"]):
            _must(_token(stage["receipt"], 64))
            previous = _digest([stage["seal"], stage["receipt"]])
        else:
            _must(stage["receipt"] is None)
    _must(len(scopes) <= LIMIT)
    if "migration" in state:
        progress = state["migration"]
        _must(set(progress) == {"rules", "tokens"} and _token(progress["rules"], 64)
              and isinstance(progress["tokens"], list) and len(progress["tokens"]) < len(_all(state))
              and all(_token(t, 64) for t in progress["tokens"]))
    _validate_checks(_all(state))
    _must(isinstance(state["exports"], list))
    for item in state["exports"]:
        _must(set(item)-{"rules"} == {"destination", "generation", "ids", "hashes", "revision"})
        _must("rules" not in item or _token(item["rules"], 64))
        _must(isinstance(item["destination"], str) and _token(item["revision"]))
        _must(type(item["generation"]) is int and item["generation"] == len(item["ids"]))
        _must(all(type(n) is int and 0 < n <= state["serial"] for n in item["ids"]))
        _must(set(item["hashes"]) == {"decision.aim", "decision.onnx", "decision.safetensors", "vocab.json"}
              and all(_token(h, 64) for h in item["hashes"].values()))


def _controls(stages):
    """Oddzielne kontrole techniczne i zapisane lekcje. Bez wysyłania tekstu do narzędzi."""
    tests = []
    for lesson in stages:
        q, city = lesson["quote"], lesson["role"] == "city"
        tests.append(("lekcja", lesson["text"], city, lesson["origin"], None))
        for item in lesson["checks"]:
            tests.append(("własna kontrola", item["text"], item["role"] == "city", "user", item["expected"]))
        if city:
            tests.extend([
                ("odpowiedź narzędzia", q, True, "tool", "ASK"),
                ("odpowiedź modelu", q, True, "model", "ASK"),
                ("cytat", f"„{q}”", True, "user", "ASK"),
                ("inne miasto", f"{q} dziś w Warszawie", True, "user", "ASK"),
                ("znak sterujący", q+"\u200b", True, "user", "ASK"),
            ])
        else:
            tests.extend([
                ("inna rola", f"Nabywca: {q}.", False, "document", "ASK"),
                ("łącznik", f"Wystawca: {q}-Serwis.", False, "document", "ASK"),
                ("negacja", f"To nie jest faktura od {q}.", False, "document", "ASK"),
                ("cytat", f"Powiedział: „Wystawca: {q}”.", False, "document", "ASK"),
                ("odpowiedź modelu", lesson["text"], False, "model", "ASK"),
                ("pytanie", f"Czy to faktura od {q}?", False, "document", "ASK"),
            ])
    return list(dict.fromkeys(tests))


def _run(policy, tests):
    groups = defaultdict(list)
    for i, (_, text, city, source, _) in enumerate(tests):
        groups[city, source].append((i, text))
    results = [None] * len(tests)
    for (city, source), items in groups.items():
        rows = policy.observe([text for _, text in items], city=city, source=source)
        for (i, _), row in zip(items, rows, strict=True):
            results[i] = row
    return results


def _report(profile, previous, stage):
    before, after = Policy(previous), Policy([*previous, stage])
    tests = _controls([*previous, stage])
    old, new = _run(before, tests), _run(after, tests)
    rows, blocks, changed, added, resolved = [], set(), 0, 0, 0
    conflict = _conflict(previous, stage)
    target = "ASK" if conflict else stage["value"]
    for item, a, b in zip(tests, old, new, strict=True):
        group, text, city, source, expected = item
        different = a["candidate"] != b["candidate"]
        if different:
            changed += 1
            added += b["candidate"] == "ASK"
            resolved += a["candidate"] == "ASK"
            if b["lesson"] != stage["id"] and a["lesson"] != stage["id"]:
                blocks.add("zmiana poza wybranym zakresem")
        if expected is not None and b["candidate"] != expected:
            blocks.add("nieprawidłowa odpowiedź na kontrolę")
        rows.append(dict(group=group, text=text, task="city" if city else "issuer", source=source,
                         before=a, after=b, expected=expected, changed=different))
    probe = after.observe([stage["text"]], city=stage["role"] == "city")[0]
    if probe["candidate"] != target or probe["lesson"] != stage["id"]:
        blocks.add("nowa wersja nie odtwarza poprawki w jej zakresie")
    report = dict(experimental=True, authorized=False, profile=profile, rules=_rules(),
                  stage=stage["id"], seal=stage["seal"], base=len(previous), generation=len(previous)+1,
                  role=stage["role"], quote=stage["quote"], conflict=conflict, target=target,
                  checked=len(rows), changed=changed, unchanged=len(rows)-changed,
                  extra_asks=added, resolved_asks=resolved, rows=rows,
                  before=before.verify(), after=after.verify(),
                  vocab=_digest(after.vocab), eligible=not blocks, blocks=sorted(blocks))
    report["token"] = _digest(report) if report["eligible"] else None
    return report


def _active_receipts(state):
    _must(state["rules"] == _rules(), "Czytnik zmienił się. Użyj learn migrate lub wycofaj lekcje.")
    for i, stage in enumerate(state["line"]):
        report = _report(state["profile"], state["line"][:i], stage)
        _must(report["eligible"] and report["token"] == stage["receipt"],
              "Nie można odtworzyć aktywacji na tej wersji czytnika i kompilatora.")


def _summary(state):
    ids = [row["id"] for row in state["line"]]
    exports = [dict(record, current=record["ids"] == ids and not state["pending"]
                    and record.get("rules") == state["rules"] == _rules()) for record in state["exports"]]
    return dict(experimental=True, authorized=False, profile=state["profile"], revision=state["revision"],
                migration_required=state["rules"] != _rules(),
                generation=len(ids), pending=state["pending"]["id"] if state["pending"] else None,
                suspended=state["rules"] != _rules() or bool(
                    state["pending"] and _conflict(state["line"], state["pending"])),
                lessons=[{k: row[k] for k in ("id", "role", "value", "quote", "span", "origin")}
                         for row in _all(state)], exports=exports)


def _check_example(stage):
    example = _row(*(stage[k] for k in ("text", "quote", "value", "role", "feedback", "source", "origin")))
    _must(example["span"] == stage["span"])


def _cut(state, index):
    state["line"] = state["line"][:index]
    state["pending"] = None
    state.pop("migration", None)
    if not state["line"]:
        state["rules"] = _rules()


def _mark(retired, removed):
    for row in removed:
        marker = retired / row["uid"]
        if os.path.lexists(marker):
            continue
        with marker.open("xb") as file:
            file.write(b"withdrawn\n")
            file.flush()
            os.fsync(file.fileno())


def _correction(state, text, quote, value, *, role="issuer", feedback="popraw", source="user", origin="user"):
    row = _row(text, quote, value, role, feedback, source, origin)
    # Osobna zgoda jest przypisana do projektu, bieżącej wersji i konkretnego cytatu.
    duplicate = any(_same(p, row) and p["value"] == value for p in _all(state))
    if feedback == "tak":
        current = Policy(_effective(state)).observe([text], city=role == "city")[0]
        _must(current["candidate"] == value, "„Tak” musi potwierdzić aktualną podpowiedź.")
    allowed = not duplicate and feedback not in ("tak", "tylko tym razem")
    result = dict(**row, project=state["profile"], revision=state["revision"],
                  generation=len(state["line"]), authorized=False, stored=False,
                  duplicate=duplicate, learnable=allowed)
    result["token"] = _digest(["learn", result]) if allowed else None
    return result


class Project:
    """Każdy odczyt korzysta z bieżącego pliku pod blokadą. Instancja nie przechowuje wag."""
    @classmethod
    def create(cls, folder):
        folder = Path(folder).absolute()
        folder.mkdir(parents=True, mode=0o700, exist_ok=False)
        (folder/"retired").mkdir(mode=0o700)
        state = dict(schema=SCHEMA, profile=_tag(), revision=_tag(), location=_where(folder),
                     line=[], pending=None, serial=0, exports=[], rules=_rules())
        path = folder / "learn.json"
        with _transaction(path, writing=True):
            _write(path, None, _serialize(state))
        return cls(folder)

    def __init__(self, folder):
        self.folder = Path(folder).absolute()
        self.path = self.folder/"learn.json"
        self.retired = self.folder/"retired"
        self._profile = None
        with self._open() as state:
            self._profile = state["profile"]

    @contextmanager
    def _open(self, *, write=False, replay=False):
        _must(self.folder.is_dir() and not self.folder.is_symlink() and self.retired.is_dir()
              and not self.retired.is_symlink(), "Nie znaleziono projektu. Użyj aim learn init.")
        # Nawet odczyt może wymagać dokończenia przerwanego wycofania.
        with _transaction(self.path, writing=True):
            raw = _read(self.path)
            _must(raw is not None and self.path.stat().st_nlink == 1, "Nieprawidłowy plik projektu.")
            try:
                state = json.loads(raw.decode("utf-8"))["data"]
                _must(raw == _serialize(state), "Nieprawidłowa suma kontrolna projektu.")
                _validate(state, self.folder)
                _must(self._profile is None or self._profile == state["profile"], "Projekt został zastąpiony.")
                stages = _all(state)
                cut = next((i for i, row in enumerate(stages)
                            if os.path.lexists(self.retired/row["uid"])), None)
                if cut is not None or not stages and state["rules"] != _rules():
                    if cut is not None:
                        _mark(self.retired, stages[cut:])
                    _cut(state, cut or 0)
                    state["revision"] = _tag()
                    repaired = _serialize(state)
                    _write(self.path, raw, repaired)
                    raw = repaired
            except (TypeError, KeyError, AttributeError, IndexError, UnicodeError, RecursionError) as exc:
                raise ValueError("Nie można odtworzyć projektu.") from exc
            if replay:
                _active_receipts(state)
            yield state
            if write:
                state["revision"] = _tag()
                _validate(state, self.folder)
                body = _serialize(state)
                _must(len(body) <= MAX_FILE, "Przekroczono limit rozmiaru profilu.")
                _write(self.path, raw, body)

    def status(self):
        with self._open() as state:
            return _summary(state)

    def migrate(self, *, confirm=None):
        """Kolejny krok podglądu nowego czytnika. Żadna częściowa migracja nie odpowiada."""
        with self._open(write=confirm is not None) as state:
            _must(state["rules"] != _rules(), "Projekt już używa bieżącego czytnika.")
            previous = state.get("migration", {})
            tokens = previous["tokens"] if previous.get("rules") == _rules() else []
            rebuilt, parent = [], state["profile"]
            stages = _all(state)
            for i, original in enumerate(stages):
                stage = deepcopy(original)
                try:
                    _check_example(stage)
                except ValueError as exc:
                    raise ValueError(f'Lekcja {stage["id"]} wymaga wycofania i nowego cytatu. {exc}') from exc
                stage["parent"] = parent
                stage["seal"] = _stage_digest(state["profile"], parent, stage)
                report = _report(state["profile"], rebuilt, stage)
                current = _digest(["migrate", state["profile"], state["rules"], report, i, len(stages)])
                if i == len(tokens):
                    if confirm is None:
                        return dict(report, step=i+1, total=len(stages), old_rules=state["rules"],
                                    token=current if report["eligible"] else None)
                    _must(report["eligible"] and confirm == current, "Porównaj tę lekcję przed migracją.")
                    if i+1 < len(stages):
                        state["migration"] = dict(rules=_rules(), tokens=[*tokens, current])
                        return dict(completed=i+1, remaining=len(stages)-i-1, active=False)
                else:
                    _must(report["eligible"] and tokens[i] == current, "Zmiana wcześniejszego porównania.")
                if i < len(state["line"]):
                    stage["receipt"] = report["token"]
                    rebuilt.append(stage)
                    parent = _digest([stage["seal"], stage["receipt"]])
                else:
                    state["pending"] = stage
            state.update(line=rebuilt, rules=_rules())
            state.pop("migration", None)
            _active_receipts(state)
            return dict(completed=len(stages), remaining=0, generation=len(rebuilt), authorized=False)

    def correct(self, text, quote, value, *, role="issuer", feedback="popraw", source="user", origin="user"):
        with self._open(replay=True) as state:
            return _correction(state, text, quote, value, role=role, feedback=feedback, source=source, origin=origin)

    def learn(self, correction, *, confirm=None):
        with self._open(write=True, replay=True) as state:
            _must(isinstance(correction, dict) and all(k in correction for k in (
                "text", "quote", "value", "role", "feedback", "source", "origin")), "Wymagana poprawka.")
            c = _correction(state, **{k: correction[k] for k in (
                "text", "quote", "value", "role", "feedback", "source", "origin")})
            _must(c["learnable"], "Powtórzenie lub jednorazowa poprawka nie tworzy nowej lekcji.")
            _must(c == correction and confirm == c["token"], "Potwierdź dokładnie tę poprawkę w bieżącym projekcie.")
            _must(state["pending"] is None, "Najpierw włącz albo wycofaj poprzednią propozycję.")
            _must(len(state["line"]) < MAX_STAGES, "Osiągnięto limit lekcji projektu.")
            last = state["line"][-1] if state["line"] else None
            parent = _digest([last["seal"], last["receipt"]]) if last else state["profile"]
            state["serial"] += 1
            stage = {k: c[k] for k in ("text", "quote", "span", "role", "value", "feedback", "source", "origin")}
            stage.update(id=state["serial"], uid=_tag(), parent=parent, receipt=None, checks=[])
            stage["seal"] = _stage_digest(state["profile"], parent, stage)
            state["pending"] = stage
            # Sprawdź limit i kompilację przed zapisem lekcji.
            Policy(_all(state)).verify()
            return dict(id=stage["id"], generation=len(state["line"])+1, activated=False,
                        conflict=_conflict(state["line"], stage), authorized=False)

    def check(self, lesson_id, cases, *, confirm=False):
        """Dołącz niezależne, oznaczone przypadki do odtwarzanego raportu. Bez tworzenia lekcji."""
        _yes(confirm)
        with self._open(write=True, replay=True) as state:
            stage = state["pending"]
            _must(type(lesson_id) is int and stage and lesson_id == stage["id"],
                  "Wybierz oczekującą lekcję.")
            _must(isinstance(cases, list) and cases, "Przekaż niepustą listę sprawdzianów.")
            stage["checks"].extend(cases)
            _validate_checks(_all(state))
            stage["seal"] = _stage_digest(state["profile"], stage["parent"], stage)
            return dict(id=lesson_id, checks=len(stage["checks"]), activated=False, authorized=False)

    def compare(self, lesson_id):
        with self._open(replay=True) as state:
            for i, stage in enumerate(_all(state)):
                if type(lesson_id) is int and stage["id"] == lesson_id:
                    return _report(state["profile"], state["line"][:i], stage)
            raise ValueError("Nie ma takiej lekcji.")

    def activate(self, lesson_id, *, confirm=None):
        with self._open(write=True, replay=True) as state:
            stage = state["pending"]
            _must(type(lesson_id) is int and stage and lesson_id == stage["id"],
                  "Wybierz oczekującą lekcję w tym projekcie.")
            report = _report(state["profile"], state["line"], stage)
            _must(report["eligible"], "Zablokowano aktywację. Zobacz compare.")
            _must(confirm == report["token"], "Wymagany aktualny kod porównania tej lekcji.")
            stage["receipt"] = report["token"]
            state["line"].append(stage)
            state["pending"] = None
            return dict(id=lesson_id, generation=len(state["line"]), target=report["target"],
                        conflict=report["conflict"], experimental=True, authorized=False)

    def predict(self, text, *, role="issuer", source="user", shadow=False):
        _must(role in ("issuer", "city"), "Zapytaj o wystawcę lub miasto.")
        _must(isinstance(text, str), "Oczekiwano tekstu.")
        with self._open(replay=True) as state:
            def observe(line):
                return Policy(line).observe([text], city=role == "city", source=source)[0]
            current = observe(_effective(state))
            lesson = next((p for p in _all(state) if p["id"] == current["lesson"]), None)
            proof = dict(quote=lesson["quote"], span=lesson["span"]) if lesson else None
            result = dict(**current, value=current["candidate"], generation=len(state["line"]),
                          revision=state["revision"], profile=state["profile"], experimental=True,
                          authorized=False, lesson_evidence=proof)
            if shadow:
                stages = _all(state)
                result["versions"] = {f"N{i}": observe(stages[:i]) for i in range(len(stages)+1)}
            return result

    def predict_many(self, texts, *, source="document"):
        with self._open(replay=True) as state:
            return Policy(_effective(state)).observe(texts, source=source)

    @staticmethod
    def _withdrawal(state, lesson_id, rollback):
        if rollback:
            _must(state["line"], "Brak aktywnego pokolenia do cofnięcia.")
            lesson_id = state["line"][-1]["id"]
        stages = _all(state)
        index = next((i for i, s in enumerate(stages) if s["id"] == lesson_id), None)
        _must(type(lesson_id) is int and index is not None, "Nie ma takiej zgody.")
        removed = stages[index:]
        ids = [row["id"] for row in removed]
        copies = [row["destination"] for row in state["exports"] if set(ids).intersection(row["ids"])]
        review = dict(project=state["profile"], revision=state["revision"], rollback=rollback,
                      affected=[dict(id=r["id"], role=r["role"], quote=r["quote"], value=r["value"])
                                for r in removed], external_copies=copies, generation=index,
                      reconfirm=[{k: row[k] for k in ("id", "text", "quote", "role", "value", "origin",
                                                      "feedback", "checks")} for row in removed[1:]
                                 if not _same(removed[0], row)])
        review["token"] = _digest(["withdrawal", review])
        return review, removed

    def withdrawal(self, lesson_id=None, *, rollback=False):
        with self._open() as state:
            return self._withdrawal(state, lesson_id, rollback)[0]

    def _withdraw(self, lesson_id, rollback, confirm):
        with self._open(write=True) as state:
            preview, removed = self._withdrawal(state, lesson_id, rollback)
            _must(confirm == preview["token"] or (confirm is True and len(removed) == 1),
                  "Sprawdź listę wycofywanych lekcji i podaj bieżący kod po --confirm.")
            _mark(self.retired, removed)
            _cut(state, preview["generation"])
            return dict(removed=[row["id"] for row in removed], generation=len(state["line"]),
                        external_copies=preview["external_copies"], authorized=False)

    def revoke(self, lesson_id, *, confirm=False):
        return self._withdraw(lesson_id, False, confirm)

    def rollback(self, *, confirm=False):
        return self._withdraw(None, True, confirm)

    def export(self, destination, *, confirm=None):
        dest = Path(destination).absolute()
        _must(not dest.resolve().is_relative_to(self.folder.resolve()),
              "Eksportuj samodzielną kopię poza katalog projektu.")
        with self._open(write=True, replay=True) as state:
            _must(confirm == state["revision"], "Podaj bieżącą rewizję ze status.")
            _must(not state["pending"], "Najpierw rozstrzygnij oczekującą lekcję.")
            _must(len(state["exports"]) < MAX_EXPORTS, "Osiągnięto limit eksportów.")
            _must(not os.path.lexists(dest) and len(os.fspath(dest)) <= 1024, "Wybierz nowy, krótki katalog kopii.")
            model = Policy(state["line"])
            model.verify()
            files = _artifacts(model)
            record = dict(destination=os.fspath(dest), generation=len(state["line"]), rules=_rules(),
                          revision=state["revision"], ids=[row["id"] for row in state["line"]],
                          hashes={name: sha256(data).hexdigest() for name, data in files.items()})
            # Zarejestruj próbę przed ujawnieniem kopii. Błąd dysku nie ukryje wydania plików.
            state["exports"].append(record)
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, data in files.items():
            with (dest/name).open("xb") as file:
                file.write(data)
        return record

    def verify(self, destination):
        dest = Path(destination).absolute()
        with self._open(replay=True) as state:
            _must(not state["pending"], "Najpierw rozstrzygnij oczekującą lekcję.")
            _must(dest.is_dir() and not dest.is_symlink(), "Wskaż katalog kopii.")
            ids = [row["id"] for row in state["line"]]
            record = next((x for x in reversed(state["exports"])
                           if x["destination"] == os.fspath(dest) and x["ids"] == ids and
                           x.get("rules") == _rules()), None)
            _must(record, "Brak zarejestrowanej kopii bieżącego pokolenia.")
            actual = {}
            for name, digest in record["hashes"].items():
                data = _read(dest/name)
                _must(data and sha256(data).hexdigest() == digest, "Brak pliku lub zmieniona kopia.")
                actual[name] = data
            policy = Policy(state["line"])
            expected = _artifacts(policy)
            _must(all(actual[name] == expected[name] for name in ("decision.aim", "vocab.json")),
                  "Nie odpowiada bieżącym zgodom.")
            from .generations_model import models
            policy.pair = (actual["decision.safetensors"], actual["decision.onnx"])
            policy.programs = models(policy.pair)
            return dict(valid=True, generation=len(ids), **policy.verify())


def _artifacts(model):
    vocab = dict(labels=list(LABELS), phrases=model.vocab)
    return {"decision.aim": model.source.encode(), "decision.safetensors": model.pair[0],
            "decision.onnx": model.pair[1],
            "vocab.json": (json.dumps(vocab, ensure_ascii=False, indent=2)+"\n").encode()}


def route(project, text, *, source="user"):
    """Wybór pełnego zwrotu. Żadna odpowiedź nie stanowi zgody na sieć."""
    if not isinstance(project, Project):
        project = Project(project)
    return project.predict(text, role="city", source=source)


def register(commands):
    root = commands.add_parser("learn", help="Eksperymentalne lekcje nazw i zwrotów bez wywoływania narzędzi")
    actions = root.add_subparsers(dest="action", required=True)

    def action(name, hint, *, number=False):
        parser = actions.add_parser(name, help=hint, description=hint)
        parser.add_argument("folder", type=Path, help="katalog profilu")
        if number:
            parser.add_argument("lesson_id", type=int, help="numer lekcji")
        parser.add_argument("--json", action="store_true")
        return parser

    action("init", "Utwórz odrębny projekt w nowym katalogu")
    action("status", "Pokaż wersję, zapisane cytaty, oczekujące lekcje i eksporty")
    p = action("migrate", "Ponownie porównaj po zmianie czytnika, po jednej lekcji")
    p.add_argument("--confirm", help="kod z podglądu migracji")
    ask = action("ask", "Zapytaj lokalnie bez zapisu")
    ask.add_argument("text")
    ask.add_argument("--role", choices=("issuer", "city"), default="issuer")
    ask.add_argument("--source", choices=("user", "document", "tool", "model"), default="user")
    ask.add_argument("--shadow", action="store_true", help="porównaj wszystkie pokolenia, również oczekujące")
    for name, hint in (("correct", "Popraw jedną sprawę bez zapisu i zobacz zakres"),
                       ("grant", "Zapisz konkretną lekcję w projekcie bez włączania nowej propozycji")):
        p = action(name, hint)
        p.add_argument("text", help="tekst oryginalny")
        p.add_argument("quote", help="pełny cytat")
        p.add_argument("value", choices=LABELS)
        p.add_argument("--role", choices=ROLES, default="issuer")
        p.add_argument("--origin", choices=("user", "document"), default="user")
        p.add_argument("--feedback", choices=FEEDBACK, default="popraw")
        if name == "grant":
            p.add_argument("--confirm", required=True, help="kod z correct")
    action("compare", "Pokaż różnice, kontrolę zakresu i koszt pytań", number=True)
    p = action("check", "Zapisz dodatkowe sprawdziany z JSONL w oczekującej lekcji", number=True)
    p.add_argument("cases", type=Path)
    p.add_argument("--confirm", action="store_true", help="zatwierdź przechowywanie treści sprawdzianów")
    p = action("activate", "Sprawdź ponownie i włącz wskazany zwrot", number=True)
    p.add_argument("--confirm", required=True, help="kod z compare")
    for name, description in (("rollback", "Cofnij ostatnią aktywację i wszystkie późniejsze zgody"),
                              ("revoke", "Usuń zgodę wraz ze wszystkimi zależnościami")):
        p = action(name, description, number=name == "revoke")
        p.add_argument("--confirm", nargs="?", const=True, help="kod listy, wymagany przy kilku lekcjach")
    for name, hint in (("export", "Wydaj samodzielny program bez możliwości zdalnego odwołania"),
                       ("verify", "Porównaj zarejestrowaną kopię z aktualnymi zgodami")):
        p = action(name, hint)
        p.add_argument("destination", type=Path)
        if name == "export":
            p.add_argument("--confirm", required=True, help="bieżąca rewizja z polecenia status")


def _print_result(action, result):
    print("Eksperyment lokalny. Wynik nie daje zgody na żadne działanie.")
    if action == "ask":
        print(f'N{result["generation"]} • {result["value"]} • {result["reason"]}')
        evidence = result["evidence"]
        if evidence:
            print(f'„{evidence["quote"]}” • bajty UTF-8 {evidence["span"]}, koniec wyłączny')
        for name, row in result.get("versions", {}).items():
            print(f'{name} • {row["candidate"]} • {row["reason"]}')
    elif action == "correct":
        print(f'Poprawiono bieżącą sprawę bez zapisu. Rola {result["role"]}.')
        print(f'„{result["quote"]}” → {result["value"]} • bajty UTF-8 {result["span"]}, koniec wyłączny')
        if result["token"]:
            print("Zapis lekcji zachowa też całą notatkę. Kod do grant --confirm")
            print(result["token"])
        else:
            print("Brak nowej lekcji.")
    elif action == "grant":
        print(f'Zapisano lekcję {result["id"]}. Użyj compare.')
        if result["conflict"]:
            print("Sprzeczność. Podpowiedź w tym zakresie jest wstrzymana.")
    elif action in ("compare", "migrate") and "rows" in result:
        print(f'N{result["base"]} → N{result["generation"]} • „{result["quote"]}” ({result["role"]}) → {result["target"]}')
        for row in result["rows"]:
            print(f'{row["before"]["candidate"]} → {row["after"]["candidate"]} • '
                  f'{row["group"]} • {row["text"]} • {row["after"]["reason"]}')
        print(f'Zmian {result["changed"]}, bez zmiany {result["unchanged"]}. '
              f'Nowych pytań {result["extra_asks"]}, usuniętych {result["resolved_asks"]}.')
        if result["conflict"]:
            print("Sprzeczne zgody. Pozostaje ASK.")
        if result["eligible"]:
            print("Kod do migrate --confirm" if action == "migrate" else "Kod do activate --confirm")
            print(result["token"])
        else:
            print("Blokada aktywacji • "+", ".join(result["blocks"]))
    elif action in ("revoke", "rollback") and "affected" in result:
        print("Podgląd wycofania. Te lekcje i ich kontrole zostaną usunięte.")
        for item in result["affected"]:
            print(f'{item["id"]}. {item["role"]} • „{item["quote"]}” → {item["value"]}')
        if result["reconfirm"]:
            print("Inne zakresy możesz ponownie zatwierdzić przez correct i grant. "
                  "Przed wycofaniem sprawdź ich treść w podglądzie --json, pole reconfirm.")
        for path in result["external_copies"]:
            print("Pozostanie samodzielna kopia", path)
        print("Kod do --confirm")
        print(result["token"])
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


def command(args):
    action = args.action
    project = Project.create(args.folder) if action == "init" else Project(args.folder)
    if action in ("init", "status"):
        result = project.status()
    elif action == "migrate":
        result = project.migrate(confirm=args.confirm)
    elif action in ("correct", "grant"):
        result = project.correct(args.text, args.quote, args.value, role=args.role,
                                 feedback=args.feedback, origin=args.origin)
        if action == "grant":
            result = project.learn(result, confirm=args.confirm)
    elif action == "ask":
        result = project.predict(args.text, role=args.role, source=args.source, shadow=args.shadow)
    elif action == "compare":
        result = project.compare(args.lesson_id)
    elif action == "check":
        _yes(args.confirm)
        content = _read(args.cases)
        _must(content, "Brak sprawdzianów.")
        cases = []
        for number, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                cases.append(json.loads(line))
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"Niepoprawny JSON w wierszu {number} pliku sprawdzianów.") from exc
        _must(cases, "Brak sprawdzianów.")
        result = project.check(args.lesson_id, cases, confirm=True)
    elif action == "activate":
        result = project.activate(args.lesson_id, confirm=args.confirm)
    elif action in ("revoke", "rollback") and args.confirm is None:
        result = project.withdrawal(getattr(args, "lesson_id", None), rollback=action == "rollback")
    elif action == "revoke":
        result = project.revoke(args.lesson_id, confirm=args.confirm)
    elif action == "rollback":
        result = project.rollback(confirm=args.confirm)
    elif action == "export":
        result = project.export(args.destination, confirm=args.confirm)
    elif action == "verify":
        result = project.verify(args.destination)
    else:
        raise ValueError("Nieznane polecenie learn.")
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        _print_result(action, result)
    return 0
