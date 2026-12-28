"""AIM 21 declarations, offline fact reads and explicit document imports."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import json
import re
from tempfile import TemporaryDirectory

from aim_assistant20 import MANIFEST, Project, atomic, check, digest, encode, locked, read
import aim_sources19 as facts

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9-]{0,63}")
_KEY = re.compile(r"[A-Za-z_0-9][A-Za-z_0-9-]{0,79}")
_TOKEN = re.compile(r'(?P<space>\s+|#[^\r\n]*)|(?P<word>[A-Za-z_0-9][A-Za-z_0-9-]*)'
                    r'|(?P<string>"(?:[^"\\\r\n]|\\[^\r\n])*")|(?P<punct>[{}():,\[\]=])|(?P<bad>.)')
_RESERVED = {"field", "assistant", "scope", "goal", "fact", "day", "__proto__", "prototype", "constructor"}
_BUILTINS = set(facts.UNITS)


def _tokens(text):
    number = 1
    for m in _TOKEN.finditer(text):
        if m.lastgroup != "space":
            yield m.lastgroup, m[0], number
        number += m[0].count("\n")
    yield "end", "", number


class _Parser:
    def __init__(self, text):
        self.tokens = iter(_tokens(text))
        self.current = next(self.tokens)
        self.fields, self.goals = {}, {}
        self.scope = None
        self.types = {}

    def require(self, ok, message, line=None):
        check(ok, f"wiersz {line or self.current[2]}: {message}")

    def take(self, expected=None):
        kind, token, _ = self.current
        self.require(kind != "bad", f"Nieoczekiwany znak {token!r}.")
        if expected is not None:
            self.require(token == expected, f"Oczekiwano {expected!r}, otrzymano {token!r}.")
        self.require(kind != "end", "Nieoczekiwany koniec deklaracji.")
        self.current = next(self.tokens)
        return token

    def name(self, *, new=False):
        token = self.current[1]
        self.require(_IDENTIFIER.fullmatch(token) and token not in _RESERVED,
                     f"Niepoprawna lub zastrzeżona nazwa {token!r}.")
        if new:
            self.require(token not in self.fields and token not in self.goals and token not in _BUILTINS,
                         f"Powtórzona lub zastrzeżona nazwa {token!r}.")
        return self.take()

    def literal(self):
        self.require(self.current[0] == "string", "Oczekiwano tekstu w cudzysłowie.")
        line = self.current[2]
        try:
            value = json.loads(self.take())
        except ValueError as exc:
            raise ValueError(f"wiersz {line}: niepoprawne znaki w tekście.") from exc
        self.require(0 < len(value) <= 512 and value.isprintable() and value == value.strip(),
                     "Wymagany niepusty tekst bez skrajnych spacji, do 512 znaków.", line)
        return value

    def field(self, scope, line):
        self.require(not self.goals, "Zadeklaruj pola przed celami.", line)
        self.require(len(self.fields) < 64, "Zbyt wiele pól (maksymalnie 64).", line)
        if scope:
            self.require(self.scope is None, "Wymagane dokładnie jedno pole scope.", line)
        name = self.name(new=True)
        self.take(":")
        self.take("[")
        values = []
        while True:
            key = self.current[1]
            self.require(_KEY.fullmatch(key) and key not in {"__proto__", "prototype", "constructor"},
                         f"Oczekiwano klucza słownika pola {name}.")
            self.require(key.casefold() not in {v.casefold() for v in values}, f"Powtórzony klucz {key!r}.")
            self.require(len(values) < 128, f"Zbyt wiele wartości pola {name} (maksymalnie 128).")
            values.append(self.take())
            if self.current[1] != ",":
                break
            self.take(",")
        self.take("]")
        self.fields[name] = values
        if scope:
            self.scope = name

    def goal(self, line):
        self.require(self.scope, "Najpierw zadeklaruj scope.", line)
        self.require(len(self.goals) < 64, "Zbyt wiele celów (maksymalnie 64).", line)
        name = self.name(new=True)
        self.take(":")
        output = self.current[1]
        self.require(output in _BUILTINS or output in self.fields, f"Nieznany typ {output!r}.")
        self.take()
        label = self.literal()
        self.take("=")
        self.take("fact")
        self.take("(")
        intent = self.literal()
        self.require(self.types.setdefault(intent, output) == output,
                     f"Niezgodne typy celu źródłowego {intent!r}.", line)
        self.take(",")
        needs = [self.scope]
        if self.current[0] == "string":
            subject, kind = self.literal(), "literal"
        else:
            at = self.current[2]
            subject = self.name()
            if subject in self.fields:
                kind = "field"
                needs.append(subject)
            else:
                self.require(subject != name, "Cykl w odczycie celu.", at)
                self.require(subject in self.goals,
                             f"Nieznany klucz {subject!r}. Użyj pola lub wcześniejszego celu.", at)
                prev = self.goals[subject]
                self.require(prev["subject_kind"] != "goal", "Trzeci odczyt przekracza limit dwóch kroków.", at)
                self.require(prev["type"] in self.fields,
                             "Klucz z wcześniejszego celu wymaga typu wyliczeniowego field.", at)
                kind = "goal"
                needs.extend(prev["needs"])
        condition = None
        if self.current[1] == ",":
            self.take(",")
            at = self.current[2]
            condition = self.name()
            self.require(condition in self.fields, f"Nieznane pole warunku {condition!r}.", at)
            needs.append(condition)
        self.take(")")
        self.goals[name] = dict(type=output, label=label, intent=intent, subject=subject, subject_kind=kind,
                                condition=condition, needs=list(dict.fromkeys(needs)), line=line)

    def plan(self):
        self.take("assistant")
        name = self.name()
        self.take("{")
        while self.current[1] != "}":
            line = self.current[2]
            tag = self.take()
            if tag in ("scope", "field"):
                self.field(tag == "scope", line)
            elif tag == "goal":
                self.goal(line)
            else:
                self.require(False, f"Nieznana deklaracja {tag!r}.", line)
        self.require(self.scope, "Brak pola scope.")
        self.require(self.goals, "Brak deklaracji goal.")
        self.take("}")
        self.require(self.current[0] == "end", "Nieoczekiwana treść za końcem asystenta.")
        return dict(name=name, scope=self.scope, fields=self.fields, goals=self.goals)


def parse(text):
    check(isinstance(text, str) and len(text.encode("utf8")) <= facts.MAX_BYTES,
          "Program wymaga pliku tekstowego do 1 MiB.")
    return _Parser(text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")).plan()


def load(path):
    return parse(read(Path(path)).decode("utf8"))


def _unit(goal):
    return goal["type"] if goal["type"] in _BUILTINS else "text"


def _vocabulary(plan, goal, key):
    kind = goal["subject_kind"]
    if kind == "literal":
        return key == goal["subject"]
    name = goal["subject"] if kind == "field" else plan["goals"][goal["subject"]]["type"]
    return key in plan["fields"][name]


def _snapshot(path, *, scope=None):
    """Retain the exact source bytes used in a transaction, including checked absences."""
    raw = read(path)
    sources = path.parent / MANIFEST
    check(not sources.is_symlink(), "Manifest nie może być dowiązaniem.")
    if not sources.exists():
        return raw, None, {}
    manifest = read(sources)
    obj = facts._json(manifest)
    check(isinstance(obj, dict), "Niepoprawny manifest.")
    files = {}
    root = path.parent.resolve()
    for spec in facts._list(obj.get("sources"), "sources", maximum=32):
        file = facts._spec(spec, root)
        if scope is None or scope in spec["scopes"]:
            check(file != sources.resolve(), "Manifest nie może być źródłem.")
            if file.exists():
                files[spec["path"]] = read(file)
    return raw, manifest, files


def _stage(root, raw, files):
    manifest = root / MANIFEST
    for relative, data in files.items():
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as file:
            file.write(data)
    manifest.write_bytes(raw)
    return manifest


def _answer(decision, reason, **extra):
    return dict(decision=decision, reason=reason, value=None, unit=None, steps=[]) | extra


def _clarify(plan, field, reason="MISSING_FIELD", **extra):
    return _answer("CLARIFY", reason, missing_field=field, options=plan["fields"].get(field, []), **extra)


def resolve(path, goal, fields, *, day, today=None):
    """Each step sees the same private snapshot. Discard it if live bytes change."""
    path = Path(path)
    plan = load(path)
    check(isinstance(goal, str) and goal in plan["goals"], "Nieznany cel asystenta.")
    check(isinstance(fields, dict) and fields.keys() <= plan["fields"].keys(), "Nieznane pole odpowiedzi.")
    target = plan["goals"][goal]
    for name in target["needs"]:
        if fields.get(name) in (None, ""):
            return _clarify(plan, name)
        if fields[name] not in plan["fields"][name]:
            return _clarify(plan, name, "UNKNOWN_FIELD_VALUE")
    if day is None or day == "":
        return _clarify(plan, "day")
    day = facts._day(day)
    today = facts._day(today if today is not None else date.today().isoformat())
    scope = fields[plan["scope"]]
    snapshot = _snapshot(path, scope=scope)
    if parse(snapshot[0].decode("utf8")) != plan:
        return _answer("ASK", "SOURCE_CHANGED")
    if snapshot[1] is None:
        return _answer("ASK", "NO_SOURCES")
    chain = [goal] if target["subject_kind"] != "goal" else [target["subject"], goal]
    steps = []
    with TemporaryDirectory() as temp:
        manifest = _stage(Path(temp), snapshot[1], snapshot[2])
        checked = facts.review(manifest)
        for key in chain:
            current = plan["goals"][key]
            subject = current["subject"]
            if current["subject_kind"] == "goal":
                subject = steps[-1]["value"]
            elif current["subject_kind"] == "field":
                subject = fields[subject]
            condition = fields[current["condition"]] if current["condition"] else "?"
            row = facts.query(manifest, scope=scope, intent=current["intent"], subject=subject,
                              condition=condition, day=day, today=today)
            try:
                unchanged = _snapshot(path, scope=scope) == snapshot
            except (OSError, ValueError):
                unchanged = False
            if not unchanged:
                return _answer("ASK", "SOURCE_CHANGED")
            steps.append(dict(row, goal=key))
            conditional = any(c["scope"] == scope and c["intent"] == current["intent"]
                              and c["subject"] == subject and c["condition"] != "*"
                              for c in checked["claims"])
            if not current["condition"] and conditional:
                return _answer("ASK", "UNDECLARED_CONDITION", steps=steps)
            if row["decision"] == "CLARIFY":
                # All declared fields were supplied already. Re-asking here
                # would loop on a label the document cannot understand.
                return _answer("ASK", "CONDITION_MISMATCH", steps=steps)
            if row["decision"] != "HIT":
                return _answer(row["decision"], row["reason"], steps=steps)
            if row["unit"] != _unit(current):
                return _answer("ASK", "UNIT_MISMATCH", steps=steps)
            if current["type"] in plan["fields"] and row["value"] not in plan["fields"][current["type"]]:
                return _answer("ASK", "UNKNOWN_KEY", steps=steps)
    return _answer("HIT", "MATCH", value=steps[-1]["value"], unit=steps[-1]["unit"], steps=steps)


def _check_domain(plan, manifest, rows, *, adding=None):
    """Make implicit fallback impossible when the source has specific exceptions."""
    allowed_scopes = plan["fields"][plan["scope"]]
    for src in manifest["sources"]:
        check(set(src["scopes"]) <= set(allowed_scopes),
              f"Źródło {src['id']} wykracza poza scope {plan['scope']}.")
    for name, goal in plan["goals"].items():
        where = f"wiersz {goal['line']}, cel {name}"
        check(manifest["units"].get(goal["intent"]) == _unit(goal),
              f"{where}: brak jednostki {_unit(goal)} w sources.json.")
        condition = goal["condition"]
        if condition:
            labels = manifest.get("conditions", {}).get(goal["intent"])
            check(labels is not None,
                  f"{where}: dodaj conditions.{goal['intent']} w sources.json dla pola {condition}, "
                  "również wtedy, gdy wszystkie wpisy mają warunek *.")
            check(set(labels) == set(plan["fields"][condition]) - {"none"},
                  f"{where}: słownik warunków w sources.json jest niezgodny z polem {condition}.")
    for row in rows:
        ident = row["id"]
        candidates = [goal for goal in plan["goals"].values() if goal["intent"] == row["intent"]]
        check(candidates or row["source_id"] != adding,
              f"Wpis {ident}: brak celu dla {row['intent']!r} w asystencie.")
        if not candidates:
            continue
        matching = [goal for goal in candidates if _vocabulary(plan, goal, row["subject"])]
        check(matching, f"wiersz {candidates[0]['line']}, wpis {ident}: nieznany klucz {row['subject']!r}.")
        for goal in matching:
            where = f"wiersz {goal['line']}, wpis {ident}"
            if row["condition"] != "*":
                condition = goal["condition"]
                check(condition, f"{where}: podaj pole warunku jako trzeci argument fact.")
                check(row["condition"] in plan["fields"][condition],
                      f"{where}: warunek spoza pola {condition}.")
            if goal["type"] in plan["fields"]:
                check(row["value"] == "!cancel" or row["value"] in plan["fields"][goal["type"]],
                      f"{where}: wartość {row['value']!r} spoza słownika {goal['type']}.")


def _records(raw, suffix):
    return facts._csv_rows(raw) if suffix == ".csv" else facts._json_rows(raw)


def _diagnose(plan, specs, files):
    """Enrich a rejected table field with the claim and declaration location."""
    for spec in specs.get("sources", []):
        if not isinstance(spec, dict) or not isinstance(spec.get("path"), str):
            continue
        name = spec["path"]
        if name not in files or Path(name).suffix not in (".csv", ".json"):
            continue
        for row, _ in _records(files[name], Path(name).suffix):
            try:
                facts._validate(row, spec, specs["units"])
                _check_domain(plan, specs, [dict(row, source_id=spec["id"])])
            except facts.SourceError as exc:
                line = next((g["line"] for g in plan["goals"].values() if g["intent"] == row["intent"]), "?")
                raise ValueError(f"wiersz {line}, wpis {row['id']}: {exc}") from exc


def _inspect(plan, manifest, data, files, *, adding=None):
    try:
        report = facts.review(manifest)
    except facts.SourceError:
        if isinstance(data.get("units"), dict):
            _diagnose(plan, data, files)
        raise
    for state in report["sources"]:
        check(state["state"] in ("READ", "UNCONFIRMED_CLAIM"),
              f"Źródło {state['source_id']}: {state['state']}. Sprawdź plik i skrót.")
    _check_domain(plan, data, report["claims"], adding=adding)
    return report


def validate(path):
    """Type-check an assistant against a fixed copy of its local sources."""
    path = Path(path)
    snapshot = _snapshot(path)
    plan = parse(snapshot[0].decode("utf8"))
    if snapshot[1] is None:
        return dict(plan=plan, ready=False, review=None,
                    warnings=["Brak sources.json. Dodaj plik za pomocą aim assistant add-source."])
    data = facts._json(snapshot[1])
    with TemporaryDirectory() as temp:
        manifest = _stage(Path(temp), snapshot[1], snapshot[2])
        report = _inspect(plan, manifest, data, snapshot[2])
    warnings = [f"Niepotwierdzony tekst {s['source_id']}. Użyj aim sources review."
                for s in report["sources"] if s["state"] != "READ"]
    if not report["sources"]:
        warnings.append("Brak dokumentów w sources.json.")
    check(_snapshot(path) == snapshot, "Projekt zmienił się podczas sprawdzania.")
    return dict(plan=plan, ready=not warnings, warnings=warnings, review=report)


def _schema(plan):
    units, conditions = {}, {}
    for goal in plan["goals"].values():
        intent = goal["intent"]
        units[intent] = _unit(goal)
        if goal["condition"]:
            options = [v for v in plan["fields"][goal["condition"]] if v != "none"]
            previous = conditions.setdefault(intent, options)
            check(set(previous) == set(options),
                  f"wiersz {goal['line']}: niezgodne pola warunku dla {intent}.")
    return units, conditions


def _preview(path, source_id, file, scopes, rank, days):
    facts._id(source_id)
    facts._rank(rank)
    check(type(days) is int and 1 <= days <= 365, "Okres ważności to 1…365 dni.")
    check(file.suffix in (".csv", ".json"), "Dodaj lokalną tabelę CSV albo JSON.")
    raw = read(file)
    snapshot = _snapshot(path)
    script, old, files = snapshot
    plan = parse(script.decode("utf8"))
    units, conditions = _schema(plan)
    data = facts._json(old) if old is not None else dict(version=19, units=units, sources=[])
    if old is not None:
        with TemporaryDirectory() as temp:
            initial = _stage(Path(temp), old, files)
            previous = facts.review(initial)
        check(all(s["state"] == "READ" for s in previous["sources"]),
              "Najpierw odtwórz brakujące pliki i potwierdź teksty bieżącego projektu.")
    else:
        previous = {"claims": []}
    for key, unit in units.items():
        check(data["units"].setdefault(key, unit) == unit, f"Niezgodny typ dla celu {key}.")
    for key, choices in conditions.items():
        data.setdefault("conditions", {}).setdefault(key, choices)
    if scopes is None:
        found = set()
        for i, (row, _) in enumerate(_records(raw, file.suffix)):
            check(i < facts.MAX_ROWS, "Przekroczono limit wpisów.")
            found.add(row["scope"])
        scopes = sorted(found)
    else:
        check(isinstance(scopes, (tuple, list)) and all(isinstance(s, str) for s in scopes),
              "Wymagana lista zakresów.")
        scopes = list(scopes)
    check(scopes and set(scopes) <= set(plan["fields"][plan["scope"]]),
          "Brak zakresu lub zakres spoza deklaracji scope.")
    current = next((s for s in data["sources"] if s["id"] == source_id), None)
    if current:
        check(Path(current["path"]).suffix in (".csv", ".json"),
              "Nie można zastąpić zatwierdzonego tekstu tabelą.")
    today = date.today()
    sha = digest(raw)
    name = "source-" + sha + file.suffix
    source = dict(id=source_id, path=name, scopes=scopes, rank=rank, sha256=sha,
                  checked=today.isoformat(), expires=(today + timedelta(days=days)).isoformat())
    if current:
        source["can_replace"] = current.get("can_replace", [])
        data["sources"][data["sources"].index(current)] = source
    else:
        data["sources"].append(source)
    proposal = encode(data)
    updated = files | {name: raw}
    with TemporaryDirectory() as temp:
        candidate = _stage(Path(temp), proposal, updated)
        report = _inspect(plan, candidate, data, updated, adding=source_id)
    check(all(s["state"] == "READ" for s in report["sources"]),
          "Zmiana wpływa na zatwierdzoną prozę. Sprawdź słownik i ponownie zatwierdź teksty.")

    def values(review):
        return {r["id"]: {c: r[c] for c in facts.COLUMNS}
                for r in review["claims"] if r["source_id"] == source_id}

    before, after = values(previous), values(report)
    check(after, "Dokument nie zawiera wpisów.")
    changes = [dict(id=k, before=before.get(k), after=after.get(k))
               for k in sorted(before.keys() | after.keys()) if before.get(k) != after.get(k)]
    view = dict(source_id=source_id, previous=current, source=source, sha256=sha,
                checked=source["checked"], expires=source["expires"],
                rows=list(after.values()), changes=changes)
    confirm = digest(encode([digest(script), digest(old) if old is not None else None,
                            {k: digest(v) for k, v in files.items()}, digest(proposal), view]))[:20]
    return view, confirm, snapshot, raw, proposal


def add_source(path, source_id, file, *, scopes=None, rank=1, days=7, confirm=None):
    """Import an immutable CSV/JSON copy. Only a confirmed manifest can activate it."""
    path, file = Path(path), Path(file)
    view, code, snapshot, raw, proposal = _preview(path, source_id, file, scopes, rank, days)
    if confirm is None:
        return dict(view, saved=False, confirm=code, token=code)
    check(code == confirm, "Nieaktualne potwierdzenie. Powtórz podgląd źródła.")
    with locked(path.parent):
        check(_snapshot(path) == snapshot and read(file) == raw, "Zmiana podczas podglądu źródła.")
        copy = path.parent / view["source"]["path"]
        if not copy.exists():
            with copy.open("xb") as stream:
                stream.write(raw)
        check(read(copy) == raw, "Plik docelowy ma inną zawartość.")
        check(_snapshot(path) == snapshot and read(file) == raw, "Dane zmieniły się podczas zapisu.")
        atomic(path.parent / MANIFEST, proposal)
    return dict(view, saved=True, confirm=None, token=None)


_PRIVATE = ".aim-migrated.json"


def _migration_plan(project, manifest, report):
    """Only public routing labels and literal keys belong in the generated program."""
    def string(value):
        return json.dumps(value, ensure_ascii=False)

    def fresh(preferred):
        while preferred in taken:
            preferred += "_"
        taken.add(preferred)
        return preferred

    warnings = []
    taken = set(project.routes)
    scope = fresh("grupa")
    fields = [f"    scope {scope}: [{', '.join(project.scopes)}]"]
    goals = []
    for name, route in project.routes.items():
        check(_IDENTIFIER.fullmatch(name) and name not in _RESERVED | _BUILTINS,
              f"Cel {name!r} nie jest nazwą AIM. Utwórz kopię ustawień i nadaj celowi inną nazwę.")
        intent, subject = route["intent"], route["subject"]
        unit = manifest["units"].get(intent)
        check(unit in _BUILTINS, f"Określ w sources.json jednostkę celu {intent!r}.")
        relevant = [row for row in report["claims"] if row["intent"] == intent and row["subject"] == subject]
        conditions = sorted({row["condition"] for row in relevant} - {"*"})
        argument = ""
        if conditions:
            all_conditions = sorted({row["condition"] for row in report["claims"]
                                     if row["intent"] == intent} - {"*"})
            options = manifest.get("conditions", {}).get(intent, all_conditions)
            check(all(_KEY.fullmatch(v) for v in options),
                  f"Cel {name}: przepisz warunki na klucze AIM, a następnie ponów migrację.")
            key = fresh(f"warunek_{len(goals)+1}")
            fields.append(f"    field {key}: [{', '.join([*options, 'none'])}]")
            argument = ", " + key
            warnings.append(f"Cel {name} wymaga jawnego pola {key}. Wartość none oznacza brak wyjątku.")
        missing = [v for v in project.scopes if not any(row["scope"] == v for row in relevant)]
        if missing:
            warnings.append(f"Cel {name} nie ma wpisu w zakresach: {', '.join(missing)}.")
        goals.append(f'    goal {name}: {unit} {string(route["label"])} = '
                     f'fact({string(intent)}, {string(subject)}{argument})')
    source = "\n".join(["assistant Migracja {", *fields, "", *goals, "}", ""])
    return source, warnings


def _migration_preview(directory):
    from aim_assistant20 import SETTINGS, _records

    project = Project(directory, creating=True)
    path = project.root / SETTINGS
    snapshot = _snapshot(path)
    _, original, files = snapshot
    check(original is not None, "W projekcie brakuje sources.json.")
    reserved = {"assistant.aim", MANIFEST, "lexicon.json", _PRIVATE, SETTINGS, "memory.aimzip"}
    check(all(name.split("/")[0].lower() not in reserved for name in files),
          "Ścieżka źródła koliduje z plikiem projektu. Nadaj plikowi inną nazwę.")
    data = facts._json(original)
    with TemporaryDirectory() as temp:
        report = facts.review(_stage(Path(temp), original, files))
    check(all(s["state"] == "READ" for s in report["sources"]),
          "Najpierw odtwórz brakujące źródła i zatwierdź teksty przez aim sources review.")
    source, warnings = _migration_plan(project, data, report)
    plan = parse(source)
    _, dictionaries = _schema(plan)
    modified = False
    for intent, labels in dictionaries.items():
        if intent not in data.get("conditions", {}):
            data.setdefault("conditions", {})[intent] = labels
            warnings.append(f"Uzupełniono conditions.{intent} w kopii sources.json.")
            modified = True
    if modified:
        original = encode(data)
        with TemporaryDirectory() as temp:
            report = facts.review(_stage(Path(temp), original, files))
        check(all(s["state"] == "READ" for s in report["sources"]),
              "Dodaj słowniki conditions do kopii projektu AIM 20 i ponownie zatwierdź teksty przed migracją.")
    _check_domain(plan, data, report["claims"])
    if not project.raw:
        warnings.append("Brak memory.aimzip. Można przenieść wyłącznie wzorce z assistant.json.")
    today = date.today().isoformat()
    for spec in report["sources"]:
        if not spec["checked"] <= today <= spec["expires"]:
            warnings.append(f"Źródło {spec['source_id']} nie ma aktualnego sprawdzenia.")
    private = dict(version=21, program_sha256=digest(source.encode("utf8")), scopes={})
    counts = {}
    for scope in project.scopes:
        project.student(scope)  # verify both stored weights and dictionary before importing
        goals, guards = {}, []
        for record in _records(project.config, project.state, scope):
            if record["intent"] is None:
                guards.append(record["text"])
            else:
                goals.setdefault(record["intent"], []).append(record["text"])
        private["scopes"][scope] = dict(goals=goals, guards=guards)
        counts[scope] = sum(len(items) for items in goals.values())
    private_raw = encode(private)
    check(len(private_raw) <= facts.MAX_BYTES, "Lekcje przekraczają 1 MiB. Podziel projekt przed migracją.")
    warnings.append("Nowy katalog zawiera kopie źródeł i prywatne aktywne pytania według zakresu. "
                    "Historia, skrzynka, wagi i adresy usług pozostają w starym projekcie.")
    writes = {**files, MANIFEST: original, "assistant.aim": source.encode("utf8"),
              "lexicon.json": encode(dict(forms={}, goals={}, guards=[])), _PRIVATE: private_raw}
    view = dict(saved=False, source=source, plan=plan, warnings=warnings, lessons=counts,
                files=sorted(writes), program="assistant.aim")
    check(Project(project.root, creating=True).revision == project.revision and _snapshot(path) == snapshot,
          "Projekt zmienił się w czasie migracji. Ponów podgląd.")
    revision = digest(encode([project.revision, digest(snapshot[0]), digest(snapshot[1])]))
    return view, writes, revision


def migrate(project_dir, *, output=None, confirm=None):
    """Preview an AIM 20 project. Copy only explicitly named, validated inputs."""
    directory = Path(project_dir).resolve()
    view, writes, revision = _migration_preview(directory)
    if output is None:
        check(confirm is None, "Potwierdzenie wymaga wskazania nowego katalogu.")
        return dict(view, token=None)
    dest = Path(output).absolute()
    check(not dest.is_symlink() and not dest.exists(), "Katalog docelowy musi być nowy.")
    check(dest.parent.is_dir(), "Katalog nadrzędny musi istnieć.")
    dest = dest.resolve()
    check(not dest.is_relative_to(directory), "Wybierz nowy katalog poza projektem AIM 20.")
    hashes = {k: digest(v) for k, v in writes.items()}
    code = digest(encode([revision, str(directory), str(dest), hashes, view]))[:20]
    if confirm is None:
        return dict(view, output=str(dest), token=code)
    check(confirm == code, "Nieaktualne potwierdzenie. Ponów podgląd migracji.")
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "project"
        stage.mkdir()
        for name, raw in writes.items():
            copy = stage / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            with copy.open("xb") as file:
                file.write(raw)
        validate(stage / "assistant.aim")
        view2, files2, revision2 = _migration_preview(directory)
        check(view2 == view and writes == files2 and revision2 == revision,
              "Projekt zmienił się w trakcie zapisu. Ponów podgląd.")
        check(stage.resolve().parent == Path(temp).resolve() and not dest.exists() and not dest.is_symlink(),
              "Katalog docelowy jest zajęty.")
        stage.rename(dest)
    return dict(view, output=str(dest), saved=True, token=None)


def _private_data(path):
    plan = load(path)
    file = path.parent / _PRIVATE
    if not file.exists() and not file.is_symlink():
        return None, None
    raw = read(file)
    data = facts._json(raw)
    facts._object(data, ("version", "program_sha256", "scopes"))
    check(data["version"] == 21 and data["program_sha256"] == digest(read(path)),
          "Lekcje dotyczą innego programu. Sprawdź plik źródłowy lub ponów migrację.")
    check(isinstance(data["scopes"], dict) and set(data["scopes"]) == set(plan["fields"][plan["scope"]]),
          "Zakresy lekcji nie odpowiadają programowi.")
    for lexicon in data["scopes"].values():
        facts._object(lexicon, ("goals", "guards"))
        goals = lexicon["goals"]
        check(isinstance(goals, dict) and goals.keys() <= plan["goals"].keys(),
              "Nieznany cel lekcji po migracji.")
        for items in [*goals.values(), lexicon["guards"]]:
            check(isinstance(items, list) and all(isinstance(t, str) and t.strip()
                  and t.isprintable() and len(t) <= 512 for t in items), "Nieprawidłowa lekcja po migracji.")
    return data, raw


def private_lexicon(path, scope):
    """CLI only. Never merge these exact questions into a public dictionary."""
    empty = dict(goals={}, guards=[])
    if not scope:
        return empty
    data, _ = _private_data(Path(path))
    return empty if data is None else data["scopes"].get(scope, empty)


def forget_migrated(path, scope, text, *, confirm=None):
    """Remove a positive migrated question from one scope of this copy only."""
    from aim_semantic20 import normalize
    path = Path(path)
    data, raw = _private_data(path)
    check(data is not None and scope in data["scopes"], "Brak przeniesionych lekcji w tym zakresie.")
    goals = data["scopes"][scope]["goals"]
    target = normalize(text)
    found = [(key, item) for key, items in goals.items() for item in items if normalize(item) == target]
    check(len(found) == 1, "Nie znaleziono jednej dodatniej lekcji do usunięcia.")
    key, item = found[0]
    code = digest(encode(["forget", digest(raw), scope, key, item]))[:20]
    if confirm is None:
        return dict(saved=False, scope=scope, goal=key, token=code)
    check(code == confirm, "Nieaktualne potwierdzenie. Ponów podgląd usuwania.")
    with locked(path.parent):
        check(_private_data(path)[1] == raw, "Lekcje zmieniły się w trakcie operacji.")
        goals[key].remove(item)
        if not goals[key]:
            del goals[key]
        atomic(path.parent / _PRIVATE, encode(data))
    return dict(saved=True, scope=scope, goal=key, token=None)
