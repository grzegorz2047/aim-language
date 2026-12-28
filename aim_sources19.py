"""Source manifests, field-level evidence and a four-outcome AIM decision.

A structured file is read in its entirety. Free text requires explicit approval
of all fields and absences at a specific revision. No network calls.
"""
from __future__ import annotations

import csv
from datetime import date
from graphlib import TopologicalSorter, CycleError
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

from aim_sources19_model import decide, policy_pair


class SourceError(ValueError):
    """Malformed inputs are distinct from an ordinary ASK decision."""


COLUMNS = ("id", "scope", "intent", "subject", "condition", "start", "end", "value", "unit", "replaces")
KEY = ("scope", "intent", "subject")
UNITS = ("days", "date", "PLN", "bool", "text")
MAX_BYTES = 1 << 20
MAX_ROWS = 1000
OUTCOMES = (("ASK", "NO_CLAIM"), ("HIT", "MATCH"), ("CLARIFY", "MISSING_FIELD"),
            ("CONFLICT", "DIFFERENT_VALUES"), ("ASK", "CANCELLED"))


def _check(ok, message):
    if not ok:
        raise SourceError(message)


def _string(s, field, *, empty=False):
    _check(isinstance(s, str) and len(s) <= 512 and (empty or s)
           and s == s.strip() and s.isprintable(), f"Niepoprawne pole {field}.")
    return s


def _id(s):
    _check(isinstance(s, str) and re.fullmatch(r"[a-zA-Z0-9._-]{1,80}", s), "Niepoprawny identyfikator.")
    return s


def _hash(s):
    _check(isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s), "Niepoprawny skrót SHA-256.")
    return s


def _rank(rank):
    _check(type(rank) is int and 0 <= rank <= 127, "Ranga poza zakresem 0..127.")
    return rank


def _day(s, *, empty=False):
    if empty and s == "":
        return s
    try:
        if isinstance(s, str) and date.fromisoformat(s).isoformat() == s:
            return s
    except ValueError:
        pass
    raise SourceError("Oczekiwano poprawnej daty YYYY-MM-DD.")


def _interval(start, end):
    _day(start, empty=True)
    _day(end, empty=True)
    _check(not end or start <= end, "Koniec przed początkiem obowiązywania.")


def _active(item, day, condition):
    return (item["start"] <= day and (not item["end"] or day <= item["end"])
            and (condition == "?" or item["condition"] in ("*", condition)))


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def _span(raw, a, b):
    return {"span": [a, b], "quote": raw[a:b].decode("utf8")}


def evaluate_prepared(case):
    """Benchmark only. Trust human-prepared roles and check their literal excerpts.

    Reads only the question key, day, documents, claims and checked absences.
    No expected answers, labels or case identifiers go into the decision.
    """
    day = _day(case["dzien"])
    docs = {}
    for doc in case["dokumenty"]:
        name = _string(doc["id"], "id dokumentu")
        raw = doc["tekst"].encode("utf8")
        _check(name not in docs and sha256(raw).hexdigest() == doc["sha256"],
               "Powtórzony dokument lub niespójny skrót.")
        docs[name] = (raw, _rank(doc["ranga"]), doc["sha256"])

    def result(code, reason, **fields):
        return dict(kod=code, powod=reason, dokumenty=[], wartosc="", dowody=[], maska=0) | fields

    if any(field not in case for field in ("twierdzenia", "klucz_pytania", "dokumenty_bez_faktu")):
        return result("ASK", "UNCONFIRMED_CLAIM")
    key = case["klucz_pytania"]
    condition = key["warunek"]
    covered = set(case["dokumenty_bez_faktu"])
    ready = []
    for t in case["twierdzenia"]:
        name = t["dokument"]
        _check(name in docs, "Nieznany dokument.")
        raw, rank, digest = docs[name]
        a, b = t["zakres_bajtow"]
        _check(t["dokument_sha256"] == digest and 0 <= a < b <= len(raw)
               and raw[a:b] == t["cytat"].encode("utf8"), "Niezgodne miejsce lub wersja cytatu.")
        _interval(t["od"], t["do"])
        covered.add(name)
        k = t["klucz"]
        fact = dict(value=t["wartosc"], start=t["od"], end=t["do"],
                    rank=rank, condition=k["warunek"], source_id=name,
                    evidence=dict(source_id=name, source_sha256=digest, claim_id=t["id"],
                                  **_span(raw, a, b)))
        if ((k["cel"], k["przedmiot"]) == (key["cel"], key["przedmiot"])
                and _active(fact, day, condition)):
            ready.append(fact)
    if covered != docs.keys():
        return result("ASK", "UNREAD_SOURCE")
    if len(ready) > 4:
        return result("ASK", "TOO_MANY_CLAIMS")
    code, mask, winners = decide(ready, condition == "?")
    answer, reason = OUTCOMES[code]
    return result(answer, reason, maska=mask, dowody=[w["evidence"] for w in winners],
                  dokumenty=sorted({w["source_id"] for w in winners}) if code in (1, 3) else [],
                  wartosc=winners[0]["value"] if code == 1 else "",
                  warunki=sorted({w["condition"] for w in winners} - {"*"}))


def _json(raw):
    def pairs(items):
        obj = dict(items)
        _check(len(items) == len(obj), "Powtórzony klucz JSON.")
        return obj

    def reject(s):
        raise SourceError("Niedozwolona liczba w JSON.")

    try:
        obj = json.loads(raw.decode("utf8"), object_pairs_hook=pairs, parse_float=reject,
                         parse_constant=reject)
        json.dumps(obj, ensure_ascii=False).encode("utf8")
        return obj
    except SourceError:
        raise
    except (ValueError, RecursionError) as exc:
        raise SourceError("Niepoprawny JSON UTF-8.") from exc


def _object(obj, required, extra=()):
    _check(isinstance(obj, dict) and set(required) <= obj.keys() <= set(required) | set(extra),
           "Wymagane pola: " + ", ".join(sorted(required)) + ". Sprawdź również nadmiarowe pola.")


def _list(items, name, maximum=MAX_ROWS):
    _check(isinstance(items, list) and len(items) <= maximum, f"Niepoprawna lista {name}, limit {maximum}.")
    return items


def _read(path):
    _check(path.is_file(), f"Źródło {path.name} nie jest zwykłym plikiem.")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    _check(len(raw) <= MAX_BYTES, f"Plik {path.name} przekracza 1 MiB.")
    try:
        raw.decode("utf8")
    except UnicodeError as exc:
        raise SourceError(f"Plik {path.name} wymaga UTF-8.") from exc
    return raw


def _key(row):
    return tuple(_string(row[f], f) for f in KEY)


def _validate(row, source, units):
    _id(row["id"])
    scope, intent, _ = _key(row)
    for field in COLUMNS[4:]:
        _string(row[field], field, empty=field in ("start", "end", "replaces"))
    _check(scope in source["scopes"], "Twierdzenie spoza zakresu wydawcy.")
    _check(row["condition"] not in ("?", "none"), "Zastrzeżona nazwa warunku w źródle.")
    _interval(row["start"], row["end"])
    value, unit = row["value"], row["unit"]
    _check(units.get(intent) == unit, "Niepoprawna rola lub jednostka dla wskazanego celu.")
    if value != "!cancel":
        if unit == "date":
            _day(value)
        elif unit == "PLN":
            _check(re.fullmatch(r"(?:0|[1-9][0-9]*)\.[0-9]{2}", value), "Wymagana kwota np. 12.30.")
        elif unit == "days":
            _check(re.fullmatch(r"(?:0|[1-9][0-9]*)", value), "Wymagana całkowita liczba dni.")
        elif unit == "bool":
            _check(value in ("true", "false"), "Wymagana wartość true lub false.")
    for ref in row["replaces"].split():
        name, _, digest = ref.partition("@")
        try:
            _id(name)
            _hash(digest)
        except SourceError as exc:
            raise SourceError(f"{row['id']} · replaces {ref} · {exc}") from exc


def _field(row, name, raw, start, end):
    return {"value": row[name], **_span(raw, start, end)}


def _csv_rows(raw):
    # A row and its cells have separate byte ranges. Python's CSV reader decodes
    # escaped quotes. The token scan is on bytes to keep original UTF-8 offsets.
    cell = re.compile(rb'(?:"(?:[^"]|"")*"|[^,"\r\n]*)(?:,|$)')
    first = True
    for line in re.finditer(rb"[^\r\n]+", raw):
        try:
            values = next(csv.reader([line[0].decode("utf8")], strict=True))
        except csv.Error as exc:
            raise SourceError("Niepoprawny wiersz CSV. Użyj jednego wiersza na twierdzenie.") from exc
        if first:
            _check(tuple(values) == COLUMNS, "Wymagany nagłówek " + ",".join(COLUMNS))
            first = False
            continue
        _check(len(values) == len(COLUMNS), "Niepoprawna liczba kolumn CSV.")
        row = dict(zip(COLUMNS, values))
        fields = {}
        pos = 0
        for name in COLUMNS:
            m = cell.match(line[0], pos)
            _check(m, "Niepoprawny cudzysłów w CSV.")
            a, b = line.start() + pos, line.start() + m.end() - int(m[0].endswith(b","))
            fields[name] = _field(row, name, raw, a, b)
            pos = m.end()
        yield row, {**_span(raw, *line.span()), "fields": fields}
    _check(not first, "Pusty CSV bez nagłówka.")


def _json_rows(raw):
    # Only a flat array of string dictionaries is accepted. Object order is
    # preserved, so each decoded value can be bound to one original JSON token.
    rows = _list(_json(raw), "wiersze JSON")
    tokens = re.finditer(rb'"(?:\\.|[^"\\])*"|[{}]', raw)
    for row in rows:
        _object(row, COLUMNS)
        _check(all(isinstance(v, str) for v in row.values()), "Wartości wiersza JSON muszą być tekstem.")
        a = next(tokens).start()
        fields = {}
        for name in row:
            next(tokens)  # key
            fields[name] = _field(row, name, raw, *next(tokens).span())
        yield row, {**_span(raw, a, next(tokens).end()), "fields": fields}


_MONTHS = "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia".split()
_DATE_TOKEN = re.compile(
    r"(?<!\w)(?:([0-9]{4}-[0-9]{2}-[0-9]{2})|([0-9]{1,2})\s+("
    + "|".join(_MONTHS) + r")\s+([0-9]{4}))(?!\w)", re.IGNORECASE)
_AMOUNT_TOKEN = re.compile(r"(?<![\w.,+\-−])((?:0|[1-9][0-9]*))(?:[.,]([0-9]{1,2}))?(?![\w+-]|[.,][0-9])")


def _literal(quote, value, unit):
    """Match one datum, preserving the original Polish wording in the evidence."""
    if unit == "date" and value != "!cancel":
        dates = []
        for iso, d, month, year in _DATE_TOKEN.findall(quote):
            if not iso:
                iso = f"{year}-{_MONTHS.index(month.lower()) + 1:02}-{int(d):02}"
            dates.append(iso)
        return dates == [value]
    if unit in ("PLN", "days") and value != "!cancel":
        # Polish thousands groups use a space, NBSP or narrow NBSP. Never
        # interpret the prefix of 1 000 zł as an independent amount of 1 zł.
        quote = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", quote)
        if re.search(r"\d\s+\d|[+\-−]\s*\d", quote):
            return False
        amounts = []
        for whole, fraction in _AMOUNT_TOKEN.findall(quote):
            if unit == "PLN":
                amounts.append(whole + "." + fraction.ljust(2, "0"))
            elif fraction:
                return False
            else:
                amounts.append(whole)
        return amounts == [value]
    return re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", quote)


def _quantity_context(text, start, quote, unit):
    """Refuse a fragment hiding a range, currency subdivision or business-day qualifier."""
    if unit not in ("PLN", "days"):
        return
    digits = [i for i, char in enumerate(quote) if char.isdigit()]
    if not digits:
        return
    before = text[:start + digits[0]].rstrip()
    after = text[start + digits[-1] + 1:].lstrip()
    _check(not re.search(r"\d\s*[/⁄:÷–—−\-+]\s*$", before)
           and not re.match(r"[/⁄:÷–—−\-+]\s*\d", after),
           "Ułamek lub zakres nie jest pojedynczą wartością.")
    if unit == "PLN":
        _check(not re.match(r"(?:zł(?:ote|otych)?|pln)\.?\s*(?:i\s+)?\d+\s*(?:gr|grosz)", after, re.I),
               "Podaj kwotę z groszami jako jedną wartość dziesiętną lub pełny tekst.")
    else:
        _check(not re.match(r"(?:dni|dnia|dzień)\s+robocz", after, re.I),
               "Dni robocze wymagają osobnego celu tekstowego.")


def _locate(text, quote, name, unit=None):
    """Match complete words and numbers, never '6 zł' inside '16 zł'."""
    _check(isinstance(quote, str), f"Brak cytatu dla pola {name}.")
    _string(quote.replace("\u00a0", " ").replace("\u202f", " "), f"proof.{name}")
    left = r"(?<!\w)" if quote[0].isalnum() else ""
    right = r"(?!\w)" if quote[-1].isalnum() else ""
    if quote[0].isdigit():
        left = r"(?<![\w+\-−.,])"
    if quote[-1].isdigit():
        right = r"(?!\w|[.,][0-9])"
    hits = re.finditer(left + re.escape(quote) + right, text)
    match = next(hits, None)
    _check(match and next(hits, None) is None, f"Brak jednoznacznego cytatu dla {name}.")
    if name == "value":
        _quantity_context(text, match.start(), quote, unit)
        if quote[0].isdigit():
            before = text[:match.start()].rstrip()
            _check(not re.search(r"(?:\d[.,]?|[+\-−])$", before),
                   "Cytat zaczyna się w środku liczby lub pomija znak.")
        if quote[-1].isdigit():
            after = text[match.end():].lstrip()
            _check(not re.match(r"[.,]?\d", after), "Cytat kończy się w środku liczby.")
    return len(text[:match.start()].encode("utf8"))


def _text_rows(raw, source):
    # The author supplies the meanings and unique literal excerpts. Approval
    # binds them to the complete document, including negative evidence.
    text = raw.decode("utf8")
    for spec in _list(source.get("claims", []), "claims"):
        _object(spec, (*COLUMNS, "proof"))
        row = {k: _string(spec[k], k, empty=True) for k in COLUMNS}
        proof = spec["proof"]
        _object(proof, COLUMNS[1:])
        fields = {}
        for name, quote in proof.items():
            value = row[name]
            if not value or (name == "condition" and value == "*"):
                _check(quote is None, f"Pole {name} bez wartości wymaga null w proof.")
                fields[name] = {"value": value, "span": None, "quote": None}
                continue
            a = _locate(text, quote, name, row["unit"])
            if name in ("start", "end", "value"):
                kind = row["unit"] if name == "value" else "date"
                _check(_literal(quote, value, kind), f"Wskaż jednoznaczny cytat dla wartości pola {name}.")
            if name == "unit" and value in ("PLN", "days"):
                terms = r"\b(?:zł|PLN)\b" if value == "PLN" else r"\b(?:days|dni|dzień|dnia)\b"
                _check(re.search(terms, quote, re.IGNORECASE), "Cytat nie zawiera jednostki.")
            if name == "replaces":
                for target in value.split():
                    ident = target.partition("@")[0]
                    _check(re.search(r"(?<![\w.-])" + re.escape(ident) + r"(?![\w-])", quote),
                           "Cytat nie wskazuje zastępowanego wpisu.")
            fields[name] = _field(row, name, raw, a, a + len(quote.encode("utf8")))
        yield row, dict(fields=fields, **{k: fields["value"][k] for k in ("quote", "span")})


def _spec(source, directory):
    required = ("id", "path", "scopes", "rank", "checked", "expires", "sha256")
    _object(source, required, ("can_replace", "claims", "absent", "approved"))
    _id(source["id"])
    _hash(source["sha256"])
    _rank(source["rank"])
    _check(_day(source["checked"]) <= _day(source["expires"]), "Niepoprawny okres sprawdzenia źródła.")
    scopes = [_string(s, "scope") for s in _list(source["scopes"], "scopes")]
    _check(scopes and len(set(scopes)) == len(scopes), "Brak lub powtórzenie zakresów źródła.")
    for name in _list(source.get("can_replace", []), "can_replace"):
        _id(name)
    rel = _string(source["path"], "path")
    _check("\\" not in rel and ":" not in rel and all(t not in ("", ".", "..") for t in rel.split("/")),
           "Ścieżka źródła musi być względna.")
    path = directory
    for part in rel.split("/"):
        path = path / part
        try:
            attrs = getattr(path.lstat(), "st_file_attributes", 0)
        except FileNotFoundError:
            break
        _check(not path.is_symlink() and not (attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT),
               "Ścieżka źródła nie może zawierać dowiązań.")
    path = directory / rel
    _check(path.resolve().is_relative_to(directory), "Źródło poza katalogiem manifestu.")
    _check(path.suffix in (".csv", ".json", ".txt"), "Wymagany plik .txt, .csv lub .json.")
    _check(path.suffix == ".txt" or not {"absent", "claims", "approved"}.intersection(source),
           "Plik strukturalny jest czytany w całości. Nie przyjmuje dodatkowych twierdzeń.")
    return path


def _load(path, scope=None):
    """Verify all bytes and roles in the selected scope before evaluation."""
    path = Path(path)
    _check(not path.is_symlink(), "Manifest nie może być dowiązaniem.")
    directory = path.resolve().parent
    original = _read(path)
    manifest = _json(original)
    _object(manifest, ("version", "units", "sources"), ("conditions",))
    _check(manifest["version"] == 19, "Wymagana wersja manifestu 19.")
    units = manifest["units"]
    _check(isinstance(units, dict) and units and all(_string(k, "intent") and v in UNITS
           for k, v in units.items()), "Nieznana jednostka celu.")
    labels = manifest.get("conditions", {})
    _check(isinstance(labels, dict) and labels.keys() <= units.keys(), "Nieznany cel słownika warunków.")
    for options in labels.values():
        names = [_string(item, "condition") for item in _list(options, "conditions")]
        _check(len(names) == len(set(names)) and not {"?", "*", "none"}.intersection(names),
               "Powtórzona lub zastrzeżona nazwa warunku.")
    files = {}
    paths = set()
    for source in _list(manifest["sources"], "sources", maximum=32):
        try:
            file = _spec(source, directory)
        except (ValueError, OSError) as exc:
            sid = source.get("id", "?") if isinstance(source, dict) else "?"
            raise SourceError(f"Źródło {sid} · {exc}") from exc
        sid = source["id"]
        _check(sid not in files and file.resolve() not in paths, f"Powtórzone źródło lub ścieżka · {sid}.")
        paths.add(file.resolve())
        files[sid] = file

    records, checks, pending = {}, {}, {}
    sources = {}
    for source in manifest["sources"]:
        sid = source["id"]
        _check(set(source.get("can_replace", [])) <= files.keys(), f"Uprawnienie do nieznanego źródła · {sid}.")
        if scope is not None and scope not in source["scopes"]:
            continue
        sources[sid] = source
        file = files[sid]
        check = {"source_id": sid, "source_sha256": source["sha256"], "checked": source["checked"],
                 "expires": source["expires"], "state": "READ"}
        checks[sid] = check
        if not file.exists():
            check["state"] = "UNREAD_SOURCE"
            continue
        try:
            raw = _read(file)
            actual = sha256(raw).hexdigest()
            if actual != source["sha256"]:
                check.update(state="CHANGED_SOURCE", actual_sha256=actual)
                continue
            if file.suffix == ".txt":
                rows = _text_rows(raw, source)
                check["text"] = raw.decode("utf8")
                check["covered"] = []
                check["absent"] = source.get("absent", [])
                for absent in _list(source.get("absent", []), "absent"):
                    _object(absent, KEY)
                    key = _key(absent)
                    _check(key[0] in source["scopes"] and key[1] in units, "Brak faktu poza zakresem źródła.")
                    check["covered"].append(key)
                review_id = _digest({"version": 19, "units": units, "conditions": labels,
                                     "source": {k: v for k, v in source.items() if k != "approved"}})
                if source.get("approved") != review_id:
                    check["state"] = "UNCONFIRMED_CLAIM"
                    if source.get("claims") or source.get("absent"):
                        pending[sid] = review_id
                elif not source.get("claims") and not source.get("absent"):
                    check["state"] = "UNCONFIRMED_CLAIM"
            else:
                rows = _csv_rows(raw) if file.suffix == ".csv" else _json_rows(raw)
            found = set()
            for row, proof in rows:
                _validate(row, source, units)
                if row["intent"] in labels and row["condition"] != "*":
                    _check(row["condition"] in labels[row["intent"]], "Warunek spoza zadeklarowanego słownika.")
                cid = row["id"]
                _check(cid not in records, f"Powtórzone twierdzenie {cid}.")
                _check(len(records) < MAX_ROWS, "Przekroczono limit 1000 twierdzeń.")
                records[cid] = dict(row, rank=source["rank"], source_id=sid,
                                    evidence=dict(source_id=sid, source_sha256=actual, claim_id=cid,
                                                  checked=source["checked"], **proof))
                found.add(_key(row))
            if "covered" in check:
                _check(not found.intersection(check["covered"]), "Jednoczesny fakt i jego brak.")
                check["covered"].extend(sorted(found))
        except (OSError, ValueError) as exc:
            raise SourceError(f"Źródło {sid} · {exc}") from exc
    return manifest, original, sources, records, checks, pending


def _links(records, sources):
    """Check links once before considering dates. Cross-key revisions are invalid."""
    links, errors = {}, []
    for cid, row in records.items():
        targets = set()
        for ref in row["replaces"].split():
            key, _, version = ref.partition("@")
            target = records.get(key)
            if target is None or key in targets:
                problem = "Nieznane lub powtórzone zastąpienie."
            elif target["source_id"] not in sources[row["source_id"]].get("can_replace", []):
                problem = "Wydawca nie może zastąpić tego źródła."
            elif target["evidence"]["source_sha256"] != version:
                problem = "Nieaktualna wersja zastępowanego wpisu."
            elif _key(target) != _key(row) or target["condition"] != row["condition"]:
                problem = "Zastąpienie dotyczy innego faktu lub warunku."
            else:
                targets.add(key)
                continue
            errors.append(f"{row['source_id']}/{cid} → {key} · {problem}")
        links[cid] = targets
    try:
        TopologicalSorter(links).prepare()
    except CycleError:
        # Only traverse the graph on error. Report members of every cycle,
        # excluding rows which merely point into a cycle.
        for cid, targets in links.items():
            seen, todo = set(), list(targets)
            while todo:
                key = todo.pop()
                if key == cid:
                    errors.append(f"{records[cid]['source_id']}/{cid} · Cykl zastąpień.")
                    break
                if key not in seen:
                    seen.add(key)
                    todo.extend(links[key] - seen)
    _check(not errors, "\n".join(errors))
    return links


def _token(original, pending, checks):
    if not pending or any(c["state"] in ("UNREAD_SOURCE", "CHANGED_SOURCE") for c in checks.values()):
        return None
    return _digest({"manifest": sha256(original).hexdigest(), "pending": pending})[:20]


def review(path):
    """Show the proposed interpretation and the complete unstructured text."""
    manifest, original, sources, records, checks, pending = _load(path)
    if all(c["state"] in ("READ", "UNCONFIRMED_CLAIM") for c in checks.values()):
        _links(records, sources)
    return dict(status=0, manifest_sha256=sha256(original).hexdigest(),
                sources=list(checks.values()), claims=list(records.values()),
                pending=sorted(pending), confirm=_token(original, pending, checks))


def confirm(path, token):
    """Atomically acknowledge the exact prose interpretations displayed by review."""
    path = Path(path)
    manifest, original, sources, records, checks, pending = _load(path)
    _check(token and token == _token(original, pending, checks),
           "Brak pasującego potwierdzenia. Wczytaj ponownie podgląd źródeł.")
    _links(records, sources)
    for sid, code in pending.items():
        sources[sid]["approved"] = code
    updated = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    _check(len(updated) <= MAX_BYTES, "Potwierdzony manifest przekracza 1 MiB.")
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        target = Path(temp.name)
    try:
        target.write_bytes(updated)
        _check(review(path)["confirm"] == token, "Dane zmieniły się podczas potwierdzania.")
        os.replace(target, path)
    finally:
        target.unlink(missing_ok=True)
    return review(path)


def query(path, *, scope=None, intent=None, subject=None, day=None, condition="?", today=None):
    """Read current files and answer exactly one complete, scoped question."""
    if today is None:
        today = date.today().isoformat()
    _day(today)
    if condition is None or condition in ("", "*"):
        condition = "?"
    _string(condition, "condition")
    fields = dict(scope=scope, intent=intent, subject=subject, day=day)
    for name, value in fields.items():
        if value is not None and value != "":
            _string(value, name)
    if day:
        _day(day)
    manifest, _, sources, records, checks, _ = _load(path, scope or None)
    if scope:
        records = {cid: r for cid, r in records.items() if r["scope"] == scope}
    receipt = [{"spec": sources[sid], "state": checks[sid]["state"],
                "actual": checks[sid].get("actual_sha256")} for sid in sorted(sources)]
    declared = manifest.get("conditions", {}).get(intent)
    scope_hash = _digest({"version": 19, "unit": manifest["units"].get(intent),
                          "conditions": declared, "sources": receipt})
    coverage = []
    slots = []
    replaced = []
    key = scope, intent, subject

    def answer(decision, reason, **more):
        return dict(status=0, decision=decision, reason=reason, value=None, unit=None, mask=0,
                    query=dict(fields, condition=condition), evidence=[], coverage=coverage,
                    slots=slots, replaced=replaced, omitted=[], manifest_sha256=scope_hash,
                    policy_sha256=sha256(policy_pair()[0]).hexdigest()) | more

    for name, value in fields.items():
        if value is None or value == "":
            if name == "scope":
                options = {s for src in sources.values() for s in src["scopes"]}
            elif name == "intent":
                options = set(manifest["units"])
            elif name == "subject":
                options = {r["subject"] for r in records.values()
                           if (r["scope"], r["intent"]) == (scope, intent)}
            else:
                options = set()
            return answer("CLARIFY", "MISSING_FIELD", missing_field=name, options=sorted(options))
    if not sources:
        return answer("ASK", "NO_SOURCES")
    if intent not in manifest["units"]:
        return answer("ASK", "UNKNOWN_INTENT")

    for sid, check in sorted(checks.items()):
        state = check["state"]
        if state == "READ":
            if not check["checked"] <= today <= check["expires"]:
                state = "STALE_SOURCE"
            elif "covered" in check and key not in check["covered"]:
                state = "UNREAD_SOURCE"
            elif any(r["source_id"] == sid and _key(r) == key for r in records.values()):
                state = "CLAIMS"
            else:
                state = "REVIEWED_NO_CLAIM"
        coverage.append({k: v for k, v in check.items() if k not in ("text", "covered", "absent")} | {"state": state})
    for state in ("UNREAD_SOURCE", "CHANGED_SOURCE", "STALE_SOURCE", "UNCONFIRMED_CLAIM"):
        if any(c["state"] == state for c in coverage):
            return answer("ASK", state)

    links = _links(records, sources)
    named = {r["condition"] for r in records.values() if _key(r) == key} - {"*"}
    alternatives = sorted(named if declared is None else declared) + ["none"]
    if condition != "?" and condition not in alternatives:
        return answer("CLARIFY", "UNKNOWN_CONDITION", missing_field="condition", options=alternatives)
    eligible = {cid: r for cid, r in records.items()
                if _key(r) == key and _active(r, day, condition)}
    targets = {}
    for cid in sorted(eligible):
        for dest in links[cid]:
            if dest in eligible:
                targets.setdefault(dest, []).append(cid)
    replaced.extend(dict(records[cid]["evidence"], by=targets[cid]) for cid in sorted(targets))
    current = [eligible[cid] for cid in sorted(eligible.keys() - targets.keys())]
    slots.extend(r["id"] for r in current)
    if len(current) > 4:
        return answer("ASK", "TOO_MANY_CLAIMS", count=len(current))

    code, mask, winners = decide(current, condition == "?")
    # Explain the winning mask returned by both models. No second choice on the host.
    omitted = []
    for i, row in enumerate(current):
        if mask & (1 << i):
            continue
        best = winners[0]
        reason = ("LOWER_RANK" if row["rank"] != best["rank"] else
                  "EARLIER_START" if row["start"] != best["start"] else "GENERAL_RULE")
        omitted.append(dict(source_id=row["source_id"], claim_id=row["id"], value=row["value"],
                            reason=reason, conflicting=any(row["value"] != w["value"] for w in winners)))
    extra = dict(omitted=omitted)
    if code == 1:
        extra.update(value=winners[0]["value"], unit=winners[0]["unit"])
    elif code == 2:
        extra.update(missing_field="condition", options=alternatives)
    return answer(*OUTCOMES[code], mask=mask, evidence=[r["evidence"] for r in winners], **extra)
