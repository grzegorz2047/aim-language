"""Preview and publish a coherent set of CSV/JSON sources for one AIM manifest."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import errno
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from aim_assistant20 import check, digest, encode, read
import aim_sources19 as facts

_TABLES = (".csv", ".json")
_META = ("rank", "scopes", "can_replace", "checked", "expires")


def _pairs(main, file, also):
    items = also.items() if isinstance(also, dict) else also
    check(isinstance(also, (list, tuple, dict)), "Oczekiwano listy źródeł.")
    pairs = {}
    for pair in [(main, file), *items]:
        check(isinstance(pair, (list, tuple)) and len(pair) == 2, "Oczekiwano par ID=PLIK.")
        sid, name = pair
        facts._id(sid)
        check(sid not in pairs, f"Powtórzone źródło {sid}.")
        check(isinstance(name, (str, os.PathLike)), f"Podaj plik dla {sid}.")
        path = Path(name).absolute()
        check(path.suffix in _TABLES, f"Źródło {sid} wymaga tabeli .csv lub .json.")
        pairs[sid] = path
    check(len(pairs) <= 32, "Maksymalnie 32 źródła.")
    return pairs


def _options(main, pairs, rank, scopes, days):
    if rank is not None:
        facts._rank(rank)
    if scopes is not None:
        check(isinstance(scopes, (tuple, list)) and scopes and all(isinstance(s, str) for s in scopes),
              "Oczekiwano niepustej listy zakresów.")
    periods = days if isinstance(days, dict) else {} if days is None else {main: days}
    for sid, n in periods.items():
        check(sid in pairs, f"Okres dla źródła spoza zestawu {sid}.")
        check(type(n) is int and 1 <= n <= 365, f"Okres źródła {sid} musi wynosić 1…365 dni.")
    return periods


def _optional(path):
    check(not path.is_symlink(), f"Plik {path.name} nie może być dowiązaniem.")
    return read(path) if path.exists() else None


def _snapshot(path, pairs, assistant):
    """Include actual old bytes even for changed or missing members of this update."""
    old = _optional(path)
    script = read(assistant) if assistant is not None else None
    check(old is not None or script is not None, "Wymagany istniejący manifest.")
    files = {}
    if old is not None:
        data = facts._json(old)
        facts._object(data, ("version", "units", "sources"), ("conditions",))
        check(data["version"] == 19 and isinstance(data["units"], dict)
              and isinstance(data.get("conditions", {}), dict), "Niepoprawny manifest źródeł AIM 19.")
        seen = set()
        for spec in facts._list(data["sources"], "sources", maximum=32):
            source = facts._spec(spec, path.parent)
            sid = spec["id"]
            check(sid not in files and source not in seen and source != path,
                  f"Powtórzony identyfikator lub plik źródła {sid}.")
            seen.add(source)
            try:
                files[sid] = _optional(source)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Źródło {sid} · {exc}") from exc
    return old, script, files, {sid: read(file) for sid, file in pairs.items()}


def _base(old, script):
    data = facts._json(old) if old is not None else dict(version=19, units={}, sources=[])
    if script is None:
        return data, None
    import aim_facts21 as assistant
    plan = assistant.parse(script.decode("utf8"))
    units, conditions = assistant._schema(plan)
    for key, unit in units.items():
        check(data["units"].setdefault(key, unit) == unit, f"Niezgodny typ dla celu {key}.")
    for key, options in conditions.items():
        data.setdefault("conditions", {}).setdefault(key, options)
    return data, plan


def _rows(raw, suffix):
    reader = facts._csv_rows if suffix == ".csv" else facts._json_rows
    for i, (row, _) in enumerate(reader(raw)):
        check(i < facts.MAX_ROWS, "Przekroczono limit wpisów.")
        yield row


def _table_name(sid, raw, suffix, previous, before):
    # Source identity keeps two identical empty tables separate on case-folding disks.
    name = f"source-{digest(sid.encode())[:16]}-{digest(raw)}{suffix}"
    if previous and previous["path"] == name and before != raw:
        # A damaged or missing copy is itself part of the proof of the old state.
        name = "new-" + name
    return name


def _specification(sid, file, raw, previous, before, today, rank, scopes, days):
    if previous:
        check(Path(previous["path"]).suffix in _TABLES, f"Tekstu {sid} nie można zastąpić tabelą.")
        spec = dict(previous)
    else:
        if scopes is None:
            scopes = sorted({row["scope"] for row in _rows(raw, file.suffix)})
        check(scopes, "Nowa pusta tabela wymaga jawnego --scope.")
        spec = dict(id=sid, rank=1)
        if days is None:
            days = 7
    if rank is not None:
        spec["rank"] = rank
    if scopes is not None:
        spec["scopes"] = list(scopes)
    if days is not None:
        spec["expires"] = (today + timedelta(days=days)).isoformat()
    spec.update(path=_table_name(sid, raw, file.suffix, previous, before),
                checked=today.isoformat(), sha256=digest(raw))
    return spec


def _reference_errors(data, files):
    """If the first malformed reference stopped the ordinary reader, inspect the rest."""
    records, sources, errors = {}, {}, []
    for spec in data["sources"]:
        sid = spec["id"]
        sources[sid] = spec
        content = files[sid]
        suffix = Path(spec["path"]).suffix
        rows = (row for row, _ in facts._text_rows(content, spec)) if suffix == ".txt" else _rows(content, suffix)
        for row in rows:
            key = row["id"]
            if key in records or len(records) >= facts.MAX_ROWS:
                return
            try:
                facts._string(row["replaces"], "replaces", empty=True)
                for ref in row["replaces"].split():
                    target, _, sha = ref.partition("@")
                    facts._id(target)
                    facts._hash(sha)
            except facts.SourceError:
                errors.append(f"{sid}/{key}")
                row = dict(row, replaces="")
            records[key] = dict(row, source_id=sid, evidence={"source_sha256": spec["sha256"]})
    if errors:
        message = "Niepoprawny zapis replaces (wymagane ID@SHA256) · " + ", ".join(sorted(errors))
        try:
            facts._links(records, sources)
        except facts.SourceError as exc:
            message += " · " + str(exc)
        raise ValueError(message)


def _validate(data, proposal, files, plan, selected):
    """Validate only the final graph. Rows can move between documents in one change."""
    with TemporaryDirectory() as tmp:
        # _spec compares resolved paths. TEMP can contain a Windows short name.
        folder = Path(tmp).resolve(strict=True)
        for spec in data["sources"]:
            target = facts._spec(spec, folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as file:
                file.write(files[spec["id"]])
        manifest = folder / ".proposal"
        manifest.write_bytes(proposal)
        try:
            _, _, specs, records, states, _ = facts._load(manifest)
        except facts.SourceError as original:
            try:
                _reference_errors(data, files)
            except (facts.SourceError, UnicodeError):
                # If parsing itself failed, keep the source ID from the primary reader.
                raise original from None
            if plan is not None:
                import aim_facts21 as assistant
                assistant._diagnose(plan, data, {s["path"]: files[s["id"]] for s in data["sources"]})
            raise
        for sid, status in states.items():
            check(status["state"] in ("READ", "UNCONFIRMED_CLAIM"), f"{sid} · {status['state']}.")
        facts._links(records, specs)
        if plan is not None:
            import aim_facts21 as assistant
            assistant._check_domain(plan, data, records.values(), adding=selected)
    return records, states


def _describe(sid, spec, prev, old_bytes, records):
    compared = prev is not None and old_bytes is not None and digest(old_bytes) == prev["sha256"]
    before = {r["id"]: r for r in _rows(old_bytes, Path(prev["path"]).suffix)} if compared else {}
    after = {key: {c: row[c] for c in facts.COLUMNS}
             for key, row in records.items() if row["source_id"] == sid}
    changes = []
    messages = []
    if compared or prev is None:
        changes = [dict(source_id=sid, id=k, before=before.get(k), after=after.get(k))
                   for k in sorted(before.keys() | after.keys()) if before.get(k) != after.get(k)]
    else:
        messages.append(f"{sid} · Brak zgodnej kopii. Nie wiadomo, co znikło. Sprawdź wszystkie nowe wpisy.")
    if not after:
        messages.append(f"{sid} · Źródło nie ma żadnych wpisów.")
    previous = {"can_replace": [], **prev} if prev else None
    source = {"can_replace": [], **spec}
    different = [k for k in _META if not previous or previous[k] != source[k]]
    if different:
        messages.append(f"{sid} · Zmieniane pola metadanych to " + ", ".join(different) + ".")
    return dict(source_id=sid, previous=previous, source=source, compared=compared,
                metadata_changed=different, rows=list(after.values())), changes, messages


def _proposal(snapshot, pairs, main, rank, scopes, periods, today):
    old, script, files, raw = snapshot
    data, plan = _base(old, script)
    previous = {spec["id"]: spec for spec in data["sources"]}
    broken = [sid for sid, spec in previous.items()
              if sid not in pairs and (files[sid] is None or digest(files[sid]) != spec["sha256"])]
    check(not broken, "Brakujące lub zmienione źródła poza zestawem · " + ", ".join(broken))
    selected = {}
    expired = []
    for sid, file in pairs.items():
        check(sid in previous or (sid == main and plan is not None), f"Nieznane źródło {sid}.")
        spec = _specification(sid, file, raw[sid], previous.get(sid), files.get(sid), today,
                              rank if sid == main else None, scopes if sid == main else None, periods.get(sid))
        if spec["expires"] < spec["checked"]:
            expired.append(sid)
        selected[sid] = spec
    check(not expired, "Podaj nowy okres --days ID=N dla przeterminowanych źródeł · " + ", ".join(expired))
    data["sources"] = list((previous | selected).values())
    encoded = encode(data)
    records, states = _validate(data, encoded, files | raw, plan, selected)
    views, changes, messages = [], [], []
    for sid, spec in selected.items():
        view, rows, notes = _describe(sid, spec, previous.get(sid), files.get(sid), records)
        views.append(view)
        changes.extend(rows)
        messages.extend(notes)
    for sid, state in states.items():
        if state["state"] == "UNCONFIRMED_CLAIM":
            messages.append(f"{sid} · Tekst czeka na zatwierdzenie przez aim sources review.")
        elif state["expires"] < today.isoformat():
            messages.append(f"{sid} · Źródło spoza zestawu jest przeterminowane.")
    return encoded, dict(sources=views, changes=changes, messages=messages)


def _token(path, snapshot, pairs, rank, scopes, days, today, proposal, assistant):
    old, script, files, raw = snapshot

    def fingerprint(blob):
        return None if blob is None else digest(blob)

    seal = dict(manifest=[str(path), fingerprint(old)], program=[str(assistant), fingerprint(script)],
                sources={sid: fingerprint(blob) for sid, blob in files.items()},
                candidates=[[sid, str(file), digest(raw[sid])] for sid, file in pairs.items()],
                rank=rank, scopes=scopes, days=days, today=today.isoformat(), proposed=digest(proposal))
    return digest(encode(seal))[:20]


def _write(path, raw):
    with path.open("xb") as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())


def _install(candidate, target, raw, created):
    """Both paths create a new file exclusively. A manifest never sees a partial copy."""
    identity = candidate.stat()
    try:
        os.link(candidate, target)
    except OSError as exc:
        # Some removable drives and network filesystems cannot create hard links.
        if (exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM, errno.EXDEV)
                and getattr(exc, "winerror", None) not in (1, 50)):
            raise
        with target.open("xb") as file:
            created.append((target, os.fstat(file.fileno())))
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
    else:
        created.append((target, identity))


def _publish(path, proposal, copies, current):
    """Stage complete files on the same volume, then switch the manifest once."""
    lock = path.parent / ".aim-replace.lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError("Inna aktualizacja źródeł jest w toku. Ponów po jej zakończeniu.") from exc
    try:
        with TemporaryDirectory(dir=path.parent, prefix=".aim-replace-") as tmp:
            stage = Path(tmp)
            for target, raw in copies.items():
                existing = _optional(target)
                check(existing is None or existing == raw, f"Plik {target.name} ma inną zawartość.")
                if existing is None:
                    _write(stage / target.name, raw)
            pending = stage / "manifest"
            _write(pending, proposal)
            current()
            created = []
            try:
                for target in copies:
                    candidate = stage / target.name
                    if candidate.exists():
                        _install(candidate, target, copies[target], created)
                for target, raw in copies.items():
                    check(read(target) == raw, f"Zmieniono kopię {target.name}.")
                current()
                os.replace(pending, path)
            except BaseException:
                # A failed publication must not remove existing files or another writer's work.
                for target, identity in reversed(created):
                    try:
                        if (not target.is_symlink() and os.path.samestat(identity, target.stat())
                                and copies[target].startswith(read(target))):
                            target.unlink()
                    except (OSError, ValueError):
                        pass
                raise
    finally:
        lock.rmdir()


def replace(manifest, source_id, file, *, also=(), rank=None, days=None, scopes=None,
            confirm=None, assistant=None):
    """Preview or confirm replacement. Only add-source can create a new primary source."""
    manifest = Path(manifest)
    path = manifest.parent.resolve() / manifest.name
    if assistant is not None:
        assistant = Path(assistant).absolute()
    pairs = _pairs(source_id, file, also)
    periods = _options(source_id, pairs, rank, scopes, days)
    today = date.today()
    snapshot = _snapshot(path, pairs, assistant)
    proposed, view = _proposal(snapshot, pairs, source_id, rank, scopes, periods, today)
    token = _token(path, snapshot, pairs, rank, scopes, periods, today, proposed, assistant)

    def current():
        check(date.today() == today and _snapshot(path, pairs, assistant) == snapshot,
              "Projekt lub dzień zmienił się w czasie operacji. Powtórz podgląd.")

    current()
    if confirm is not None:
        check(confirm == token, "Nieaktualne potwierdzenie. Powtórz podgląd źródeł.")
        copies = {path.parent / s["source"]["path"]: snapshot[3][s["source_id"]] for s in view["sources"]}
        _publish(path, proposed, copies, current)
        token = None
    return dict(view, saved=confirm is not None, token=token)


def arguments(parser):
    """Share the exact same option parsing between the two CLI entry points."""
    parser.add_argument("source", metavar="ID")
    parser.add_argument("--file", type=Path, required=True, metavar="PLIK")
    parser.add_argument("--also", action="append", default=[], metavar="ID=PLIK",
                        help="Wymień razem z inną tabelą. Można powtórzyć.")
    parser.add_argument("--rank", type=int, help="Ustaw rangę tylko dla głównego źródła (0–127).")
    parser.add_argument("--scope", action="append", help="Zakres głównego źródła. Można powtórzyć.")
    parser.add_argument("--days", action="append", default=[], metavar="N | ID=N",
                        help="Nowy okres głównego lub wskazanego źródła (1–365 dni).")


def options(args):
    also, periods = [], {}
    for pair in args.also:
        sid, sep, name = pair.partition("=")
        check(sep and name, "Użyj --also ID=PLIK.")
        also.append((sid, Path(name)))
    for item in args.days:
        sid, sep, value = item.partition("=")
        if not sep:
            sid, value = args.source, item
        check(sid not in periods, f"Powtórzony okres źródła {sid}.")
        check(re.fullmatch(r"[1-9][0-9]{0,2}", value), "Użyj --days N lub --days ID=N.")
        periods[sid] = int(value)
    return dict(also=also, scopes=args.scope, rank=args.rank, days=periods or None, confirm=args.confirm)


def main(argv):
    parser = argparse.ArgumentParser(prog="aim sources replace", allow_abbrev=False,
                                     description="Sprawdź tabele i wymień je jednym potwierdzeniem.")
    parser.add_argument("manifest", type=Path, metavar="MANIFEST")
    arguments(parser)
    parser.add_argument("--confirm", metavar="KOD", help="Zapisz dokładnie sprawdzony zestaw.")
    parser.add_argument("--json", action="store_true", help="Zapisz wynik JSON w jednym wierszu.")
    args = parser.parse_args(argv)
    try:
        result = replace(args.manifest, args.source, args.file, **options(args))
        print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))
        return 0
    except (OSError, ValueError, RecursionError) as error:
        print(f"aim sources replace · {error}", file=sys.stderr)
        return 2
