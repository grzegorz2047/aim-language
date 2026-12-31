"""Versioned JSON replacement. A preview never activates new facts or a new student."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import re

from aim_lang.tools import transport
from .core import MANIFEST, Project, atomic, check, decode, digest, encode, read
from .sources import review


def _snapshot(project, manifest, current, files):
    for row in current["sources"]:
        name = row["path"]
        check(re.fullmatch(r"[a-zA-Z0-9_-]+\.(?:json|txt|csv)", name),
              "Odświeżanie obsługuje dokumenty z katalogu projektu bez podkatalogów.")
        if name not in files:
            files[name] = read(project.root / name)
        dest = manifest.parent / name
        with dest.open("xb") as file:
            file.write(files[name])
    manifest.write_bytes(encode(current))
    return review(manifest)


def _cases(project, current, claims):
    """Check all piecewise constant intervals of each route without crossing unrelated scopes."""
    checks = {(b["scope"], b["intent"], b["day"], b["condition"]) for b in project.state["batches"]}
    for scope in project.scopes:
        for route, spec in project.routes.items():
            days = {project.config["day"]}
            conditions = {"?", "none", *current.get("conditions", {}).get(spec["intent"], [])}
            for c in claims:
                if (scope, spec["intent"], spec["subject"]) != (c["scope"], c["intent"], c["subject"]):
                    continue
                days.add(c["start"] or date.min.isoformat())
                if c["end"] and c["end"] != date.max.isoformat():
                    days.add((date.fromisoformat(c["end"]) + timedelta(days=1)).isoformat())
                if c["condition"] != "*":
                    conditions.add(c["condition"])
            check(len(checks) + len(days)*len(conditions) <= 8192,
                  "Ponad 8192 porównania. Podziel projekt na mniejsze zakresy.")
            checks.update((scope, route, day, cond) for day in days for cond in conditions)
    return sorted(checks)


def _records(report, selected):
    return {(c["source_id"], c["id"]): {k: v for k, v in c.items() if k != "evidence"}
            for c in report["claims"] if c["source_id"] in selected}


def _impact(info, project, current, before, after, selected, path):
    previous, proposed = _records(before, selected), _records(after, selected)
    info["removed"] = [previous[k] for k in sorted(previous.keys() - proposed.keys())]
    info["added"] = [proposed[k] for k in sorted(proposed.keys() - previous.keys())]
    info["changed"] = [dict(before=previous[k], after=proposed[k])
                       for k in sorted(previous.keys() & proposed.keys()) if previous[k] != proposed[k]]
    info["changes"], info["proof_changes"] = [], []
    cases = _cases(project, current, before["claims"] + after["claims"])
    info["compared"] = len(cases)
    for scope, route, day, condition in cases:
        def outcome(manifest):
            row = project.fact(route, scope, day, condition, manifest=manifest)
            return dict(decision=row["decision"], value=row["value"], reason=row["reason"],
                        options=row.get("options", [])), [
                            (r["claim_id"], r["source_sha256"]) for r in row["evidence"]]
        old, p1 = outcome(project.manifest)
        new, p2 = outcome(path)
        if old != new or p1 != p2:
            key = "changes" if old != new else "proof_changes"
            info[key].append(dict(scope=scope, intent=route, day=day, condition=condition,
                                  before=dict(old, proofs=p1), after=dict(new, proofs=p2)))


def refresh(project: Project, source, *, file=None, online=False, days=7, confirm=None, also=()):
    """Allow only the exact endpoint selected by the local project author."""
    check((file is not None) != online, "Wybierz --file albo --online.")
    check(type(days) is int and 1 <= days <= 365, "Okres ważności wynosi 1…365 dni.")
    for scope in project.scopes:
        project.student(scope)
    old = read(project.manifest)
    current = decode(old)
    previous = review(project.manifest)
    rows = [r for r in current["sources"] if r["id"] == source]
    check(len(rows) == 1 and rows[0]["path"].endswith(".json"),
          "Wybierz jedno znane źródło strukturalne JSON.")
    row = rows[0]
    if online:
        url = project.config["feeds"].get(source)
        check(isinstance(url, str), "Wpisz dozwolony adres w feeds w assistant.json.")
        transport.validate_url(url)
        candidate = transport.fetch(url, max_bytes=1024**2)
    else:
        candidate = read(Path(file))
    check(isinstance(decode(candidate), list), "Źródło musi być tablicą rekordów JSON.")
    today = date.today()
    fresh = digest(candidate)
    filename = "aktualizacja-" + fresh + ".json"
    info = dict(source=source, previous=row["sha256"], sha256=fresh, rows=len(decode(candidate)),
                checked=today.isoformat(), expires=(today+timedelta(days=days)).isoformat(),
                origin="HTTPS" if online else "file")
    # Keep the new bytes unreferenced until both the manifest and the impact report are approved.
    row.update(path=filename, sha256=fresh, checked=info["checked"], expires=info["expires"])
    replacements = {filename: candidate}
    selected = {source}
    info["additional"] = []
    for arg in also:
        name, sep, location = arg.partition("=")
        check(sep and name not in selected and location, "Użyj --also inne_źródło=plik.json bez powtórzeń.")
        linked = next((r for r in current["sources"] if r["id"] == name), None)
        check(linked and linked["path"].endswith(".json"), "Nieznane dodatkowe źródło JSON.")
        data = read(Path(location))
        check(isinstance(decode(data), list), "Dodatkowe źródło musi być tablicą JSON.")
        new_hash = digest(data)
        new_file = "aktualizacja-" + new_hash + ".json"
        check(new_file not in replacements, "Podano dwie identyczne wersje dla różnych źródeł.")
        info["additional"].append(dict(source=name, previous=linked["sha256"], sha256=new_hash))
        linked.update(path=new_file, sha256=new_hash, checked=info["checked"], expires=info["expires"])
        selected.add(name)
        replacements[new_file] = data
    other = dict(replacements)
    info["warnings"] = []
    if info["expires"] < project.config["day"]:
        info["warnings"].append(f"Ważność dokumentu wygasa przed dniem projektu {project.config['day']}. "
                                "Sprawdź okres ważności i --days.")
    for item in previous["sources"]:
        if item["state"] != "READ":
            info["warnings"].append(f"Brak zweryfikowanej poprzedniej wersji {item['source_id']}. "
                                    "Nie można odtworzyć jej starych wpisów.")
    with TemporaryDirectory() as temp:
        path = Path(temp) / MANIFEST
        try:
            result = _snapshot(project, path, current, other)
        except ValueError as exc:
            if "wersja zastępowanego" not in str(exc):
                raise
            related = [s["id"] for s in current["sources"] if selected.intersection(s.get("can_replace", []))]
            raise ValueError(f"{exc} Sprawdź korekty źródeł {related}. Użyj --also ID=plik.json.") from exc
        missing = [s["source_id"] for s in result["sources"] if s["state"] != "READ"]
        check(not missing, f"Sprawdź nieodczytane lub niepotwierdzone dokumenty {missing}. "
                           "Dołącz zmienione źródła JSON przez --also ID=plik.json.")
        _impact(info, project, current, previous, result, selected, path)
        info["claims"] = [c["evidence"]["quote"] for c in result["claims"]
                          if c["source_id"] in selected]
    token = digest(encode([project.revision, digest(old), info, current,
                           {name:digest(data) for name,data in other.items()}]))[:20]
    if confirm is None:
        return dict(info, confirm=token, saved=False)
    check(confirm == token, "Odpowiedź lub źródła się zmieniły. Powtórz podgląd.")
    for name, data in replacements.items():
        target = project.root / name
        check(not target.is_symlink(), "Plik docelowy nie może być dowiązaniem.")
        if not target.exists() or read(target) != data:
            atomic(target, data)
        check(read(target) == data, "Plik docelowy ma inną zawartość.")
    check(read(project.manifest) == old and Project(project.root).revision == project.revision and all(
        read(project.root / n) == data for n,data in other.items()), "Projekt zmienił się w czasie odświeżania.")
    atomic(project.manifest, encode(current))
    return dict(info, saved=True)
