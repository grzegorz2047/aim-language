"""Versioned JSON replacement. A preview never activates new facts or a new student."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import re

import aim_http16
from aim_assistant20 import MANIFEST, Project, atomic, check, decode, digest, encode, read
from aim_sources19 import review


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


def _answers(project, path, days):
    result = {}
    checks = {(scope, route, day, "?") for scope in project.scopes
              for route in project.routes for day in days}
    checks.update((b["scope"], b["intent"], b["day"], b["condition"]) for b in project.state["batches"])
    for scope, route, day, condition in sorted(checks):
        row = project.fact(route, scope, day, condition, manifest=path)
        result[scope,route,day,condition] = dict(
            decision=row["decision"], value=row["value"], reason=row["reason"],
            proofs=[(r["claim_id"], r["source_sha256"]) for r in row["evidence"]])
    return result


def refresh(project: Project, source, *, file=None, online=False, days=7, confirm=None, also=()):
    """Allow only the exact endpoint selected by the local project author."""
    check((file is not None) != online, "Wybierz --file albo --online.")
    check(type(days) is int and 1 <= days <= 365, "Okres ważności wynosi 1…365 dni.")
    for scope in project.scopes:
        project.student(scope)
    old = read(project.manifest)
    current = decode(old)
    review(project.manifest)
    rows = [r for r in current["sources"] if r["id"] == source]
    check(len(rows) == 1 and rows[0]["path"].endswith(".json"),
          "Wybierz jedno znane źródło strukturalne JSON.")
    row = rows[0]
    if online:
        url = project.config["feeds"].get(source)
        check(isinstance(url, str), "Wpisz dozwolony adres w feeds w assistant.json.")
        aim_http16.validate_url(url)
        candidate = aim_http16.fetch(url, max_bytes=1024**2)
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
    reference = {project.config["day"]} | {b["day"] for b in project.state["batches"]}
    check(len(reference) <= 64, "Za dużo dni odniesienia do porównania.")
    with TemporaryDirectory() as temp:
        path = Path(temp) / MANIFEST
        try:
            result = _snapshot(project, path, current, other)
        except ValueError as exc:
            if "wersja zastępowanego" not in str(exc):
                raise
            related = [s["id"] for s in current["sources"] if selected.intersection(s.get("can_replace", []))]
            raise ValueError(f"{exc} Sprawdź korekty źródeł {related}. Użyj --also ID=plik.json.") from exc
        check(all(s["state"] == "READ" for s in result["sources"]),
              "Najpierw wyjaśnij nieodczytane lub niepotwierdzone dokumenty.")
        before = _answers(project, project.manifest, sorted(reference))
        after = _answers(project, path, sorted(reference))
        info["changes"] = [dict(scope=key[0], intent=key[1], day=key[2], condition=key[3],
                                before=before[key], after=after[key])
                           for key in before if before[key] != after[key]]
        info["claims"] = [c["evidence"]["quote"] for c in result["claims"]
                          if c["source_id"] in selected]
    token = digest(encode([project.revision, digest(old), info, current,
                           {name:digest(data) for name,data in other.items()}]))[:20]
    if confirm is None:
        return dict(info, confirm=token, saved=False)
    check(confirm == token, "Odpowiedź lub źródła się zmieniły. Powtórz podgląd.")
    for name, data in replacements.items():
        target = project.root / name
        if not target.exists():
            with target.open("xb") as f:
                f.write(data)
        check(read(target) == data, "Plik docelowy ma inną zawartość.")
    check(read(project.manifest) == old and Project(project.root).revision == project.revision and all(
        read(project.root / n) == data for n,data in other.items()), "Projekt zmienił się w czasie odświeżania.")
    atomic(project.manifest, encode(current))
    return dict(info, saved=True)
