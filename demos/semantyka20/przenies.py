"""Przejście z Biblioteki 18.0 do osobnego projektu. Każda lekcja wymaga nowej zgody."""

from datetime import date, timedelta
from pathlib import Path
import argparse
import json
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aim_lang.assistant.core import MANIFEST, SETTINGS, Project, check, digest, encode, locked, read, start
from demos.biblioteka18 import biblioteka, uczen

SCOPE = "katarynka"
PROVENANCE = "wydanie.json"


def _inspect(old):
    check(not (old / "notes.json").is_symlink(), "Użyj zwykłego pliku notes.json.")
    notes = biblioteka.read(old)
    # Ostatnia korekta w 18.0 wygrywa dla tej samej sekwencji słów.
    lessons = notes["lessons"]
    uczen.memory(lessons)
    last = {uczen.words(item["question"]): n for n, item in enumerate(lessons, 1)}
    active = []
    replaced = []
    for n, item in enumerate(lessons, 1):
        effective = last[uczen.words(item["question"])]
        if n != effective:
            replaced.append(dict(number=n, replaced_by=effective))
            continue
        ev = item["evidence"]
        active.append(dict(number=n, text=item["question"], intent="cytat_" + str(item["id"]),
                           quote=ev["quote"], span=ev["span"]))
    check(active, "Brak zatwierdzonych lekcji do przeniesienia.")
    return dict(source=biblioteka.source(notes), active=active, replaced=replaced,
                candidate_skipped=notes["candidate"] is not None)


def _template(summary, day):
    rows = []
    routes = {}
    passages = {}
    for item in summary["active"]:
        name = item["intent"]
        if name in routes:
            continue
        routes[name] = dict(label="Cytat " + name.split("_")[1], intent=name, subject="ksiazka")
        rows.append(dict(id=name, intent=name, scope=SCOPE, subject="ksiazka", condition="*",
                         start="", end="", value=item["quote"], unit="text", replaces=""))
        passages[name] = item["span"]
    doc = encode(rows)
    source = dict(id="ksiazka", scopes=[SCOPE], path="cytaty.json", sha256=digest(doc),
                  rank=1, checked=day, expires=(date.fromisoformat(day)+timedelta(days=365)).isoformat())
    manifest = dict(version=19, units={name: "text" for name in routes}, sources=[source])
    settings = dict(version=20, scopes=[SCOPE], day=day, routes=routes, lessons=[],
                    guards=list(biblioteka.NEGATIVES), feeds={})
    # W plikach projektu nie ma kolejki dawnych pytań. Po usunięciu lekcji
    # pytanie nie zostaje w dodatkowym wykazie przechowywanym przez migrację.
    provenance = dict(day=day, source=summary["source"], spans=passages,
                      selection=digest(encode(summary["active"])))
    return {MANIFEST: encode(manifest), SETTINGS: encode(settings), "cytaty.json": doc,
            PROVENANCE: encode(provenance)}


def transfer(old, destination, *, prepare=None, lesson=None, confirm=None):
    """Przejrzyj, utwórz pustą kopię lub ponownie zatwierdź jedną lekcję."""
    old, destination = Path(old), Path(destination)
    check(old.resolve() not in (destination.resolve(), *destination.resolve().parents),
          "Wybierz osobny katalog poza Biblioteką 18.")
    check(not destination.is_symlink(), "Wybierz katalog bez dowiązania.")
    check(lesson is not None or confirm is None, "--confirm wymaga --lesson.")
    check(lesson is None or prepare is None, "Najpierw utwórz projekt, później przenoś lekcje.")
    summary = _inspect(old)
    if lesson is None:
        check(not destination.exists(), "Katalog docelowy już istnieje.")
        day = date.today().isoformat()
        token = digest(encode([summary, day, str(destination.resolve())]))[:20]
        if prepare is None:
            return dict(action="preview", prepare=token, **summary)
        check(token == prepare, "Zmieniony wybór. Ponów podgląd.")
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            draft = Path(temp) / "draft"
            draft.mkdir()
            for name, content in _template(summary, day).items():
                (draft / name).write_bytes(content)
            start(draft)
            check(_inspect(old) == summary and not destination.exists(),
                  "W trakcie zapisu zmieniono źródło lub katalog.")
            draft.rename(destination)
        return dict(action="created", scope=SCOPE, accepted=0,
                    numbers=[item["number"] for item in summary["active"]])

    row = next((v for v in summary["active"] if v["number"] == lesson), None)
    check(row is not None and type(lesson) is int, "Wybierz numer aktywnej lekcji z podglądu.")
    check(destination.is_dir(), "Najpierw utwórz projekt przez --prepare.")
    with locked(destination):
        info = json.loads(read(destination / PROVENANCE))
        check(isinstance(info, dict) and isinstance(info.get("day"), str), "Brak informacji o wydaniu.")
        for name, body in _template(summary, info["day"]).items():
            check(read(destination / name) == body, "Źródło lub projekt zmieniły się. Przejrzyj je ponownie.")
        # Używamy tej samej ścieżki podglądu i zgody co polecenie aim assistant learn.
        return Project(destination).update("learn", scope=SCOPE, texts=[row["text"]],
                                           intent=row["intent"], confirm=confirm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path, help="istniejący katalog Biblioteki 18")
    parser.add_argument("destination", type=Path, help="osobny katalog asystenta 20")
    parser.add_argument("--prepare", metavar="KOD", help="utworzenie projektu bez aktywnych lekcji")
    parser.add_argument("--lesson", type=int, help="numer aktywnej lekcji z podglądu")
    parser.add_argument("--confirm", metavar="KOD", help="akceptacja jednej lekcji")
    opts = parser.parse_args()
    try:
        print(json.dumps(transfer(**vars(opts)), ensure_ascii=False, indent=2))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
