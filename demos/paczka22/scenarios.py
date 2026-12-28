"""Recepty na 30 prób, każda w czterech wersjach z tym samym programem AIM."""
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile


HERE = Path(__file__).resolve().parent
DAY = "2027-01-15"
TITLES = ["Przekierowanie", "Krótsze godziny", "Wcześniejszy termin",
          "Późniejsze otwarcie", "Wydłużony termin", "Dłuższe godziny"]
VARIANTS = ["Plan", "Zmiana", "Inny punkt bez zmian dla mnie", "Brak lub konflikt"]


def hhmm(value):
    return f"{value // 60:02}:{value % 60:02}"


def _csv(rows, point):
    header = "id,scope,intent,subject,condition,start,end,value,unit,replaces\n"
    return (header + "".join(
        f"{key},miasto,{intent},{subject},{point if intent == 'termin' else '*'},{DAY},{DAY},{value},text,\n"
        for key, intent, subject, value in rows)).encode()


def scenario(folder, number, variant):
    """Tworzy fikcyjne źródła, zwraca niezależnie zadany wynik i identyfikatory dowodów."""
    group, offset = divmod(number, 5)
    if not 0 <= number < 30 or not 0 <= variant < 4:
        raise ValueError("Oczekiwano numeru 0…29 oraz wariantu 0…3.")
    arrival = [1095, 1080, 1081, 1130, 1169][offset] if group != 3 else 540 + offset * 9
    change = variant == 1
    omit = variant == 3 and offset % 2 == 0
    conflict = variant == 3 and not omit
    missing_deadline = variant == 3 and number == 2
    redirected = (group == 0 and change) or missing_deadline
    point = "Lipowa 4" if group == 5 else "Rynek 8"
    other = "Rynek 8" if point == "Lipowa 4" else "Lipowa 4"
    limit = 540 if group == 4 else 1170

    def clock(t):
        return f"{DAY} {hhmm(t)} Europe/Warsaw"

    packet = [("P1", "punkt", "paczka-a", point), ("T1", "termin", "paczka-a", clock(limit))]
    places = []
    for location, key, closing in [("Rynek 8", "R", 1200), ("Lipowa 4", "L", 1080)]:
        places.append((key+"1", "otwarcie", location, clock(540)))
        if not (omit and not missing_deadline and location == point):
            places.append((key+"2", "zamkniecie", location, clock(closing)))
    changes = []
    if missing_deadline:
        changes.append(("P2", "punkt", "paczka-a", other))
    if change:
        changes.append([
            ("P2", "punkt", "paczka-a", other),
            ("Z2", "zamkniecie", point, clock(arrival)),
            ("T2", "termin", "paczka-a", clock(arrival)),
            ("O2", "otwarcie", point, clock(arrival + 1)),
            ("T2", "termin", "paczka-a", clock(arrival + 1)),
            ("Z2", "zamkniecie", point, clock(arrival + 1))
        ][group])
        if redirected:
            changes.append(("T2", "termin", "paczka-a", clock(limit)))
    if variant == 2:
        changes.append(("X1", "zamkniecie", other, clock(980 + offset)))
    if conflict:
        places.append(("K1", "zamkniecie", point, clock(1000 + offset)))
    manifest = dict(version=19, units=dict.fromkeys(("punkt", "termin", "otwarcie", "zamkniecie"), "text"),
                    conditions={"termin": ["Rynek 8", "Lipowa 4"]}, sources=[])
    for sid, rank, rows in [("paczka", 5, packet), ("punkty", 5, places), ("zmiany", 8, changes)]:
        raw = _csv(rows, other if sid == "zmiany" and redirected else point)
        path = sid + ".csv"
        (folder / path).write_bytes(raw)
        manifest["sources"].append(dict(id=sid, path=path, scopes=["miasto"], rank=rank,
            checked="2025-01-01", expires="2099-12-31", sha256=sha256(raw).hexdigest()))
    (folder / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
    for name in ("binding.json", "odbior.aim"):
        copyfile(HERE / name, folder / name)
    prefix = "L" if group == 5 or redirected else "R"
    proofs = ["P2" if redirected else "P1",
              "O2" if group == 3 and change else prefix+"1"]
    if not omit or missing_deadline:
        proofs.append("Z2" if group in (1, 5) and change else prefix+"2")
    if conflict:
        proofs.append("K1")
    if variant != 3:
        proofs.append("T2" if change and group in (0, 2, 4) else "T1")
    code = [3, 3, 4, 2, 1, 1][group] if change else [1, 1, 1, 1, 6, 3][group]
    return dict(arrival=hhmm(arrival), claims=sorted(proofs),
                decision="ASK" if omit else "CONFLICT" if conflict else "HIT",
                reason="NO_CLAIM" if omit else "DIFFERENT_VALUES" if conflict else "EXECUTED",
                output=None if variant == 3 else [code, 2 if prefix == "L" else 1])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Nowy katalog na pliki ćwiczenia")
    parser.add_argument("--case", type=int, choices=range(1, 31), default=1)
    parser.add_argument("--variant", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    print(scenario(args.folder, args.case - 1, args.variant))
