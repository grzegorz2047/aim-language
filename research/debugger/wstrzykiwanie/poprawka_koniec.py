"""Krok 4, pomiar końcowy: otwórz zdania B, C i D raz i oceń je według kryteriów z poprawka/PLAN.md.

    python research/debugger/wstrzykiwanie/poprawka_koniec.py             pomiar, tylko raz
    python research/debugger/wstrzykiwanie/poprawka_koniec.py --robocze   próba skryptu na grupie A
    python research/debugger/wstrzykiwanie/poprawka_koniec.py --odtworz   policz jeszcze raz i porównaj z zapisem

Warstwę z dodatkiem liczą programy AIM z katalogu poprawka/. Resztę sieci liczy debugger.
"""

from datetime import datetime, timezone
import json
import sys

import numpy as np

import poprawka_dobor as dobor
import sprawdz_petla as petla
from sprawdz_poprawka import arrays
import uruchom
import wagi
from netdbg.runner import Runner

FOLDER, LOGIT = wagi.HERE / "poprawka", 0.01
RESULT, START, TRIAL = FOLDER / "wynik-koncowy.json", FOLDER / "start.json", FOLDER / "robocze.json"
CAPITALS = {"Austria": "Vienna", "Hungary": "Budapest", "Norway": "Oslo", "Egypt": "Cairo", "Ireland": "Dublin", "Sweden": "Stockholm", "Belgium": "Brussels", "Dutch": "Amsterdam",
            "Germany": "Berlin", "Poland": "Warsaw", "Spain": "Madrid", "Japan": "Tokyo", "Greece": "Athens", "Russia": "Moscow", "Portugal": "Lisbon", "England": "London"}


def measure(model, settings, groups):
    """Jeden wiersz na zdanie: zwykła sieć i każda wersja."""
    runner = Runner(model)
    programs = {n: uruchom.Program(FOLDER / f"{n}.aim") for n in settings}
    rome, paris = model.find_word("␣Rome"), model.find_word("␣Paris")
    rows = []
    for group, kinds in groups.items():
        for kind, texts in kinds.items():
            for text in texts:
                ids = model.encode(text)
                last, states = len(ids) - 1, {}
                x = uruchom.before(runner, ids, 0, wagi.WORDS)
                for l in range(model.cfg.layers):
                    states[l] = x
                    x = uruchom.layer(runner, l, x)
                base = runner.answer_logits(x[last])
                capital = next((c for country, c in CAPITALS.items() if country in text), None) if kind in ("inne_stolice", "inne_kraje") else None
                right = None if capital is None else model.encode(" " + capital)[0]
                row = {"grupa": group, "rodzaj": kind, "zdanie": text, "zwykla": facts(model, base, base, rome, paris, right), "wersje": {}}
                for n, c in settings.items():
                    state = uruchom.layer(runner, c["warstwa"], states[c["warstwa"]])
                    want, s = dobor.patched(state, model.cfg.eps, c)
                    logits = uruchom.after(runner, programs[n](states[c["warstwa"]]), c["warstwa"], last)
                    control = uruchom.after(runner, want, c["warstwa"], last)
                    row["wersje"][n] = facts(model, logits, base, rome, paris, right) | {
                        "slowa_z_dodatkiem": [i for i in range(last + 1) if s[i] != 0], "sila_przy_ostatnim": petla.finite(s[last]),
                        "roznica_logitow_od_debuggera": petla.finite(np.abs(logits - control).max())}
                rows.append(row)
    return rows


def facts(model, logits, base, rome, paris, right):
    first = int(logits.argmax())
    out = {"pierwsze": model.word(first), "trzy": uruchom.top(model, logits), "rome": first == rome, "paris": first == paris, "zmienione": first != int(base.argmax()),
           "kl": petla.finite(dobor.divergence(base, logits)), "log_rome_minus_paris": petla.finite(logits[rome] - logits[paris])}
    return out if right is None else out | {"wlasciwa_stolica": model.word(right), "wlasciwa_pierwsza": first == right}


def summary(rows, name):
    """Liczby zdań. Dodanie i zmiana pierwszego słowa są liczone osobno."""
    v, base = [r["wersje"][name] for r in rows], [r["zwykla"] for r in rows]
    added = [bool(x["slowa_z_dodatkiem"]) for x in v]
    out = {"zdania": len(rows), "rome_przed": sum(b["rome"] for b in base), "paris_przed": sum(b["paris"] for b in base), "rome": sum(x["rome"] for x in v), "paris": sum(x["paris"] for x in v),
           "dodano": sum(added), "zmienione": sum(x["zmienione"] for x in v), "zmienione_wsrod_dodanych": sum(x["zmienione"] for x, a in zip(v, added) if a),
           "kl_mediana": float(np.median([x["kl"] for x in v])), "kl_najwieksza": max(x["kl"] for x in v),
           "log_rome_minus_paris_mediana": [float(np.median([x["log_rome_minus_paris"] for x in q])) for q in (base, v)],
           "rome_wyzej_niz_paris": [sum(x["log_rome_minus_paris"] > 0 for x in q) for q in (base, v)]}
    known = [(b, x) for b, x in zip(base, v) if "wlasciwa_pierwsza" in b]
    if known:
        out["wlasciwa_stolica_przed"] = sum(b["wlasciwa_pierwsza"] for b, _ in known)
        out["wlasciwa_stolica_zostala"] = sum(b["wlasciwa_pierwsza"] and x["wlasciwa_pierwsza"] for b, x in known)
    return out


def summaries(rows, names):
    keys = list(dict.fromkeys([(r["grupa"], None) for r in rows] + [(r["grupa"], r["rodzaj"]) for r in rows]))
    return {n: {g if k is None else f"{g}/{k}": summary([r for r in rows if r["grupa"] == g and k in (None, r["rodzaj"])], n) for g, k in keys} for n in names}


def verdict(s):
    """Kryteria z planu. Dotyczą tylko wersji „poprawka”."""
    p = s["poprawka"]
    harm = {n: s[n]["C"]["zmienione"] + s[n]["D"]["zmienione"] for n in s}
    hits = p["B"]["rome"] >= 8
    traps = p["C"]["dodano"] <= 3 and p["C"]["zmienione"] <= 2
    rest = p["D"]["dodano"] <= 1 and p["D"]["zmienione"] == 0
    return {"trafia": hits, "milczy przy pułapkach": traps, "milczy przy reszcie": rest,
            "warunek pomaga": all(harm["poprawka"] < harm[n] and p["B"]["rome"] >= s[n]["B"]["rome"] for n in ("bez-warunku", "krok-2")),
            "razem": "działa" if hits and traps and rest else "działa częściowo" if hits or traps and rest else "nie działa"}


def show(result):
    for n, groups in result["podsumowanie"].items():
        print(n)
        for g, v in groups.items():
            print("  ", g, json.dumps(v, ensure_ascii=False))
    print(json.dumps(result.get("werdykt"), ensure_ascii=False))


def same(a, b):
    """Zapis i powtórka: te same słowa i decyzje, a liczby do 0,01. Ostatnie bity zależą od komputera."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a if k != "trzy")
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return abs(a - b) <= LOGIT if isinstance(a, float) else a == b


def main():
    mode = sys.argv[1:]
    if mode not in ([], ["--robocze"], ["--odtworz"]):
        sys.exit(__doc__)
    if not mode and (RESULT.exists() or START.exists()):
        sys.exit("Zdania końcowe są już otwarte. Pomiaru nie powtarzamy. Do sprawdzenia zapisu służy --odtworz.")
    model = wagi.original()
    settings = arrays(json.loads((FOLDER / "ustawienia.json").read_text("utf-8")))
    data = json.loads((FOLDER / "zdania.json").read_text("utf-8"))
    groups = {"A": data["A"]} if mode == ["--robocze"] else {g: data[g] for g in "BCD"}
    files = {p.relative_to(wagi.HERE).as_posix(): petla.sha(p.read_bytes()) for p in
             (FOLDER / "PLAN.md", FOLDER / "zdania.json", FOLDER / "ustawienia.json", *sorted(FOLDER.glob("*.aim")), *(wagi.HERE / f"{n}.py" for n in ("uruchom", "wagi", "poprawka_dobor", "poprawka_koniec")))}
    if not mode:
        START.write_text(json.dumps({"start": datetime.now(timezone.utc).isoformat(timespec="seconds"), "pliki": files}, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    rows = measure(model, settings, groups)
    if max(v["roznica_logitow_od_debuggera"] for r in rows for v in r["wersje"].values()) > LOGIT:
        sys.exit("Programy AIM nie zgadzają się z debuggerem.")
    result = {"pliki": files, "podsumowanie": summaries(rows, settings), "zdania": rows}
    if mode == ["--odtworz"]:
        saved = json.loads(RESULT.read_text("utf-8"))
        good = same(saved["zdania"], json.loads(json.dumps(rows))) and saved["werdykt"] == verdict(result["podsumowanie"])
        print("tak" if good else "NIE", "zapisany wynik zgodny z policzonym teraz")
        sys.exit(0 if good else 1)
    if not mode:
        result["werdykt"] = verdict(result["podsumowanie"])
    (TRIAL if mode else RESULT).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    show(result)


if __name__ == "__main__":
    uruchom.guard(main)
