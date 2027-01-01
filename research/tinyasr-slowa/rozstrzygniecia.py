"""Stosuje reguły z KRYTERIA.md do wyniki_a.json i wyniki_b.json. Zapisuje rozstrzygniecia.json
i wypisuje tabelę warstw do README.md. Kolumny z po_fakcie.json powstały po poznaniu wyników.

Użycie: python rozstrzygniecia.py
"""
import json
from pathlib import Path

from model import NAMES

HERE = Path(__file__).parent


def first_to_end(flags):
    """Nazwa pierwszego opisu, od którego warunek jest spełniony aż do wyjścia."""
    n = len(flags)
    while n and flags[n - 1]:
        n -= 1
    return NAMES[n] if n < len(flags) else None


def main():
    a, b = (json.loads((HERE / f"wyniki_{x}.json").read_text(encoding="utf-8")) for x in "ab")
    main_, out = a["serie"]["główna"], {}
    for g in ("podobne", "początek", "środek", "koniec", "różne"):
        acc, gain = main_["słowo"][g]["trafność"], main_["słowo"][g]["przewaga"]
        # wynik = [średnia, 2,5%, 97,5%, 0,14%, 99,86%]
        out[f"A1 wspólny obraz słowa, {g}"] = [c["opis"] for c in acc if c["wynik"][1] <= 0.5] or "każdy opis powyżej 50%"
        out[f"A2 podobne słowa rozchodzą się od, {g}"] = first_to_end([c["wobec_dzwieku"][3] > 0 for c in gain])
    for name, s in a["serie"].items():
        # Przy oknie przesuniętym „dźwięk” też jest przesunięty, więc porównanie z nim nic nie mówi. Poprawne liczy po_fakcie.py.
        if "okno" not in name:
            out[f"A2 pomocniczo, {name}"] = first_to_end([c["wobec_dzwieku"][3] > 0 for c in s["słowo"]["podobne"]["przewaga"]])
        out[f"A3 {'' if name == 'główna' else 'pomocniczo, '}głos zanika od, {name}"] = first_to_end([c["wynik"][1] <= 0.5 for c in s["głos"]["różne"]["trafność"]])
    out["A3 słowo wygrywa z głosem (dolny koniec > 50%), podobne"] = [c["opis"] for c in main_["słowo czy głos"]["podobne"]["trafność"] if c["wynik"][1] > 0.5]
    means = [c["srednia"] for g in a["zamienione etykiety"].values() for c in g]
    out["kontrola: etykiety, najmniejsza i największa średnia"] = [min(means), max(means)]
    out["kontrola: przewaga na wyjściu, prawdziwe i losowe wagi"] = [a["serie"][k]["słowo"]["podobne"]["przewaga"][-1]["wynik"][0] for k in ("główna", "losowe wagi 1", "losowe wagi 2", "losowe wagi 3")]
    for side in ("przed", "po"):
        t = b["oceny"]["słyszalne"][side]
        out[f"B1 sąsiednie słowa wpływają, {side}"] = t["razem"][1] > 0 and t["razem_minus_obca"][1] > 0
        r = t["ramki_minus_pamiec"]
        out[f"B2 przewaga, {side}"] = "ramki dźwięku" if r[1] > 0 else "pamięć tekstu" if r[2] < 0 else "nierozstrzygnięte"
        out[f"B3 podpowiedź rozstrzyga zapis, {side}"] = t["dobrze"][1] > 0.5
        for ms in (0, 240):
            rows = b["warstwy"][f"{side}, okno +{ms} ms"]
            out[f"B4 {'pomocniczo, ' * bool(ms)}pierwsza różnica opisu, {side}, +{ms}"] = next((r["opis"] for r in rows if r["zmiana_wobec_innego_slowa"][0] > 0), None)
            out[f"B4 {'pomocniczo, ' * bool(ms)}znaczenie da się odczytać od, {side}, +{ms}"] = first_to_end([r["znaczenie_trafnosc"][1] > 0.5 for r in rows])
    (HERE / "rozstrzygniecia.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for k, v in out.items():
        print(k, "→", v)
    after = json.loads((HERE / "po_fakcie.json").read_text(encoding="utf-8"))
    p = lambda x: f"{100 * x[0]:.0f}"
    rows = []
    for i, n in enumerate(NAMES):
        gain, far = main_["słowo"]["podobne"]["przewaga"][i]["wynik"], after["a"]["odleglosci"][i]
        rows.append([n, p(main_["słowo"]["podobne"]["trafność"][i]["wynik"]), f"{p(gain)} ({100 * gain[1]:.0f}–{100 * gain[2]:.0f})",
                     p(a["serie"]["losowe wagi 1"]["słowo"]["podobne"]["przewaga"][i]["wynik"]),
                     p(far["to samo słowo, dwa głosy"]), p(far["podobne słowa, ten sam głos"]),
                     p(main_["głos"]["różne"]["trafność"][i]["wynik"]), p(main_["słowo czy głos"]["podobne"]["trafność"][i]["wynik"]),
                     *[f"{p(r['wlasne'])} / {p(r['obce'])}" for r in (after["b"]["przed"]["warstwy"][i], after["b"]["po"]["warstwy"][i])]])
    print("\n".join("| " + " | ".join(r) + " |" for r in rows))


if __name__ == "__main__":
    main()
