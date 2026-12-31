"""Dodatkowy opis do testu 17/4 i 17/5. Nie wpływa na werdykty i nie ma progów.

    python research/debugger/checks/glowice_17_opis.py          z surowego wyniku
    python research/debugger/checks/glowice_17_opis.py proba    z próby na znanych ciągach

Zapisane w trakcie pomiaru, zanim ktokolwiek zobaczył jego liczby. Werdykty liczy wyłącznie glowice_17.py.
"""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from checks import glowice_17 as g

HERE = Path(__file__).resolve().parent
OUT = {"": HERE / "wynik-17-opis.json", "proba": HERE / "proba-17-opis.json"}
MEASURES = {"blad": -1, "margines": 1}   # Znak: większy margines i mniejszy błąd to lepsze kopiowanie.


def gain(raw, method, off, measure):
    """Zysk z powtórki dla każdego ciągu: o ile lepiej idzie na powtórce niż na bliźniaku, gdy części off są wyłączone."""
    def values(kind):
        part = raw[kind][method if off else "bez_zmian"][measure]
        return np.array(part[g.name(off)] if off else part)
    return MEASURES[measure] * (values("powtorka") - values("bez_powtorki"))


def spread(value, draw):
    q = np.percentile(draw, [50 * g.LEVEL, 100 - 50 * g.LEVEL, 2.5, 97.5])
    return {"wartosc": float(value), "przedzial": [float(q[0]), float(q[1])], "zwykly_95": [float(q[2]), float(q[3])]}


def shares(boot, now, whole_now, later, whole_later):
    """Jaką część zysku niesie H z działającym A i bez niego. Ujemna różnica: wkład spada bardziej niż całe kopiowanie."""
    def both(mean):
        return mean(now) / mean(whole_now), mean(later) / mean(whole_later)
    (a, b), (da, db) = both(np.mean), both(lambda x: boot.w @ x)
    return {"z_A": spread(a, da), "bez_A": spread(b, db), "roznica": spread(b - a, db - da)}


def describe(raw, draws=None):
    g.complete(raw)
    boot = g.Boot(len(raw["powtorka"]["bez_zmian"]["blad"]), draws)
    out = {"ciagi": boot.n, "poziom": g.LEVEL, "zysk_z_powtorki": {}, "mianowniki": {}, "zestawy": {}, "zero": {}}
    for m in g.METHODS:
        out["zysk_z_powtorki"][m] = {title: {x: boot.show(gain(raw, m, off, x)) for x in MEASURES}
                                     for title, off in (("siec_bez_zmian", ()), ("bez_B", g.B), ("bez_A_i_B", g.A + g.B))}
        x = g.numbers(raw, m, g.MAIN[0])
        out["mianowniki"][m] = {"U": boot.show(x["miejsce_u"]), "V": boot.show(x["miejsce_v"])}
    x = g.numbers(raw, g.ZERO, g.MAIN[0], ("powtorka",))
    out["mianowniki"][g.ZERO] = {"U": boot.show(x["miejsce_u"]), "V": boot.show(x["miejsce_v"])}
    for h in g.MAIN:
        row = out["zestawy"][g.name(h)] = {}
        for m in g.METHODS:
            X, main = g.numbers(raw, m, h), g.rivals(h)[0]
            row[m] = {}
            for measure in MEASURES:
                whole, left = gain(raw, m, g.B, measure), gain(raw, m, g.A + g.B, measure)
                now, later = whole - gain(raw, m, g.B + h, measure), left - gain(raw, m, g.A + g.B + h, measure)
                row[m][measure] = {"niesie_z_A": boot.show(now), "niesie_bez_A": boot.show(later),
                                   "zostaje_bez_A_i_B_minus_wklad_H": boot.show(left - now),
                                   "czesc_kopiowania": shares(boot, now, whole, later, left),
                                   "ciagi_w_ktorych_H_pomaga": {"z_A": float((now > 0).mean()), "bez_A": float((later > 0).mean())}}
            row[m]["przewaga_na_samych_powtorkach"] = {
                key: {g.name(o): boot.show(X[k] - g.numbers(raw, m, o)[k]) for o in main} for key, k in (("U", "u_r"), ("V", "v_r"), ("S", "s_r"))}
    zero = raw["powtorka"][g.ZERO]
    for h in g.MAIN:   # Tylko to, czego brakuje w wynik-17.json. Bliźniaków i innych głowic z zerem nie mierzono.
        x = g.numbers(raw, g.ZERO, h, ("powtorka",))
        out["zero"][g.name(h)] = {"dV": boot.show(x["v_r"] - x["va_r"], x["miejsce_v"]), "dS": boot.show(x["s_r"] - x["sa_r"]),
                                  "samo_H_blad": boot.show(x["samo_u"]), "samo_H_margines": boot.show(x["samo_v"])}
    singles = [g.numbers(raw, g.ZERO, h, ("powtorka",))["v_r"] for h in g.MAIN[:2]]
    pair = g.numbers(raw, g.ZERO, g.MAIN[2], ("powtorka",))["v_r"]
    out["zero"]["para_minus_pojedyncza_margines"] = {g.name(h): boot.show(pair - one) for h, one in zip(g.MAIN, singles)}
    out["zero"]["S_dla_A_zamiast_H"] = boot.show(np.array(zero["blad"][g.name(g.A + g.B)]) - np.array(zero["suma"][g.name(g.B + g.A)]))
    out["zero"]["P3"] = g.later(raw, "powtorka", g.ZERO, boot)
    return out


def text(x):
    return f"{x['wartosc']:.3f} [{x['przedzial'][0]:.3f}, {x['przedzial'][1]:.3f}]"


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in OUT:
        sys.exit(__doc__)
    out = describe(json.loads((g.TRIAL if mode else g.RAW).read_text("utf-8"))["dane"])
    g.write(OUT[mode], {"opis": "Dodatkowy opis bez progów i bez wpływu na werdykty." + (" Znane ciągi, to nie jest wynik." if mode else ""), **out})
    for m, x in out["zysk_z_powtorki"].items():
        for title, y in x.items():
            print(m, title, "nata", text(y["blad"]), "logit", text(y["margines"]))
    for m, x in out["mianowniki"].items():
        print("mianowniki", m, "U", text(x["U"]), "V", text(x["V"]))
    for h, r in out["zestawy"].items():
        for m, x in r.items():
            for k in MEASURES:
                y = x[k]
                print(h, m, k, "z A", text(y["niesie_z_A"]), "bez A", text(y["niesie_bez_A"]), "zostaje minus H", text(y["zostaje_bez_A_i_B_minus_wklad_H"]))
                print("    część", {a: text(b) for a, b in y["czesc_kopiowania"].items()}, y["ciagi_w_ktorych_H_pomaga"])
            for k, y in x["przewaga_na_samych_powtorkach"].items():
                worst = min(y, key=lambda o: y[o]["przedzial"][0])
                print("    najmniejsza przewaga", k, worst, text(y[worst]))
    for h, r in out["zero"].items():
        if h != "P3":
            print("zero", h, text(r) if "wartosc" in r else {k: text(v) for k, v in r.items()})


if __name__ == "__main__":
    main()
