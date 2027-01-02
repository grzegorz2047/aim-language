"""Wybór T i μ, tabela zaufania, reguła zatrzymania i decyzja. Nie uruchamia modelu.

python tabela.py dobierz KATALOG_ROBOCZY TABELA.json
python tabela.py ocen KATALOG_KONCOWY TABELA.json WYNIK.json
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

import regula

T_LISTA = (0.8, 0.9, 1.0, 1.1, 1.2)
MI_LISTA = (0.0, 0.01, 0.02, 0.05, 0.1)
LAMBDY = np.arange(96) / 100
PROGI = (0.01, 0.1, 0.5, 0.9)
BEZ_ZGODNOSCI = 40
MIN_MIEJSC = 100
MIN_TOKENOW = 50000
ZYSK = 0.01
LOSOWAN = 10000
KOD = ("model.py", "regula.py", "tabela.py", "zapis.py", "pospolite.json")
WARIANTY = ("P", "K2", *(f"K1-{w}" for w in regula.OKNA))


def czytaj(katalog):
    """Zapisy dokumentów z zapis.py w kolejności nazw."""
    for p in sorted(Path(katalog).glob("dok-*.npz")):
        with np.load(p) as z:
            yield {k: z[k] for k in z.files}


def skonczone(x, co):
    """NaN przeszedłby przez każde porównanie bez śladu, więc zatrzymujemy obliczenia."""
    if not np.isfinite(x).all():
        raise ValueError(f"nieskończona wartość: {co}")
    return x


def napis(x):
    return str(np.asarray(x).item())


def wagi(zrodla, dlugosci):
    """Waga jednego miejsca w każdym dokumencie: źródła po równo, dokumenty w źródle po równo."""
    nazwy = sorted(set(zrodla))
    return [1 / len(nazwy) / zrodla.count(z) / n for z, n in zip(zrodla, dlugosci)]


def wybierz_m1(p, f, zrodla):
    """p: lista [miejsca, T], f: lista częstości właściwego tokenu. Zwraca T, μ i ich błąd."""
    w = wagi(zrodla, [len(a) for a in p])
    kandydaci = []
    for i, t in enumerate(T_LISTA):
        for mi in MI_LISTA:
            blad = sum(-v * np.log((1 - mi) * a[:, i] + mi * b).sum() for v, a, b in zip(w, p, f))
            kandydaci.append((float(skonczone(blad, "błąd M1")), round(abs(t - 1), 9), t, mi))
    blad, _, t, mi = min(kandydaci)
    return t, mi, blad


def pola(glosy, p_m1, dl, y):
    """Pole tabeli dla każdego miejsca. -1: brak podpowiedzi."""
    n = np.arange(len(y))
    p = p_m1[n, glosy.argmax(1)]
    pospolity = np.concatenate([[False], np.isin(y[:-1], regula.POSPOLITE)])
    nr = (dl - 1) * 10 + pospolity * 5 + np.digitize(p, PROGI, right=True)
    return np.where(glosy.any(1), np.where(dl > 0, nr, BEZ_ZGODNOSCI), -1)


def cechy(d):
    """Dla każdego wariantu: pole i udział właściwego tokenu w podpowiedzi. Pole nie zna właściwego tokenu."""
    y = d["y"]
    u, glosy, dl = regula.podpowiedzi(y, napis(d["id"]))
    if not np.array_equal(u, d["u"]):
        raise ValueError("zapis ma inne tokeny niż reguła")
    cel = np.searchsorted(u, y)
    out = {}
    for k in WARIANTY:
        g = glosy[k]
        out[k] = (pola(g, d["p_m1"], dl, y), g[np.arange(len(y)), cel] / np.maximum(g.sum(1), 1))
    return out, u, glosy, dl


def dobierz(pole, m, h, w):
    """Jedna λ na pole: najmniejszy ważony błąd, przy remisie mniejsza λ, poniżej 100 miejsc zero."""
    lam = np.zeros(BEZ_ZGODNOSCI + 1)
    for c in range(len(lam)):
        gdzie = np.flatnonzero(pole == c)
        if len(gdzie) >= MIN_MIEJSC:
            blad = [-(w[gdzie] * np.log((1 - x) * m[gdzie] + x * h[gdzie])).sum() for x in LAMBDY]
            lam[c] = LAMBDY[int(np.argmin(blad))]
    return lam


def zmieszaj(pole, m, h, lam):
    x = np.where(pole >= 0, lam[pole], 0)
    return -np.log((1 - x) * m + x * h)


def dobor(dokumenty):
    """Tabele wariantów dla obu źródeł razem i zysk P osobno dla każdego źródła."""
    zrodla, m, kol = [], [], {k: ([], []) for k in WARIANTY}
    for d in dokumenty:
        c = cechy(d)[0]
        zrodla.append(napis(d["zrodlo"]))
        skonczone(np.log(d["m1"]), "log M1")
        m.append(d["m1"])
        for k in WARIANTY:
            for a, b in zip(kol[k], c[k]):
                a.append(b)
    ile = [len(a) for a in m]
    nr = np.repeat(np.arange(len(m)), ile)
    w = np.array(wagi(zrodla, ile))[nr]
    m = np.concatenate(m)
    kol = {k: tuple(map(np.concatenate, v)) for k, v in kol.items()}
    lam, blad = {}, {}
    for k, (pole, h) in kol.items():
        lam[k] = dobierz(pole, m, h, w)
        blad[k] = float((w * zmieszaj(pole, m, h, lam[k])).sum())
    okno = min(regula.OKNA, key=lambda o: (blad[f"K1-{o}"], o))
    sufit = {}
    for z in sorted(set(zrodla)):
        s = np.array([a == z for a in zrodla])[nr]
        v = w[s] / w[s].sum()
        pole, h = (a[s] for a in kol["P"])
        x = dobierz(pole, m[s], h, v)
        sufit[z] = float((v * (-np.log(m[s]) - zmieszaj(pole, m[s], h, x))).sum())
    return {"lambda": {k: lam[k].tolist() for k in ("P", "K2")} | {"K1": lam[f"K1-{okno}"].tolist()}, "okno K1": okno,
            "błąd roboczy": {"M1": float(-(w * np.log(m)).sum()), **blad}, "sufit": sufit,
            "stop": all(v < ZYSK for v in sufit.values()), "tokeny": int(len(m)), "dokumenty": len(zrodla),
            "miejsca w polach": {k: np.bincount(kol[k][0][kol[k][0] >= 0], minlength=41).tolist() for k in WARIANTY}}


def zwyciezca(glosy, p_m1, u, seen, lider, p_lidera, lam):
    """Najmocniejszy token mieszanki. Wystarczą tokeny z tekstu i zwycięzca M1; przy remisie najmniejszy numer."""
    x = lam[:, None]
    p = np.where(seen, (1 - x) * p_m1 + x * glosy / np.maximum(glosy.sum(1, keepdims=True), 1), -1.0)
    i = p.argmax(1)
    q, tok = p[np.arange(len(p)), i], u[i]
    inny = (1 - lam) * p_lidera
    # Gdy zwycięzca M1 był już w tekście, liczy się jego wartość z podpowiedzią, zawsze nie mniejsza od tej.
    return np.where((inny > q) | ((inny == q) & (lider < tok)), lider, tok)


def wylosowane(y, dokument):
    """Wiersze: przewidywane miejsce, wylosowane miejsce, ile razy. Numery od 1, jak w planie."""
    ile = regula.losowe(regula.miejsca(y)[1], dokument)
    gdzie = np.argwhere(ile)
    return np.column_stack([gdzie + 1, ile[tuple(gdzie.T)]])


def ocen_dokument(d, tab):
    """Błąd i zwycięzca każdego wariantu przy każdym miejscu."""
    c, u, glosy, dl = cechy(d)
    y, seen = d["y"], regula.widziane(d["y"], u)
    out = {"y": y, "dlugosc": dl, "miejsc P": glosy["P"].sum(1), "nll M0": -np.log(d["m0"]), "nll M1": -np.log(d["m1"]),
           "top M0": d["lider0"], "top M1": d["lider1"], "miejsca K2": wylosowane(y, napis(d["id"])),
           "podpowiedz P": np.where(dl > 0, u[glosy["P"].argmax(1)], -1)}
    for k, v in (("P", "P"), ("K1", f"K1-{tab['okno K1']}"), ("K2", "K2")):
        pole, h = c[v]
        lam = np.where(pole >= 0, np.array(tab["lambda"][k])[pole], 0)
        out[f"pole {k}"], out[f"lambda {k}"] = pole, lam
        out[f"nll {k}"] = -np.log((1 - lam) * d["m1"] + lam * h)
        out[f"top {k}"] = zwyciezca(glosy[v], d["p_m1"], u, seen, d["lider1"], d["p_lider1"], lam)
    return out


def przedzialy(roznice):
    """[dokumenty, porównania] -> średnia i końce 95%. Te same losowania dla wszystkich porównań."""
    n = len(roznice)
    los = np.random.default_rng(5).integers(0, n, (LOSOWAN, n))
    sr = roznice[los].mean(1)
    return roznice.mean(0), np.percentile(sr, 2.5, 0), np.percentile(sr, 97.5, 0)


def decyzja(dol, gora, bilans):
    """dol i gora: końce zysku P nad M1, M0, K1 i K2."""
    if gora["M1"] < 0:
        return "podpowiedź szkodzi"
    if gora["M1"] < ZYSK:
        return "zysk jest, ale za mały" if dol["M1"] > 0 else "nie pomaga w istotnym stopniu"
    if dol["M1"] < ZYSK:
        return "nierozstrzygnięte"
    if dol["M0"] <= 0:
        return "lepsza od dostrojonego wariantu, ale nie wykazano poprawy nad samym modelem"
    wynik = ("pomaga, ale nie wykazano, że dzięki dopasowaniu miejsca" if min(dol["K1"], dol["K2"]) <= 0
             else "podpowiedź pomaga w dokumentacji technicznej")
    return wynik + ("; poprawia prawdopodobieństwa, ale nie liczbę trafień" if bilans <= 0 else "")


def ocen(dokumenty, tab, zapis=None):
    wzgledem = ("M1", "M0", "K1", "K2")
    roznice, nll, licz = [], [], dict.fromkeys(("naprawione", "zepsute", "miejsca", "z podpowiedzią", "trafiona podpowiedź"), 0)
    for d in dokumenty:
        o = ocen_dokument(d, tab)
        if zapis:
            np.savez_compressed(Path(zapis) / f"ocena-{len(nll):04}.npz", id=d["id"], **{k.replace(" ", "_"): v for k, v in o.items()})
        e = {k: float(o[f"nll {k}"].mean()) for k in ("P", *wzgledem)}
        nll.append(e)
        roznice.append([e[k] - e["P"] for k in wzgledem])
        przed, po = o["top M0"] == o["y"], o["top P"] == o["y"]
        for k, v in (("naprawione", po & ~przed), ("zepsute", przed & ~po), ("miejsca", po | True), ("z podpowiedzią", o["dlugosc"] > 0),
                     ("trafiona podpowiedź", o["podpowiedz P"] == o["y"])):
            licz[k] += int(v.sum())
    skonczone(np.array(roznice), "zysk")
    sr, dol, gora = (dict(zip(wzgledem, map(float, v))) for v in przedzialy(np.array(roznice)))
    return {"dokumenty": len(nll), "błąd": {k: float(np.mean([e[k] for e in nll])) for k in nll[0]},
            "zysk P": {k: [sr[k], dol[k], gora[k]] for k in wzgledem}, "odpowiedzi": licz,
            "wynik": decyzja(dol, gora, licz["naprawione"] - licz["zepsute"])}


def pisz(plik, x):
    """Przez plik tymczasowy, żeby przerwanie nie zostawiło połowy."""
    tmp = Path(f"{plik}.tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=1) + "\n", "utf8", newline="\n")
    os.replace(tmp, plik)


def skrot(plik):
    return sha256(Path(plik).read_bytes()).hexdigest()


def kod():
    """Skróty plików, od których zależy wynik. Końce linii Windows i Linux dają ten sam skrót."""
    d = Path(__file__).parent
    return {k: sha256((d / k).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for k in KOD}


def sprawdz_kod(*zapisane):
    if any(z != kod() for z in zapisane):
        raise ValueError("kod zmienił się od zapisu albo doboru tabeli")


def main(co, katalog, tabela, wynik=None):
    ust = json.loads((Path(katalog) / "ustawienia.json").read_text("utf8"))
    if len(list(Path(katalog).glob("dok-*.npz"))) != ust["dokumenty"]:
        raise ValueError("zapis jest niepełny")
    if co == "dobierz":
        sprawdz_kod(ust["kod"])
        if "M1" not in ust:
            raise ValueError("to nie jest katalog roboczy")
        tab = dobor(czytaj(katalog))
        if tab["tokeny"] < MIN_TOKENOW or len(tab["sufit"]) != 2:
            raise ValueError(f"za mało danych roboczych: {tab['tokeny']} tokenów, źródła {list(tab['sufit'])}")
        pisz(tabela, {**{k: ust[k] for k in ("M1", "czestosc", "wagi", "tokenizer", "kod")}, **tab})
        print("sufit", tab["sufit"], "stop", tab["stop"])
    elif co == "ocen" and wynik:
        tab = json.loads(Path(tabela).read_text("utf8"))
        sprawdz_kod(ust["kod"], tab["kod"])
        if ust["tabela"] != skrot(tabela):
            raise ValueError("zapis powstał z inną tabelą")
        w = ocen(czytaj(katalog), tab, katalog)
        pisz(wynik, w)
        print(json.dumps(w, ensure_ascii=False, indent=1))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
