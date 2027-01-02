"""Miary i werdykty z PLAN.md. Każdy próg sprawdzamy na sparowanej różnicy błędów, bez dzielenia.

E to {model: {rodzaj: tablica błędów dokumentów}}. Wszystkie modele losujemy razem.
"""
import numpy as np

ZIARNO, LOSOWAN = 5, 10000
CEL, CEL_ROB, NADWYZKA, REMIS, ROZLOZONE = .80, .90, .10, .05, .30
KONTROLI, MIN_KONTROLI = 20, 19
TOL = 1e-9  # tylko na błąd zaokrąglenia komputera przy równości z progiem
LUKA = "nierozstrzygnięte: przepaść nie jest pewna w każdym rodzaju tekstu"


class Losy:
    """Wspólne losowania dokumentów, osobno w każdym rodzaju tekstu."""

    def __init__(self, liczby):
        g = np.random.default_rng(ZIARNO)
        self.ix = {r: g.integers(0, n, (LOSOWAN, n)) for r, n in liczby.items()}

    def przedzial(self, x):
        """Średnia i 95% przedział. x: {rodzaj: różnica na dokument}; rodzaje liczą się po równo."""
        sr = float(np.mean([v.mean() for v in x.values()]))
        b = np.mean([v[self.ix[r]].mean(1) for r, v in x.items()], 0)
        return sr, *map(float, np.percentile(b, [2.5, 97.5]))


def losy(E):
    e = next(iter(E.values()))
    for m, d in E.items():
        if {r: len(v) for r, v in d.items()} != {r: len(v) for r, v in e.items()}:
            raise ValueError(f"inne dokumenty: {m}")
        if not all(np.isfinite(v).all() for v in d.values()):
            raise ValueError(f"brak wyniku: {m}")
    return Losy({r: len(v) for r, v in e.items()})


def kombinacja(E, wagi):
    """{rodzaj: suma waga × błąd modelu} dla każdego dokumentu."""
    return {r: sum(w * E[m][r] for m, w in wagi.items()) for r in next(iter(E.values()))}


def luka(E, L):
    """Czy przepaść między zwykłym INT3 i INT4 jest pewna w każdym rodzaju tekstu."""
    d = kombinacja(E, {"INT3": 1, "INT4": -1})
    p = {r: L.przedzial({r: v}) for r, v in d.items()}
    return {"rodzaje": p, "pewna": all(q[1] > 0 for q in p.values())}


def odzysk(E, m):
    """R punktowe: łączne, w rodzajach i najsłabsze. None, gdy średnia przepaść nie jest dodatnia."""
    sr = {k: {r: float(v.mean()) for r, v in E[k].items()} for k in ("INT3", "INT4", m)}
    jeden = lambda a, b, c: (a - c) / (a - b) if a > b else None
    r = {k: jeden(sr["INT3"][k], sr["INT4"][k], sr[m][k]) for k in sr[m]}
    l = jeden(*(float(np.mean(list(sr[k].values()))) for k in ("INT3", "INT4", m)))
    return {"laczne": l, "rodzaje": r, "najslabsze": None if None in r.values() else min(r.values())}


def zapas(E, m, L, cel=CEL):
    """(1−cel)·INT3 + cel·INT4 − model: co najmniej 0 znaczy R co najmniej równe celowi."""
    w = {"INT3": 1 - cel, "INT4": cel}
    w[m] = w.get(m, 0) - 1
    d = kombinacja(E, w)
    return {"laczny": L.przedzial(d), "rodzaje": {r: L.przedzial({r: v}) for r, v in d.items()}}


def wybor_zaokraglania(E, bity, sposoby):
    """Najlepszy sposób spośród zwykłego i tych, których poprawa ma dolny koniec powyżej 0."""
    L, z = losy(E), f"i{bity}-zwykle"
    opis, dobre = {}, [z]
    for s in sposoby[1:]:
        m = f"i{bity}-{s}"
        opis[m] = L.przedzial(kombinacja(E, {z: 1, m: -1}))
        if opis[m][1] > 0:
            dobre.append(m)
    sr = lambda m: float(np.mean([v.mean() for v in E[m].values()]))
    return min(dobre, key=sr), opis


def lepszy_od_kazdej(E, S, kontrole):
    """Porównanie średnich E, bez przedziału. None, gdy kontroli jest za mało, żeby coś stwierdzić."""
    if len(kontrole) < MIN_KONTROLI:
        return None
    sr = lambda m: float(np.mean([v.mean() for v in E[m].values()]))
    return all(sr(S) < sr(k) for k in kontrole)


def osiaga(zapas):
    """Dolny koniec R sięga celu w każdym rodzaju tekstu."""
    return all(p[1] >= -TOL for p in zapas["rodzaje"].values())


def rywale(E, L, doplaty, udzial):
    """Czy wystarcza całe INT4 z rzadszymi skalami i czy jest lepsze od S za tę samą albo niższą cenę."""
    out = {}
    for m, d in doplaty.items():
        z = zapas(E, m, L)
        o = {"doplata": d, "R": odzysk(E, m), "zapas": z,
             "wystarcza": "tak" if osiaga(z) else "nie" if z["laczny"][2] < -TOL else "nierozstrzygnięte"}
        if udzial is not None:
            r = L.przedzial(kombinacja(E, {"S": 1, m: -1}))
            o |= {"S minus rywal": r, "lepszy od S": "droższy od S, tylko opis" if d > udzial + TOL else
                  "tak" if r[1] > 0 else "nie" if r[2] < 0 else "nierozstrzygnięte"}
        out[m] = o
    return out


def werdykt_a(E, doplaty):
    L = losy(E)
    l, z = luka(E, L), zapas(E, "INT3*", L)
    if not l["pewna"]:
        return {"werdykt": LUKA, "luka": l}
    if osiaga(z):
        w = "przepaść robiło głównie zaokrąglanie"
    elif z["laczny"][2] < -TOL:
        w = "nie potwierdziło się na tekstach końcowych"
    else:
        w = "nierozstrzygnięte"
    return {"werdykt": w, "luka": l, "zapas INT3*": z, "R INT3*": odzysk(E, "INT3*"),
            "rywale": rywale(E, L, doplaty, None)}


def werdykt_b(E, doplaty, udzial, ta_sama_cena, ten_sam_sklad, blad_wag_to_s, szesc):
    """udzial: cena S w całej dopłacie. szesc: udział sześciu największych b w sumie b albo None."""
    L = losy(E)
    l, z = luka(E, L), zapas(E, "S", L)
    if not l["pewna"]:
        return {"werdykt": LUKA, "luka": l}
    dobor = lepszy_od_kazdej(E, "S", ta_sama_cena)
    miejsce = lepszy_od_kazdej(E, "S", ten_sam_sklad)
    n = udzial + NADWYZKA
    # pełna dopłata kupuje drogę od INT3* do INT4*, więc płatny zysk porównujemy właśnie z nią
    nad = L.przedzial(kombinacja(E, {"INT3*": 1 - n, "S": -1, "INT4*": n}))
    zysk = L.przedzial(kombinacja(E, {"INT3*": 1, "S": -1}))
    if osiaga(z):
        w = "mała naprawa istnieje"
    elif zysk[1] > 0 and nad[1] >= -TOL and dobor:
        w = "naprawa częściowa"
    elif z["laczny"][2] < -TOL:
        w = "małej naprawy nie znaleźliśmy"
    else:
        w = "nierozstrzygnięte"
    slowo = lambda x: "za mało innych zestawów, tylko opis" if x is None else "tak" if x else "nie wykazano"
    bw = None if blad_wag_to_s else L.przedzial(
        kombinacja(E, {"S": 1, "blad wag": -1, "INT3": REMIS, "INT4": -REMIS}))
    return {"werdykt": w, "luka": l, "zapas S": z, "nadwyzka S ponad cene": nad,
            "R": {m: odzysk(E, m) for m in E if m not in ("INT3", "INT4")},
            "liczy sie dobor kawalkow": slowo(dobor), "liczy sie numer warstwy": slowo(miejsce),
            "INT3 minus INT3*": L.przedzial(kombinacja(E, {"INT3": 1, "INT3*": -1})),
            "INT3* minus S": zysk, "rywale": rywale(E, L, doplaty, udzial),
            "S minus INT4*": L.przedzial(kombinacja(E, {"S": 1, "INT4*": -1})),
            "blad wag wobec S": bw,
            "model byl potrzebny do wyboru": ("nie: ten sam zestaw" if blad_wag_to_s else
                                             "nie: błąd wag dorównuje" if bw[1] >= -TOL else "nie wykazano, że zbędny"),
            "szkody rozlozone": bool(w == "małej naprawy nie znaleźliśmy" and szesc is not None and szesc < ROZLOZONE)}
