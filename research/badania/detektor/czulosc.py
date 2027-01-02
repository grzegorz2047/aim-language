"""Czułość i czas w rozmiarze SmolLM2-135M na sztucznych wagach. Użycie: czulosc.py [ziarno] [wspolne]

Z drugim argumentem usuwa kierunki wspólne."""
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np

import detektor as D
import sztuczne as S

SZUM = (.3, .5, .7, .8, .9)
SKLADNIK = (.1, .03, .01, .003, .001)

if __name__ == "__main__":
    w, g, t = D.Wymiary(), np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0), time.time()
    war, no = S.szum(g, w, 1536, typ=np.float32)
    for i, s in enumerate(SZUM):
        a, b = 2 * i, 2 * i + 1
        S.powtorz_wynik(war, w, (a, 0), (b, 4), s)
        S.powtorz_uwage(war, w, (a, 0), (b, 4), s)
        S.powtorz_neurony(war, a, b, range(20), s)
        S.kopiuj(war, w, (10 + i, 8), s)
        S.dopasuj(war, w, (10 + i, 8), s)
        S.polacz(war, w, (16 + i, 2), (23 + i, 1), s)
        S.skladnik(war, g, 20 + i, "g", 1, SKLADNIK[i])
    print("wagi gotowe", round(time.time() - t, 1), "s", flush=True)
    kaw = D.przygotuj(war, no, w, np.float32, len(sys.argv) > 2)
    del war
    print("przygotowane", round(time.time() - t, 1), "s", flush=True)
    wyn = D.Wynik()
    for f in (D.pary_glowic, D.proste_glowice, D.neurony, D.polaczenia, D.skladniki):
        x = time.time()
        f(kaw, wyn)
        print(f.__name__, round(time.time() - x, 1), "s", flush=True)
    z = wyn.znaleziska
    H = w.H
    pary = lambda r, i: [(round(v[2], 1), round(v[3], 3)) for v in z[r] if v[:2] == (2 * i * H, (2 * i + 1) * H + 4)]
    jedna = lambda r, i: [(round(v[2], 1), round(v[3], 3)) for v in z[r] if v[0] == (10 + i) * H + 8]
    for i, s in enumerate(SZUM):
        n = [v for v in z["neurony"] if v[0] // 1536 == 2 * i and v[1] - v[0] == 1536]
        pol = [(round(v[2], 1), round(v[3], 2)) for v in z["połączenia"] if v[:2] == (("o", (16 + i) * H + 2), ("k", (23 + i) * 3 + 1))]
        print(f"szum {s}: wynik {pary('wynik głowic', i)} uwaga {pary('uwaga głowic', i)} kopiowanie {jedna('kopiowanie', i)} "
              f"dopasowanie {jedna('dopasowanie', i)} neurony {len(n)}/20 połączenie {pol} "
              f"składnik {SKLADNIK[i]} {[v[1:] for v in z['składniki'] if v[0] == ('g', 20 + i)]}")
    print("połączeń poniżej 1:", sum(v[3] < 1 for v in z["połączenia"]), "wtórne:", {k: len(v) for k, v in D.wtorne(wyn).items()})
    print("wszystkich znalezisk", {r: (len(v), wyn.sprawdzen[r]) for r, v in z.items()})
    print("razem", round(time.time() - t, 1), "s")
