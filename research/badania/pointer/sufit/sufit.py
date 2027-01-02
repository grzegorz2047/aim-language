"""Przybliżony sufit podpowiedzi z gotowego zapisu Antigravity. Nie uruchamia modelu i nie potrzebuje tekstów.

python sufit.py track_a_replay.jsonl.gz WYNIK.json

Zasady zapisane przed obliczeniem:
- Zysk to błąd samego modelu minus błąd z podpowiedzią: średnia w dokumencie po wszystkich miejscach, potem po dokumentach.
- "plan": 40 pól, λ i próg 100 miejsc jak w planie, dobrane na tych samych tekstach. To zawyża zysk.
- "hojna": każde pole dzielimy jeszcze według liczby miejsc (1, 2, więcej) i niepewności modelu (4 przedziały), bez progu 100 miejsc.
- "nowe teksty": te same tabele dobrane na 4/5 dokumentów i liczone na pozostałych. To nie jest sufit, tylko uczciwsza ocena.
"""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import regula
import tabela

ZAPIS = "50d79f2a65cdd6eaec728c571cbbc207ce12d045afebfc6868eb7e0c2396e73c"
ZAKRESY = ((0, 64), (64, 192), (192, 320))


def czytaj(plik):
    """Dla każdego zbioru: długości dokumentów, sumy błędu przy temperaturach i tablice miejsc ze zgodnością."""
    out, meta, poprzedni = {}, None, None
    with gzip.open(plik, "rt", encoding="utf8") as f:
        for w in f:
            r = json.loads(w)
            if r["type"] == "meta":
                meta = r
                continue
            z = out.setdefault(r["split"], {"n": [], "temp": [], "m": []})
            if r["type"] == "doc":
                z["n"].append(r["n_steps"])
                z["temp"].append(r["temp_grid_nll_sum"])
                poprzedni = None
                continue
            c, cel, p = r["features"], r["label"]["true_id"], r["label"]["base_true_p"]
            # Bieżący token to właściwy token poprzedniego miejsca, o ile tamto miejsce jest w zapisie.
            znany = poprzedni is not None and poprzedni[0] == r["pos"] - 1
            pospolity = int(znany and poprzedni[1] in ZBIOR)
            poprzedni = (r["pos"], cel)
            if not c["match_len"]:
                continue
            glosy = [(h, -t, q) for t, q, h, _ in r["support"] if h > 0]
            h, _, q = max(glosy)
            udzial = sum(h for t, _, h, _ in r["support"] if t == cel)
            pole = (c["match_len"] - 1) * 10 + pospolity * 5 + int(np.digitize(q, tabela.PROGI, right=True))
            hojne = (pole * 3 + min(c["num_matches"], 3) - 1) * 4 + int(np.digitize(c["net_entropy"], (1, 2, 4)))
            z["m"].append((len(z["n"]) - 1, r["pos"], pole, hojne, p, udzial, znany, c["match_len"]))
    return {k: {"n": np.array(v["n"]), "temp": np.array(v["temp"]), "m": np.array(v["m"], float)} for k, v in out.items()}, meta


ZBIOR = set(regula.POSPOLITE.tolist())


def dobierz(pole, m, h, w, minimum):
    lam = {}
    for c in np.unique(pole):
        s = pole == c
        if s.sum() >= minimum:
            blad = [-(w[s] * np.log((1 - x) * m[s] + x * h[s])).sum() for x in tabela.LAMBDY]
            lam[c] = tabela.LAMBDY[int(np.argmin(blad))]
    return lam


def zysk(pole, m, h, lam):
    x = np.array([lam.get(c, 0.0) for c in pole])
    return np.log((1 - x) * m + x * h) - np.log(m)


def licz(z, temp):
    n, a = z["n"], z["m"]
    dok, poz, pole, hojne, m, h = a[:, 0].astype(int), a[:, 1], a[:, 2], a[:, 3], np.maximum(a[:, 4], 5e-8), a[:, 5]
    w = 1 / len(n) / n[dok]
    na_dok = lambda g: np.bincount(dok, g / n[dok], len(n))
    out = {"dokumenty": len(n), "miejsca": int(n.sum()), "ze zgodnością": len(a) / n.sum(), "podpowiedź trafia": float((h > 0).mean()),
           "nieznany bieżący token": float(1 - a[:, 6].mean()), "p poniżej dokładności zapisu, a podpowiedź trafia": int(((a[:, 4] < 1e-6) & (h > 0)).sum())}
    fold = np.random.default_rng(5).permutation(len(n)) % 5
    for nazwa, p, minimum in (("plan", pole, 100), ("hojna", hojne, 1)):
        g = zysk(p, m, h, dobierz(p, m, h, w, minimum))
        sr, dol, gora = tabela.przedzialy(na_dok(g)[:, None])
        out[f"sufit {nazwa}"] = [float(sr[0]), float(dol[0]), float(gora[0])]
        nowe = np.zeros(len(a))
        for k in range(5):
            s = fold[dok] == k
            nowe[s] = zysk(p[s], m[s], h[s], dobierz(p[~s], m[~s], h[~s], w[~s], minimum))
        sr, dol, gora = tabela.przedzialy(na_dok(nowe)[:, None])
        out[f"nowe teksty {nazwa}"] = [float(sr[0]), float(dol[0]), float(gora[0])]
        if nazwa == "plan":
            out["zysk na miejsce według pozycji"] = {f"{x + 1}-{y}": float(g[(poz >= x) & (poz < y)].sum() / np.clip(n - x, 0, y - x).sum()) for x, y in ZAKRESY}
            out["zgodność według pozycji"] = {f"{x + 1}-{y}": float(((poz >= x) & (poz < y)).sum() / np.clip(n - x, 0, y - x).sum()) for x, y in ZAKRESY}
    t = z["temp"] / n[:, None]
    i = int(t.mean(0).argmin())
    out["temperatura"] = {"T": temp[i], "zysk": float((t[:, temp.index(1.0)] - t[:, i]).mean())}
    return out


if __name__ == "__main__":
    surowe = Path(sys.argv[1]).read_bytes()
    if sha256(surowe).hexdigest() != ZAPIS:
        sys.exit("To nie jest zapis z #2359.")
    dane, meta = czytaj(sys.argv[1])
    wynik = {k: licz(v, meta["temp_grid"]) for k, v in dane.items()}
    tabela.pisz(sys.argv[2], wynik)
    print(json.dumps(wynik, ensure_ascii=False, indent=1))
