"""Trzy liniowe sieci na różnych cechach zdania. Wagi całkowite, więc wynik nie zależy od kolejności sumowania."""
import json, subprocess, sys
from collections import Counter
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
K = ["brak", "minutnik", "lista", "dzien"]; H = Path(__file__).parent
def wczytaj(nazwa):
    z = json.loads((H / f"zdania/{nazwa}.json").read_text("utf-8"))
    c = json.loads(subprocess.run(["node", "cechy.js", f"zdania/{nazwa}.json"], cwd=H, capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    return z, c
def reguly(r, k):
    """Te same reguły co w narzedzia.aim. Prawda = narzędzie wolno zaproponować albo o nie dopytać."""
    if r["stop"] or not k or not r["slady"][k - 1]: return False
    if k == 1: return r["miar"] + r["golych"] == 0 or not (r["rodzaj"] == 2 or r["miar"] + r["golych"] > 1 or not 1 <= r["ile"] <= 180)
    if k == 2: return not r["produkt"] or not r["wiele"]
    return r["miar"] == 0 or r["rodzaj"] == 2 and r["miar"] + r["golych"] == 1 and 1 <= r["ile"] <= 365
Z, R = wczytaj("nauka"); Z2, R2 = wczytaj("wzory")
N = len(Z); Z, R = Z + Z2, R + R2; F = [r["cechy"] for r in R]; Y = np.array([K.index(z["tool"]) for z in Z])
# Sieci poznają tylko temat. Zdania „brak”, które zatrzyma reguła, uczyłyby je sprzeczności.
UCZY = np.array([y > 0 or not r["stop"] and not r["wiele"] and not (r["miar"] == 1 and r["ile"] > 180) and "ustaw minutnik na 0" not in z["text"]
                 for z, r, y in zip(Z, R, Y)])

def slownik(rows, y, size=256):
    n = Counter(x for r in rows for x in r); per = {x: np.ones(4) * .5 for x in n}
    for r, c in zip(rows, y):
        for x in r: per[x][c] += 1
    base = np.bincount(y, minlength=4) / len(y)
    gain = {x: n[x] * float(np.sum(per[x] / per[x].sum() * np.log(per[x] / per[x].sum() / base))) for x in n if n[x] >= 2}
    return sorted(sorted(gain, key=lambda x: (-gain[x], x))[:size])

def macierz(rows, v):
    at = {x: i for i, x in enumerate(v)}; X = np.zeros((len(rows), 256), np.float64)
    for r, row in zip(X, rows):
        for x in row:
            if x in at: r[at[x]] = 1
    return X

def ucz(X, y, l2=.004, kroki=1500):
    W = np.zeros((4, 256)); b = np.zeros(4); T = np.eye(4)[y]; mW, mb = W.copy(), b.copy()
    waga = (len(y) / 4 / np.bincount(y, minlength=4))[y][:, None]
    for _ in range(kroki):
        s = X @ W.T + b; p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); g = (p - T) * waga / len(y)
        mW = .9 * mW + g.T @ X + l2 * W; mb = .9 * mb + g.sum(0); W = W - .3 * mW; b = b - .3 * mb
    return np.round(W * 256), np.round(b * 256)

def zestaw(ix):
    out = []
    for f in range(3):
        rows = [F[i][f] for i in ix]; v = slownik(rows, Y[ix]); out.append((v, *ucz(macierz(rows, v), Y[ix])))
    return out
def glosy(m, rows): return np.stack([(macierz([r[f] for r in rows], v) @ W.T + b).argmax(1) for f, (v, W, b) in enumerate(m)])

def ocen(m, rows, y, zdania, pokaz=True):
    g = glosy(m, [r["cechy"] for r in rows]); return podsumuj(g, rows, y, zdania, pokaz)
def podsumuj(g, rows, y, zdania, pokaz):
    zg = (g == g[0]).all(0); w = np.array([k if z and reguly(r, k) else 0 for z, k, r in zip(zg, g[0], rows)])
    ok, zle, pominiete = (w == y), (w != y) & (w > 0), (w == 0) & (y > 0)
    print(f"dobrze {ok.sum()}/{len(y)} | proponuje złe narzędzie {zle.sum()} | nie proponuje, choć powinien {pominiete.sum()} (w tym niepewne {(pominiete & ~zg).sum()})")
    if pokaz:
        for i in np.flatnonzero(~ok): print("  ", "ZŁE " if zle[i] else "brak", zdania[i]["text"], "|", K[y[i]], "→", K[w[i]], [K[x] for x in g[:, i]], rows[i]["stop"])
    return w
if __name__ == "__main__":
    rng = np.random.default_rng(7); los = rng.permutation(N); wynik = np.zeros((3, N), int); reszta = np.arange(N, len(Z))
    for k in range(5):
        test = los[k::5]; ix = np.concatenate([np.setdiff1d(los, test), reszta]); wynik[:, test] = glosy(zestaw(ix[UCZY[ix]]), [F[i] for i in test])
    podsumuj(wynik, R[:N], Y[:N], Z, "-q" not in sys.argv)
    if "--zapisz" in sys.argv:
        m = zestaw(np.flatnonzero(UCZY))
        for name, (v, W, b) in zip(("slowa", "litery", "rdzenie"), m):
            save_file({"layers.0.weight": W.astype(np.float32), "layers.0.bias": b.astype(np.float32)}, H / f"{name}.safetensors")
        (H / "slowniki.json").write_text(json.dumps([v for v, *_ in m], ensure_ascii=False), "utf-8"); print("zapisano")
