"""Wybór głowic i reguł, wyłącznie na tekstach do wyboru. python wybor.py MODEL WIKI KATALOG"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from obwod import Smol, Task, dane

model, wiki, out = Smol(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
tok = dane.tokenizer(sys.argv[1])
L, H, half = model.L, model.H, dane.HALF
score = {k: np.zeros((L, H)) for k in ("poprzednie", "po wystąpieniu", "to samo", "początek", "bieżące", "kopiowanie")}
ids = dane.repeated(tok, 1)
E = model.E / np.linalg.norm(model.E, axis=1, keepdims=True)


def see(l, pat, z):
    T, i = ids.shape[1], np.arange(half + 1, 2 * half)
    r = np.arange(2, T)
    score["poprzednie"][l] = pat[:, :, r, r - 1].mean((0, 2))
    score["po wystąpieniu"][l] = pat[:, :, i, i - half + 1].mean((0, 2))
    score["to samo"][l] = pat[:, :, i, i - half].mean((0, 2))
    score["początek"][l] = pat[:, :, r, 0].mean((0, 2))
    score["bieżące"][l] = pat[:, :, r, r].mean((0, 2))
    for h in range(H):      # o ile głowica podnosi wynik właściwego słowa ponad średnią słownika
        w = model.out(l, h, z[:, h][:, i]) * model.norm
        s = np.einsum("btd,btd->bt", w, model.E[ids[:, i + 1]]) - w @ model.E.mean(0)
        score["kopiowanie"][l, h] = s.mean()


t = Task(model, ids, "ciągi", see=see)
name = lambda h: f"{h[0]}/{h[1]}"
rank = lambda k: [(int(i) // H, int(i) % H) for i in np.argsort(-score[k].ravel(), kind="stable")]
A, B = rank("poprzednie")[:15], rank("po wystąpieniu")[:15]
if (13, 1) not in B:
    B = B[:14] + [(13, 1)]
base2 = t.base[:, 0].sum() / t.base[:, 1].sum()
G = t.first[:, 0].sum() / t.first[:, 1].sum() - base2
rep = {"błąd w pierwszej połowie": G + base2, "błąd w drugiej połowie": base2, "zysk z powtórki": G}
print(rep, flush=True)
pool = ThreadPoolExecutor(2)


def k_fit(a, b):
    """Zgodność wag: jak silnie klucz B czyta to, co zapisuje A. Bez norm i pozycji."""
    (la, ha), (lb, hb), d, r = a, b, model.dh, H // model.KV
    ov = model.W[la]["o"][:, ha * d:(ha + 1) * d] @ model.W[la]["v"][(ha // r) * d:(ha // r + 1) * d]
    qk = model.W[lb]["q"][hb * d:(hb + 1) * d].T @ model.W[lb]["k"][(hb // r) * d:(hb // r + 1) * d]
    return float(np.linalg.norm(qk @ ov) / np.linalg.norm(qk) / np.linalg.norm(ov))


cands = list(dict.fromkeys(A + B))
single = dict(zip(cands, pool.map(lambda h: float(t.harm(t.off([h]))), cands)))
rep["głowice"] = {name(h): {"A": h in A, "B": h in B, "szkoda": single[h],
                           **{k: float(v[h]) for k, v in score.items()}} for h in cands}
for h in cands:
    print(name(h), "A" * (h in A) + "B" * (h in B), f"szkoda {single[h]:+.4f}",
          " ".join(f"{k} {v[h]:.2f}" for k, v in score.items()), flush=True)
topB = sorted(B, key=lambda h: -single[h])[:4]
topA = sorted((a for a in A if a not in topB and a[0] < max(topB)[0]), key=lambda h: -single[h])[:5]
pairs = [(a, b) for a in topA for b in topB if a[0] < b[0]]
cut = list(pool.map(lambda p: float(t.harm(t.cut([p[0]], [p[1]]))), pairs))
rep["pary"] = {f"{name(a)}→{name(b)}": {"przecięcie": c, "zgodność wag": k_fit(a, b)} for (a, b), c in zip(pairs, cut)}
for k, v in rep["pary"].items():
    print(k, {x: round(y, 4) for x, y in v.items()})
out.mkdir(parents=True, exist_ok=True)
(out / "wybor-1.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
