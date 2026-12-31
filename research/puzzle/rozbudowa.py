"""Rozbudowa najlepszej pary i wybór wariantu reguły, wyłącznie na tekstach do wyboru.

python rozbudowa.py MODEL WIKI PLIK_WYNIKU
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from obwod import Smol, Task, dane

model, wiki = Smol(sys.argv[1]), sys.argv[2]
tok = dane.tokenizer(sys.argv[1])
t = Task(model, dane.repeated(tok, 1), "ciągi")
G = t.first[:, 0].sum() / t.first[:, 1].sum() - t.base[:, 0].sum() / t.base[:, 1].sum()
a, b = (16, 0), (18, 6)
As = [(a,), (a, (17, 8)), (a, (11, 7)), (a, (17, 8), (11, 7)), (a, (17, 8), (19, 3))]
Bs = [(b,), (b, (17, 4)), (b, (18, 7)), *[(b, (18, 7), x) for x in ((23, 2), (23, 7), (17, 3), (17, 4), (17, 5))]]
sets = [(A, B) for A in As for B in Bs]
pool = ThreadPoolExecutor(2)
D = lambda s: float(t.harm(t.off(s)))
da, db = dict(zip(As, pool.map(D, As))), dict(zip(Bs, pool.map(D, Bs)))
dab = list(pool.map(lambda s: D(s[0] + s[1]), sets))
cut = list(pool.map(lambda s: float(t.harm(t.cut(*s))), sets))
name = lambda s: "+".join(f"{l}/{h}" for l, h in s)
rows = []
for (A, B), x, p in zip(sets, dab, cut):
    r = {"A": name(A), "B": name(B), "głowic": len(A + B), "D(A+B)/G": x / G, "P/D(B)": p / db[B],
         "samo A naprawia": 1 - db[B] / x, "samo B naprawia": 1 - da[A] / x, "D(A)": da[A], "D(B)": db[B], "D(A+B)": x}
    r["warunki"] = int(r["D(A+B)/G"] >= .2) + int(r["P/D(B)"] >= .5) + int(
        max(r["samo A naprawia"], r["samo B naprawia"]) <= .25)
    rows.append(r)
rows.sort(key=lambda r: (-r["warunki"], r["głowic"], -r["D(A+B)/G"]))
for r in rows:
    print(r["warunki"], r["A"], "|", r["B"], " ".join(f"{k} {v:.2f}" for k, v in r.items() if isinstance(v, float)))
best = next(s for s in sets if (name(s[0]), name(s[1])) == (rows[0]["A"], rows[0]["B"]))
ids, who = dane.natural(tok, f"{wiki}/validation.parquet", "validation", 32)
n = Task(model, ids, "tekst", who)
rules = {}
for kind, task in (("ciągi", t), ("tekst", n)):
    off = float(task.harm(task.off(best[0] + best[1])))
    rules[kind] = {"szkoda": off}
    for last in (True, False):
        for start in (True, False):
            e = float(task.harm(task.rules(*best, last=last, start=start)))
            rules[kind][f"{'ostatnie' if last else 'wszystkie'}, {'początek' if start else 'średnia'}"] = 1 - e / off
    print(kind, rules[kind])
Path(sys.argv[3]).write_text(json.dumps({"zysk z powtórki": float(G), "zestawy": rows, "najlepszy": rows[0],
                                         "wyjaśniona część": rules}, ensure_ascii=False, indent=1) + "\n", "utf8")
