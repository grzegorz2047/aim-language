"""Końcowe sprawdzenie zapisanego wyboru. Uruchamiane raz, po commicie z wyborem.

python koniec.py CZĘŚĆ MODEL WIKI WYBÓR WYNIK     CZĘŚĆ: ciągi, tekst, losowe-obwody, losowe-a
"""
import json
from pathlib import Path
import sys

import numpy as np

from obwod import Smol, Task, boot, dane, random_sets

part, folder, wiki, chosen, out = sys.argv[1:]
c = json.loads(Path(chosen).read_text("utf8"))
A, B = ([tuple(h) for h in c[k]] for k in "AB")
rule = dict(last=c["reguła"]["kilka wystąpień"] == "ostatnie", start=c["reguła"]["nowe słowo"] == "początek")
model, tok = Smol(folder), dane.tokenizer(folder)
SUMS = {"ciągi": "39d8d53d1a1fed00bf2807bc74c2d0a3c2debcfee347472511f7132a4579dadb",
        "tekst": "232d05cd0631890fac3afa3825a10437a25827f3a66294a5cb22fc3d80546831"}
name = lambda s: "+".join(f"{l}/{h}" for l, h in s)
if part == "tekst":
    fit = Task(model, dane.natural(tok, f"{wiki}/validation.parquet", "validation", 32)[0], "tekst")
    ids, who = dane.natural(tok, f"{wiki}/test.parquet", "test", 64)
else:
    fit = Task(model, dane.repeated(tok, 1), "ciągi")
    ids, who = dane.repeated(tok, 2), None
if dane.digest(ids) != SUMS["tekst" if part == "tekst" else "ciągi"]:
    raise SystemExit("Inne teksty końcowe niż w KRYTERIA.md")
t = Task(model, ids, fit.kind, who, means=fit.means)
C, rep = A + B, {"część": part}

if part.startswith("losowe"):
    sets = random_sets(C if part == "losowe-obwody" else A, C, model.H)
    f = t.off if part == "losowe-obwody" else lambda s: t.cut(s, B)
    own = float(t.harm(f(C if part == "losowe-obwody" else A)))
    got = {name(s): float(t.harm(f(s))) for s in sets}
    rep |= {"obwód": own, "liczba zestawów": len(got), "słabsze od obwodu": sum(own > v for v in got.values()),
            "największa losowa szkoda": max(got.values()), "losowe": got}
else:
    base, off = t.base, t.off(C)
    m = lambda r, w: (w @ r[:, 0]) / (w @ r[:, 1])
    one = np.ones(len(ids))

    def say(key, f):
        rep[key] = {"wartość": float(f(one)), "przedział": boot(t.who, f)}

    explained = lambda r: lambda w: (m(off, w) - m(r, w)) / (m(off, w) - m(base, w))
    rep["miejsc pomiaru"], rep["błąd bez zmian"] = int(base[:, 1].sum()), float(m(base, one))
    say("D(A+B)", lambda w: m(off, w) - m(base, w))
    onA, onB, cut = t.off(A), t.off(B), t.cut(A, B)
    if part == "ciągi":
        G = lambda w: m(t.first, w) - m(base, w)
        say("K0 zysk G", G)
        say("K1 D(A+B)/G", lambda w: (m(off, w) - m(base, w)) / G(w))
        say("K3 samo A naprawia", lambda w: 1 - (m(onB, w) - m(base, w)) / (m(off, w) - m(base, w)))
        say("K3 samo B naprawia", lambda w: 1 - (m(onA, w) - m(base, w)) / (m(off, w) - m(base, w)))
    say("D(A)", lambda w: m(onA, w) - m(base, w))
    say("D(B)", lambda w: m(onB, w) - m(base, w))
    say("P", lambda w: m(cut, w) - m(base, w))
    say("K2 P/D(B)", lambda w: (m(cut, w) - m(base, w)) / (m(onB, w) - m(base, w)))
    ruled = t.rules(A, B, **rule)
    say("K4 wyjaśniona część", explained(ruled))
    from obwod import Plan
    others = {"zero": t.of(Plan(zero=set(C))), "średnia": off, "cudzy wzór": t.rules(A, B, swap=True, **rule)}
    for k, r in others.items():
        say(f"K4 przewaga nad: {k}", lambda w: m(r, w) - m(ruled, w))
    say("reguła tylko w A", explained(t.rules(A, [], **rule)))
    say("reguła tylko w B", explained(t.rules([], B, **rule)))
Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
print(json.dumps({k: v for k, v in rep.items() if k != "losowe"}, ensure_ascii=False, indent=1))
