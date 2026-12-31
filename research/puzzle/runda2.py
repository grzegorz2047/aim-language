"""Druga runda: końcowe sprawdzenie reguł na nowych tekstach. Definicje: KRYTERIA-2.md.

python runda2.py teksty MODEL WIKI                      sumy SHA-256 tekstów, bez pomiaru
python runda2.py licz MODEL WIKI KATALOG CZĘŚĆ NUMER    CZĘŚĆ: ciagi, tekst (numery 0-3), losowe (0-1)
python runda2.py podsumuj KATALOG WYNIK
"""
import json
from pathlib import Path
import sys

import numpy as np

import dane
from obwod import Plan, Smol, Task, boot, random_sets, rule_a, rule_b
from regula2 import common, rule_b2

TRAIN = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
SUMS = {"ciagi": "f0f85609575d463e307cbb29a012284f00cb685251d82ec6168ab9e0aa6ce6c2",
        "tekst": "b6481488aa32522bc05c5e06afdb60e658e5872163acae630829d77dd40c0d3e"}
A, B = [(16, 0)], [(17, 3), (18, 6), (18, 7)]
C = A + B


def texts(tok, wiki, kind):
    if kind == "ciagi":
        return dane.repeated(tok, 7, 128)
    dane.WIKI["train"] = TRAIN
    rows = []
    for a in dane.articles(f"{wiki}/train.parquet", "train")[300:]:
        x = list(tok.encode(a).ids)[:256]
        if len(x) == 256 and len(rows) < 128:
            rows.append([dane.START] + x)
    return np.array(rows)


def logp(m, x):
    s = m.logits(x)
    s = s - s.max(-1, keepdims=True)
    return s - np.log(np.exp(s).sum(-1, keepdims=True))


def both(t, x0, x):
    """Na tekst: suma błędu, liczba miejsc i suma rozbieżności KL od modelu bez zmian."""
    b, i = np.nonzero(t.pos)
    out = np.zeros((len(t.ids), 3))
    for a in range(0, len(b), 1024):
        bb, ii = b[a:a + 1024], i[a:a + 1024]
        p, q = logp(t.m, x0[bb, ii]), logp(t.m, x[bb, ii])
        nll = -q[np.arange(len(bb)), t.ids[bb, ii + 1]]
        np.add.at(out, bb, np.stack([nll, np.ones_like(nll), (np.exp(p) * (p - q)).sum(-1)], 1))
    return out


def plans(t):
    ids = t.ids
    a, b, old = rule_a(ids), rule_b2(ids, common()), rule_b(ids, last=False)[0]
    use = lambda pa, pb: Plan(pattern={**{h: pa for h in A if pa is not None}, **{h: pb for h in B if pb is not None}})
    off = lambda s: Plan(mean={h: t.means[h] for h in s})
    return {"bez zmian": Plan(), "bez A+B": off(C), "bez A": off(A), "bez B": off(B),
            "przecięcie": Plan(cut=(set(A), set(B), t.means, "qkv")), "reguły A+B": use(a, b), "reguła A": use(a, None),
            "reguła B": use(None, b), "zero B": Plan(zero=set(B)), "cudzy B": use(None, a),
            "stara B": use(None, old), "zero A+B": Plan(zero=set(C)), "cudze A+B": use(b, a)}


def compute(folder, wiki, out, part, k):
    m, tok, out, k = Smol(folder), dane.tokenizer(folder), Path(out), int(k)
    kind = "tekst" if part == "tekst" else "ciagi"
    ids = texts(tok, wiki, kind)
    if dane.digest(ids) != SUMS[kind]:
        raise SystemExit("Inne teksty końcowe niż w KRYTERIA-2.md")
    fit = (Task(m, dane.natural(tok, f"{wiki}/validation.parquet", "validation", 32)[0], "tekst") if kind == "tekst"
           else Task(m, dane.repeated(tok, 1), "ciągi"))
    if part == "losowe":
        t = Task(m, ids[:32], "ciągi", means=fit.means)
        full, alone = random_sets(C, C, m.H)[k::2], random_sets(A, C, m.H)[k::2]
        rep = {"obwód": t.harm(t.off(C)), "przecięcie": t.harm(t.cut(A, B)),
               "obwody": [t.harm(t.off(s)) for s in full], "przecięcia": [t.harm(t.cut(s, B)) for s in alone]}
        (out / f"losowe-{k}.json").write_text(json.dumps(rep))
        return
    n = len(ids) // 4
    t = Task(m, ids[k * n:(k + 1) * n], "tekst" if kind == "tekst" else "ciągi", means=fit.means)
    x0 = m.run(t.ids)
    got = {name: both(t, x0, m.run(t.ids, p, t.cache)) for name, p in plans(t).items()}
    if kind == "ciagi":
        got["pierwsza połowa"] = np.c_[t.first, t.first[:, 0] * 0]
    np.savez(out / f"{part}-{k}.npz", **got)


def summary(folder, out):
    folder, rep = Path(folder), {}
    for kind in ("ciagi", "tekst"):
        z = [np.load(folder / f"{kind}-{k}.npz") for k in range(4)]
        d = {n: np.concatenate([x[n] for x in z]) for n in z[0].files}
        who = np.arange(len(d["bez zmian"]))
        m = lambda n, w, c=0: (w @ d[n][:, c]) / (w @ d[n][:, 1])
        D = lambda n, w: m(n, w) - m("bez zmian", w)
        r = rep[kind] = {"tekstów": len(who), "miejsc pomiaru": int(d["bez zmian"][:, 1].sum()),
                         "koszt": {n: float(D(n, np.ones(len(who)))) for n in d if n != "pierwsza połowa"},
                         "KL": {n: float(m(n, np.ones(len(who)), 2)) for n in d if n != "pierwsza połowa"}}

        def say(key, f):
            r[key] = {"wartość": float(f(np.ones(len(who)))), "przedział": boot(who, f)}

        if kind == "ciagi":
            G = lambda w: m("pierwsza połowa", w) - m("bez zmian", w)
            say("K0", G)
            say("K1", lambda w: D("bez A+B", w) / G(w))
            say("K2", lambda w: D("przecięcie", w) / D("bez B", w))
            say("K3 samo A", lambda w: 1 - D("bez B", w) / D("bez A+B", w))
            say("K3 samo B", lambda w: 1 - D("bez A", w) / D("bez A+B", w))
        say("wyjaśnia A+B", lambda w: 1 - D("reguły A+B", w) / D("bez A+B", w))
        say("wyjaśnia A", lambda w: 1 - D("reguła A", w) / D("bez A", w))
        say("wyjaśnia B", lambda w: 1 - D("reguła B", w) / D("bez B", w))
        say("KL A+B", lambda w: 1 - m("reguły A+B", w, 2) / m("bez A+B", w, 2))
        say("KL B", lambda w: 1 - m("reguła B", w, 2) / m("bez B", w, 2))
        for n in ("zero B", "bez B", "cudzy B", "stara B"):
            say(f"B lepsza niż: {n}", lambda w: m(n, w) - m("reguła B", w))
        for n in ("zero A+B", "bez A+B", "cudze A+B"):
            say(f"A+B lepsze niż: {n}", lambda w: m(n, w) - m("reguły A+B", w))
    x = [json.loads((folder / f"losowe-{k}.json").read_text()) for k in (0, 1)]
    for one, many in (("obwód", "obwody"), ("przecięcie", "przecięcia")):
        v = [float(i) for y in x for i in y[many]]
        rep[f"losowe {many}"] = {"badane": x[0][one], "zestawów": len(v), "słabszych": sum(x[0][one] > i for i in v),
                                 "największa szkoda": max(v)}
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "teksty":
        for kind in SUMS:
            x = texts(dane.tokenizer(args[0]), args[1], kind)
            print(kind, x.shape, dane.digest(x))
    else:
        {"licz": compute, "podsumuj": summary}[cmd](*args)
