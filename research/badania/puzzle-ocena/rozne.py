"""Dwa programy na tych samych sztucznych sumach całkowitych. rozne.py KATALOG_38a13492 KATALOG_ROBOCZY ILE_B ILE_KONCOWYCH ZIARNO"""
import sys, json, random, copy
from collections import Counter
from pathlib import Path
T = Path(__file__).parent; sys.path[:0] = [str(T), sys.argv[1]]; rob, nB, nK, z0 = sys.argv[2], *map(int, sys.argv[3:6]); sys.argv = [sys.argv[0], rob]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): import proby as pr
import ocena as oc, v3, v3_stats as st, v3_controls as vc
MAP = {"zaliczone": "tak", "niezaliczone": "nie", "nierozstrzygnięte": "?", "niewykonalne": "niewykonalne", "pominięte": "?"}; U = 10**6
def porownaj(d, sel, kon):
    """d: dane z proby.dane, zaokrąglone do mikronatów; oba programy dostają te same liczby"""
    q = lambda x: [int(round(v*U)) for v in x]; f = lambda x: [v/U for v in x]; n = len(d["dokumenty"]); k = d["kl"]
    I = {a: {m: q(v) for m, v in b.items()} for a, b in k.items() if isinstance(b, dict)}; perm = [q(x) for x in k["permutacje"]]; L = {a: q(v) for a, v in d["nll"].items() if a != "glowice"}; gl = [q(x) for x in d["nll"]["glowice"]]
    R = [{a: (r[a] if a == "glowice" else q(r[a])) for a in r} for r in d["R"]]; ds = [I["zero"]["all"][i] for i in d["podproba"]]
    e = copy.deepcopy(d); e["kl"] = {a: {m: f(v) for m, v in b.items()} for a, b in I.items()}; e["kl"]["permutacje"] = [f(x) for x in perm]; e["nll"] = {a: f(v) for a, v in L.items()}; e["nll"]["glowice"] = [f(x) for x in gl]; e["R"] = [{a: (r[a] if a == "glowice" else f(r[a])) for a in r} for r in R]; e["D_S"] = f(ds)
    moje = pr.oce(e); assert moje["wazne"], moje
    poz = {"all": range(200), "err": range(80), "act": None}; rn = tuple("repeat" if g["tresc"] else "distance" for g in d["glowice"]); docs = []
    for i in range(n):
        na = int(d["liczby"]["act"][i]); M = lambda m, p: v3.Mask(tuple(p), *(I[a][m][i] for a in ("zero", "srednia", "regula")), **({"shift": I["przesunieta"]["all"][i], "foreign": I["cudza"]["all"][i]} if m == "all" else {"positional": I["pozycyjna"]["act"][i], "no_repeat": I["pozycyjna"]["act"][i]} if m == "act" else {}))
        h = tuple(v3.Head(g["sst"] if i == 0 else 0., g["sse_regula"] if i == 0 else 0., g["sse_pozycyjna"] if i == 0 else 0.) for g in d["glowice"])
        docs.append(v3.Document(d["dokumenty"][i], M("all", poz["all"]), M("err", poz["err"]), M("act", range(3, 3+na)), (L["oryginal"][i], L["zero"][i], L["regula"][i]), tuple(x[i] for x in gl), h, tuple(x[i] for x in perm)))
    pan = []
    for w, i in enumerate(d["podproba"]):
        pan.append(v3.PanelRow(d["dokumenty"][i], tuple(poz["all"]), {c.key: v3.Trial(r["X"][w], r["Y"][w], r["Z"][w], *((0, r["nll_wyl"][w]) if j < 20 else ())) for j, (c, r) in enumerate(zip(sel.controls, R))}))
    s = v3.Study(sel, tuple(docs), tuple(d["dokumenty"][i] for i in d["podproba"]), tuple(pan), rn, tuple(tuple(x) for x in d["permutacje_glowic"]), 3, 3); ich = v3.evaluate(s, seed=d["ziarno"], bootstrap=kon)
    a = dict(waznosc=ich["importance"], wspolpraca=ich["cooperation"], P1=ich["P1"], P2=ich["P2"], miejsce=ich["site"], przypisanie=ich["shuffle"], wniosek=ich["assignment"]); return {x: (moje[x] if isinstance(moje[x], str) else moje[x]["w"], MAP[a[x]["status"]]) for x in a}, moje, ich
def los(r, kon):
    """losowa prawda, często blisko progów"""
    F = r.choice([.45, .5, .52, .55, .6, .7, .8]); lim = r.choice([0, 2, 3, 4, 5, 6, 20]); syg = r.choice([.2, .27, .3, .5])
    return dict(kon=kon, F=F, Fe=F+r.choice([-.15, -.03, 0, .05]), Fa=F+r.choice([-.1, 0, .05]), prz=F-r.choice([.1, .18, .2, .22, .3]), cudza=F-r.choice([.15, .2, .25, .4]), poza=F-r.choice([.05, .09, .1, .12, .3]), perm=F-r.choice([.05, .1, .12, .3]), szk=r.choice([.04, .05, .055, .06, .2, .2, .2]), kl=r.choice([.015, .02, .022, .1, .5, .5, .5]), akt=r.choice([.02, .05, .055, .06, .15, .15]), szum=r.choice([.1, .3, .6]), gl=r.choice([.5, .6, .8, .8]), nap=r.choice([.45, .5, .55, .9, .9, .9, 1.45, 1.6]), wyw=(lambda i, l=lim, s=syg: s if i < l else .05), seed=r.randrange(10**9))
def main():
    r = random.Random(z0); roz = Counter(); ile = Counter(); przyklad = {}
    for t in range(nB+nK):
        kon = t >= nB; k = los(r, kon); S = pr.S0 if r.random() < .6 else [(l, h) for l in (0, 1) for h in range(6)]; sel = vc.select([(l, h, 0) for l, h in S], seed=r.randrange(10**6)); G = [sorted((l, h) for l, h, _ in c.key) for c in sel.controls]
        d = pr.dane(S=S, R=G, **k); w, m, i = porownaj(d, sel, kon)
        for a, (x, y) in w.items():
            ile[kon, a, x] += 1
            if x != y: roz[kon, a, x, y] += 1; przyklad.setdefault((kon, a, x, y), (k, {q: v for q, v in w.items()}))
    return roz, ile, przyklad
def ujednolic(w, i):
    """Werdykty Codex po trzech ustaleniach: brak ważności = "?" także dla miejsca; warunki wstępne dają "?"; poza nimi "nie" przed "?"."""
    w = dict(w); M = lambda x: MAP[x["status"]]; waz = M(i["importance"]) == "tak"; razem = lambda *a: "nie" if "nie" in a else "?" if "?" in a else "tak"
    if waz:
        c = i["P1"]; wst = any("reason" in c[m] for m in ("all", "errors")); w["P1"] = (w["P1"][0], "?" if wst else razem(*(M(t) for m in ("all", "errors") for k, t in c[m].items() if k in ("F", "shift", "foreign")), M(c["repair"]), M(c["heads"])))
        g = i["site"]; sz = M(g); w["miejsce"] = (w["miejsce"][0], sz if "total" not in g else razem("?" if M({"status": g["effects"]}) == "?" else M({"status": g["effects"]}), M({"status": g["y_le_z"]})))
        if w["P1"][1] != "tak": w["P2"] = (w["P2"][0], "?")
        pr_ = w["przypisanie"][1]; w["wniosek"] = (w["wniosek"][0], razem(w["P1"][1], w["miejsce"][1], "tak" if pr_ == "niewykonalne" else pr_))
    else: w.update({k: (w[k][0], "?") for k in ("P1", "P2", "miejsce", "wniosek")})
    return w
if __name__ == "__main__":
    r = random.Random(z0); roz, po, n = Counter(), Counter(), 0
    for t in range(nB+nK):
        kon = t >= nB; k = los(r, kon); S = pr.S0 if r.random() < .6 else [(l, h) for l in (0, 1) for h in range(6)]; sel = vc.select([(l, h, 0) for l, h in S], seed=r.randrange(10**6))
        w, m, i = porownaj(pr.dane(S=S, R=[sorted((l, h) for l, h, _ in c.key) for c in sel.controls], **k), sel, kon); n += len(w)
        for c, v in ((roz, w), (po, ujednolic(w, i))): c.update(("koniec" if kon else "B", a, x, y) for a, (x, y) in v.items() if x != y)
    print("werdyktów", n, "| różnych bez zmian", sum(roz.values()), "| po ujednoliceniu", sum(po.values())); [print("   przed", *k, v) for k, v in sorted(roz.items())]; [print("   PO", *k, v) for k, v in sorted(po.items())]
    # osobno: 4 wyraźne przekroczenia i jedno R tuż pod 25% z szumem między dokumentami
    import numpy as np
    sel = vc.select([(l, h, 0) for l, h in pr.S0], seed=1); d = pr.dane(S=pr.S0, R=[sorted((l, h) for l, h, _ in c.key) for c in sel.controls], wyw=lambda i: .5 if i < 4 else .05, seed=z0); R = d["R"][10]; R["Y"] = [x-.24*q*(1+.5*(-1)**j) for j, (x, q) in enumerate(zip(R["X"], d["D_S"]))]
    w, m, i = porownaj(d, sel, True); print("4 wyraźne + jedno R przy 24%: mój", w["miejsce"][0], m["miejsce"]["E_add"], "| Codex", w["miejsce"][1], {k: i["site"]["total"]["E_add"].get(k) for k in ("point", "upper95")})
