"""Niezależny oceniacz rundy Puzzle według PROGI-V3 (SHA-256 71420d59...). Czyta tylko sumy po dokumentach, bez modelu i tekstów.
Użycie: ocena.py sumy.json. Wynik każdego warunku: "tak", "nie" albo "?" (nierozstrzygnięte)."""
import sys, json, math, itertools
from collections import Counter
import numpy as np
V3 = "71420d593c643f6f8f25b13183d18e3274fdd0bfdcd1149b38b865c4414dcc11"
REP, LO, HI, W, H, KV = 10000, 499, 9500, 32, 15, 5          # LO/HI: 500. wartość od dołu i od góry po sortowaniu
class Blad(ValueError): pass
def wym(c, t):
    if not c: raise Blad(t)
def wek(x, n, t, ujemne=False):
    wym(type(x) is list and len(x) == n and all(type(v) in (int, float) and math.isfinite(v) for v in x), t+": liczba lub postać danych")
    wym(ujemne or min(x) >= 0, t+": wartość ujemna"); return np.array(x, float)
# --- grupy R ---
def obsada(g):
    """warstwa -> {grupa KV: głowice}"""
    o = {}
    for l, h in g: o.setdefault(l, {}).setdefault(h//3, set()).add(h)
    return o
def wzor(d): return tuple(sorted(len(v) for v in d.values()))
def zbiory(p, zakaz):
    """wszystkie zbiory głowic jednej warstwy o obsadzie p, bez zakazanych grup KV"""
    w = set()
    for gr in itertools.permutations([k for k in range(KV) if k not in zakaz], len(p)):
        for cz in itertools.product(*(itertools.combinations(range(3*g, 3*g+3), n) for g, n in zip(gr, p))): w.add(frozenset(h for c in cz for h in c))
    return w
def ile_scislych(S): return math.prod(len(zbiory(wzor(d), set(d))) for d in obsada(S).values())
def sasiednie(S):
    """ścisłe i przeniesione o -1, 0, +1 bez zlewania warstw, po usunięciu powtórzeń"""
    o = obsada(S); L = sorted(o); w = set()
    for d in itertools.product((-1, 0, 1), repeat=len(L)):
        c = [l+x for l, x in zip(L, d)]
        if len(set(c)) < len(c) or min(c) < 0 or max(c) >= W: continue
        for cz in itertools.product(*(zbiory(wzor(o[l]), set(o.get(t, {}))) for l, t in zip(L, c))): w.add(frozenset((t, h) for t, z in zip(c, cz) for h in z))
    return w
def grupy(S, R):
    """sprawdza listę R, zwraca (limit, M, M_ext) albo limit None = nierozstrzygnięte"""
    o = obsada(S); M = ile_scislych(S); ext = None; zb = [frozenset(map(tuple, r)) for r in R]
    wym(all(len(z) == len(r) == len(S) for z, r in zip(zb, R)) and len(set(zb)) == len(zb), "R: rozmiar lub powtórzenie")
    def scisla(z):
        q = obsada(z); return q.keys() == o.keys() and all(wzor(q[l]) == wzor(o[l]) and not q[l].keys() & o[l].keys() for l in o)
    s = [scisla(z) for z in zb]; wym(all(0 <= l < W and 0 <= h < H for z in zb for l, h in z), "R: poza siecią")
    if M >= 29:
        wym(all(s), "R: grupa spoza warstw S, zła obsada albo wspólne KV"); wym(len(zb) == min(M, 100), "R: liczba grup"); return (4 if M >= 100 else M//10), M, None, s
    E = sasiednie(S); ext = len(E); wym(set(zb) <= E, "R: niedozwolona grupa")
    if ext < 29: return None, M, ext, s
    wym(len(zb) == min(ext, 100) and sum(s) == M, "R: liczba grup"); return (4 if ext >= 100 else ext//10), M, ext, s
# --- statystyka ---
class Proba:
    def __init__(s, koniec, ziarno, n):
        s.k = koniec; s.w = None
        if koniec:
            i = np.random.Generator(np.random.PCG64(ziarno)).integers(0, n, (REP, n)); s.w = np.zeros((REP, n)); np.add.at(s.w, (np.arange(REP)[:, None], i), 1)
    def suma(s, x): return np.concatenate([[x.sum()], s.w @ x]) if s.k else np.array([x.sum()])   # [0] = wartość punktowa
    def prog(s, v, t, gora=False, ostro=False):
        """v >= t (albo v <= t dla gora); ostro: znak ścisły"""
        if not np.isfinite(v).all(): return dict(w="?", p=None, powod="nieokreślony iloraz")
        ok = (lambda a: a <= t) if gora else (lambda a: a > t if ostro else a >= t); p = float(v[0])
        if not s.k: return dict(w="tak" if ok(p) else "nie", p=p)
        q = np.sort(v[1:]); d, g = float(q[LO]), float(q[HI]); zla = d if gora else g
        return dict(w="tak" if ok(g if gora else d) else "nie" if not ok(zla) else "?", p=p, dol=d, gora=g)
def razem(*w):
    w = [x["w"] if isinstance(x, dict) else x for x in w]; return "nie" if "nie" in w else "?" if "?" in w else "tak"
def ocen(d):
    wym(d.get("schemat") == "puzzle-sumy 1" and d.get("progi") == V3 and d.get("czesc") in ("B", "koniec", "sztuczne-B", "sztuczne-koniec"), "schemat, progi lub część")
    kon = d["czesc"].endswith("koniec"); dok = d["dokumenty"]; n = len(dok); wym(len(set(dok)) == n >= (96 if kon else 48), "liczba dokumentów")
    S = [tuple(x) for x in d["S"]]; o = obsada(S); wym(len(set(S)) == len(S) and 12 <= len(S) <= 48 and all(0 <= l < W and 0 <= h < H for l, h in S) and all(len(v) <= 2 for v in o.values()), "grupa S")
    pod = d["podproba"]; wym(len(set(pod)) == len(pod) == 24 and all(type(i) is int and 0 <= i < n for i in pod), "podpróba")
    N = {m: wek(d["liczby"][m], n, "liczby "+m) for m in ("all", "err", "act")}; wym(all((v == np.floor(v)).all() for v in N.values()) and (N["all"] > 0).all() and (N["err"] <= N["all"]).all() and (N["act"] <= N["all"]-1).all(), "liczebności masek")
    K = lambda a, m: wek(d["kl"][a][m], n, f"kl {a} {m}"); L = {a: wek(d["nll"][a], n, "nll "+a) for a in ("oryginal", "zero", "regula", "pozycyjna")}
    P = Proba(kon, d["ziarno"], n); P24 = Proba(kon, d["ziarno"]+1, 24); w = {}; Na = P.suma(N["all"])
    def D0(m):
        k = P.suma(N[m])
        with np.errstate(all="ignore"): v = np.minimum(P.suma(K("zero", m)), P.suma(K("srednia", m)))/k
        return v, P.prog(v, .02) if k[0] else dict(w="nie", p=None)
    def F(a, m):
        with np.errstate(all="ignore"): return 1-P.suma(a if isinstance(a, np.ndarray) else K(a, m))/P.suma(N[m])/D0(m)[0]
    # ważność i współpraca
    R = d["R"]; lim, M, ext, sc = grupy(S, [r["glowice"] for r in R]); szk = (P.suma(L["zero"])-P.suma(L["oryginal"]))/Na
    wym(len(R) >= 20, "R: mniej niż 20 grup"); a24 = {a: L[a][pod] for a in ("oryginal", "zero")}
    kontr = [P24.prog(P24.suma(a24["zero"])-P24.suma(wek(r["nll_wyl"], 24, "nll R")), 0, ostro=True) for r in R[:20]]
    w["waznosc"] = dict(w="tak" if razem(P.prog(szk, .05), *kontr) == "tak" else "?", szkoda=P.prog(szk, .05), lepsza_od_R=dict(Counter(k["w"] for k in kontr)))
    poj = [wek(x, n, "nll głowicy") for x in d["nll"]["glowice"]]; wym(len(poj) == len(S), "pojedyncze głowice")
    w["wspolpraca"] = P.prog(((P.suma(L["zero"])-P.suma(L["oryginal"]))-sum(P.suma(x)-P.suma(L["oryginal"]) for x in poj))/Na, 0, ostro=True)
    # P1: dla reguły i osobno dla wzoru pozycyjnego
    bl = N["err"][N["err"] > 0]; blok = "tak" if len(bl) >= 20 and bl.sum() >= 100 else "?"; d0 = {m: D0(m)[1] for m in ("all", "err")}; moc0 = "tak" if blok == "tak" and razem(*d0.values()) == "tak" else "?"
    def P1(a, prz, cudza):
        if moc0 != "tak": return dict(w="?", powod="za mały mianownik lub za mało błędów", D0=d0)
        f = F(a, "all"); nap = (P.suma(L["zero"])-P.suma(L[a]))/(P.suma(L["zero"])-P.suma(L["oryginal"])) if w["waznosc"]["w"] == "tak" else np.array([np.nan])
        c = dict(calosc=P.prog(f, .5), bledy=P.prog(F(a, "err"), .5), nad_przesunieta=P.prog(f-F(prz, "all"), .2), nad_cudza=P.prog(f-F(cudza, "all"), .2), naprawa_min=P.prog(nap, .5), naprawa_max=P.prog(nap, 1.5, gora=True))
        return dict(w=razem(*c.values()), D0=d0, **c)
    G = d["glowice"]; wym([tuple(g["lh"]) for g in G] == S, "lista głowic"); dobre = 0
    for g in G:
        r, p, t = (wek([g[x]], 1, "głowica "+x)[0] for x in ("sse_regula", "sse_pozycyjna", "sst")); wym(type(g["tresc"]) is bool, "rodzaj reguły"); dobre += bool(t > 0 and 2*r <= t and (not g["tresc"] or r < p))
    gl = dict(w="tak" if 5*dobre >= 3*len(S) else "nie", dobre=dobre, z=len(S)); p1 = P1("regula", "przesunieta", "cudza"); p1["glowice"] = gl; p1["w"] = razem(p1, gl); w["P1"] = p1
    poz = P1("pozycyjna", "pozycyjna_przesunieta", "pozycyjna_cudza"); dp = sum(bool(g["sst"] > 0 and 2*g["sse_pozycyjna"] <= g["sst"]) for g in G); poz["glowice"] = dict(w="tak" if 5*dp >= 3*len(S) else "nie", dobre=dp, z=len(S)); poz["w"] = razem(poz, poz["glowice"]); w["P1_pozycyjna"] = poz
    pe = d["kl"]["permutacje"]
    if pe is None: w["przypisanie"] = dict(w="niewykonalne")
    else:
        wym(len(pe) == 20, "liczba permutacji"); w["przypisanie"] = dict(w="?") if moc0 != "tak" else P.prog(F("regula", "all")-sum(F(wek(x, n, "permutacja"), "all") for x in pe)/20, .1)
    # P2
    ak = N["act"]; pok = bool(20*ak.sum() >= N["all"].sum() and ak.sum() >= 1000 and (ak > 0).sum() >= 20)
    if p1["w"] != "tak": w["P2"] = dict(w="?", powod="P1 nie przeszło")
    elif not pok or D0("act")[1]["w"] != "tak": w["P2"] = dict(w="?", powod="pokrycie lub mianownik", aktywne=int(ak.sum()))
    else: w["P2"] = dict(P.prog(F("regula", "act")-F("pozycyjna", "act"), .1), aktywne=int(ak.sum()))
    # przypadkowe miejsce
    ds = wek(d["D_S"], 24, "D_S"); wym(np.array_equal(ds, K("zero", "all")[pod]), "D_S inne niż wyłączenie S na tych dokumentach"); m = P24.prog(P24.suma(ds)/P24.suma(N["all"][pod]), .02)
    X, Y, Z = (np.array([wek(r[k], 24, "R "+k).sum() for r in R]) for k in "XYZ"); s0 = ds.sum(); e1, e2, e3 = 4*(X-Y) > s0, 4*(s0-Y) > s0, Y <= Z; l = [int(e.sum()) for e in (e1, e2, e3)]
    if lim is None or m["w"] != "tak": sw = dict(w="?", powod="za mało grup lub mały D_S")
    else:
        wyw = "tak" if l[0] <= lim and l[1] <= lim else "nie" if l[0] > lim and l[1] > lim else "?"; sw = dict(w=razem(wyw, "tak" if l[2] <= lim else "nie"), wywolanie=wyw, nie_gorsze="tak" if l[2] <= lim else "nie")
    w["miejsce"] = dict(sw, limit=lim, M=M, M_ext=ext, E_add=l[0], E_net=l[1], R_nie_gorsze=l[2], D_S=m, scisle=sum(sc), sasiednie=len(sc)-sum(sc))
    pr = w["przypisanie"]["w"]; w["wniosek"] = "?" if w["waznosc"]["w"] != "tak" else razem(p1, w["miejsce"], "tak" if pr == "niewykonalne" else pr)
    return dict(wazne=True, **w)
def main(p):
    try: d = json.loads(open(p, encoding="utf-8").read(), parse_constant=lambda s: (_ for _ in ()).throw(Blad("liczba "+s))); return ocen(d)
    except (Blad, KeyError, TypeError, IndexError, AttributeError, json.JSONDecodeError) as e: return dict(wazne=False, wniosek="?", powod=f"{type(e).__name__}: {e}")
if __name__ == "__main__": r = main(sys.argv[1]); print(json.dumps(r, ensure_ascii=False, indent=1)); sys.exit(0 if r["wazne"] else 2)
