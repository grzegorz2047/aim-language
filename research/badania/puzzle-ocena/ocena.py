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
    """Każdy warunek ma postać licznik/mianownik wobec p/q i jest rozstrzygany jako q*licznik wobec p*mianownik, bez dzielenia.
    Dolna granica >= progu wtedy i tylko wtedy, gdy warunek łamie najwyżej 499 z 10000 replik. Iloraz służy tylko do raportu."""
    def __init__(s, koniec, ziarno, n):
        s.k = koniec; s.w = None
        if koniec:
            i = np.random.Generator(np.random.PCG64(ziarno)).integers(0, n, (REP, n)); s.w = np.zeros((REP, n)); np.add.at(s.w, (np.arange(REP)[:, None], i), 1)
    def suma(s, x): return np.concatenate([[math.fsum(x.tolist())], s.w @ x]) if s.k else np.array([math.fsum(x.tolist())])   # [0] = wartość punktowa
    def prog(s, licz, mian, p, q, gora=False, ostro=False):
        if not (np.isfinite(licz).all() and np.isfinite(mian).all() and (mian > 0).all()): return dict(w="?", p=None, powod="nieokreślony iloraz")
        a, b = q*licz, p*mian; ok = a <= b if gora else a > b if ostro else a >= b; v = licz/mian
        if not s.k: return dict(w="tak" if ok[0] else "nie", p=float(v[0]))
        zle = int((~ok[1:]).sum()); r = np.sort(v[1:]); return dict(w="tak" if zle <= LO else "nie" if zle >= HI+1 else "?", p=float(v[0]), dol=float(r[LO]), gora=float(r[HI]), lamie=zle)
def razem(*w):
    w = [x["w"] if isinstance(x, dict) else x for x in w]; return "nie" if "nie" in w else "?" if "?" in w else "tak"
def ocen(d):
    wym(d.get("schemat") == "puzzle-sumy 3" and d.get("progi") == V3 and d.get("czesc") in ("B", "koniec", "sztuczne-B", "sztuczne-koniec"), "schemat, progi lub część")
    kon = d["czesc"].endswith("koniec"); dok = d["dokumenty"]; n = len(dok); wym(len(set(dok)) == n >= (96 if kon else 48), "liczba dokumentów")
    S = [tuple(x) for x in d["S"]]; o = obsada(S); wym(len(set(S)) == len(S) and 12 <= len(S) <= 48 and all(0 <= l < W and 0 <= h < H for l, h in S) and all(len(v) <= 2 for v in o.values()), "grupa S")
    pod = d["podproba"]; wym(len(set(pod)) == len(pod) == 24 and all(type(i) is int and 0 <= i < n for i in pod), "podpróba")
    N = {m: wek(d["liczby"][m], n, "liczby "+m) for m in ("all", "err", "act")}; wym(all((v == np.floor(v)).all() for v in N.values()) and (N["all"] > 0).all() and (N["err"] <= N["all"]).all() and (N["act"] <= N["all"]-1).all(), "liczebności masek")
    P = Proba(kon, d["ziarno"], n); P24 = Proba(kon, d["ziarno"]+1, 24); w = {}; Nm = {m: P.suma(N[m]) for m in N}
    K = lambda a, m: P.suma(wek(d["kl"][a][m], n, f"kl {a} {m}")); L = {a: wek(d["nll"][a], n, "nll "+a) for a in ("oryginal", "zero", "regula")}; LS = {a: P.suma(v) for a, v in L.items()}
    D0 = {m: np.minimum(K("zero", m), K("srednia", m)) for m in N}; d0 = {m: P.prog(D0[m], Nm[m], 1, 50) for m in N}   # 0,02 nata na pozycję; brak pozycji daje "?"
    def pewne(m): return d0[m]["w"] == "tak"
    szk = LS["zero"]-LS["oryginal"]
    # ważność i współpraca
    R = d["R"]; lim, M, ext, sc = grupy(S, [r["glowice"] for r in R]); wym(len(R) >= 20, "R: mniej niż 20 grup"); z24, o24 = (P24.suma(L[a][pod]) for a in ("zero", "oryginal"))
    kontr = [P24.prog(z24-P24.suma(wek(r["nll_wyl"], 24, "nll R")), np.ones_like(z24), 0, 1, ostro=True) for r in R[:20]]; sz = P.prog(szk, Nm["all"], 1, 20)
    wazne = razem(sz, *kontr) == "tak"; w["waznosc"] = dict(w="tak" if wazne else "?", szkoda=sz, lepsza_od_R=dict(Counter(k["w"] for k in kontr)))
    poj = [wek(x, n, "nll głowicy") for x in d["nll"]["glowice"]]; wym(len(poj) == len(S), "pojedyncze głowice"); w["wspolpraca"] = P.prog(szk-sum(P.suma(x)-LS["oryginal"] for x in poj), Nm["all"], 0, 1, ostro=True)
    par = d["parametry"]; wym(all(type(par[x]) is int and par[x] >= 0 for x in ("regula", "pozycyjna")), "liczba parametrów")
    # głowice i przypisania
    G = d["glowice"]; wym([tuple(g["lh"]) for g in G] == S, "lista głowic"); reg = {}
    for g in G:
        wym(type(g["tresc"]) is bool and type(g["regula"]) is str and g["regula"] and reg.setdefault(g["regula"], g["tresc"]) == g["tresc"], "przypisanie reguły")
        for x in ("sse_regula", "sse_pozycyjna", "sst"): wek([g[x]], 1, "głowica "+x)
    wym(len({(r.split(":")[0]) for r in reg}) <= 3, "więcej niż trzy rodziny reguł")
    def glowice(pole):
        k = sum(bool(g["sst"] > 0 and 2*g[pole] <= g["sst"] and (pole != "sse_regula" or not g["tresc"] or g["sse_regula"] < g["sse_pozycyjna"])) for g in G); return dict(w="tak" if 5*k >= 3*len(S) else "nie", dobre=k, z=len(S))
    blad = bool((N["err"] > 0).sum() >= 20 and N["err"].sum() >= 100)
    def P1(a, prz, cudza, pole):
        if not wazne: return dict(w="?", powod="ważność niepotwierdzona")
        if not (blad and pewne("all") and pewne("err")): return dict(w="?", powod="za mały mianownik lub za mało błędów", D0=d0)
        Da, N0 = K(a, "all"), D0["all"]; nap = LS["zero"]-(LS[a] if a in LS else P.suma(wek(d["nll"][a], n, "nll "+a)))
        c = dict(calosc=P.prog(N0-Da, N0, 1, 2), bledy=P.prog(D0["err"]-K(a, "err"), D0["err"], 1, 2), nad_przesunieta=P.prog(K(prz, "all")-Da, N0, 1, 5), nad_cudza=P.prog(K(cudza, "all")-Da, N0, 1, 5),
                 naprawa_min=P.prog(nap, szk, 1, 2), naprawa_max=P.prog(nap, szk, 3, 2, gora=True), glowice=glowice(pole)); return dict(w=razem(*c.values()), D0=d0, **c)
    w["P1"] = p1 = P1("regula", "przesunieta", "cudza", "sse_regula"); poz = all(x in d["kl"] for x in ("pozycyjna", "pozycyjna_przesunieta", "pozycyjna_cudza")) and "pozycyjna" in d["nll"]
    w["P1_pozycyjna"] = P1("pozycyjna", "pozycyjna_przesunieta", "pozycyjna_cudza", "sse_pozycyjna") if poz else dict(w="?", powod="brak własnych kontroli wzoru pozycyjnego")
    # przypisanie konkretnych reguł: niewykonalne tylko przy dowiedzionej jednej regule dla wszystkich głowic
    pe, pi = d["kl"].get("permutacje"), d.get("permutacje_glowic"); r0 = [g["regula"] for g in G]
    if len(reg) == 1: w["przypisanie"] = dict(w="niewykonalne")
    elif pe is None: w["przypisanie"] = dict(w="?", powod="różne reguły bez przetasowania")
    else:
        wym(len(pe) == 20 and type(pi) is list and len(pi) == 20 and all(sorted(x) == list(range(len(S))) and [r0[i] for i in x] != r0 for x in pi), "permutacje: liczba, postać lub przetasowanie bez zmiany"); pe = [P.suma(wek(x, n, "permutacja")) for x in pe]
        w["przypisanie"] = P.prog(sum(x-K("regula", "all") for x in pe), 20*D0["all"], 1, 10) if wazne and pewne("all") else dict(w="?", powod="ważność lub mianownik")
    # P2
    ak = N["act"]; pok = bool(20*ak.sum() >= N["all"].sum() and ak.sum() >= 1000 and (ak > 0).sum() >= 20)
    if p1["w"] != "tak": w["P2"] = dict(w="?", powod="P1 nie przeszło")
    elif "pozycyjna" not in d["kl"]: w["P2"] = dict(w="?", powod="brak wzoru pozycyjnego")
    elif par["regula"] != par["pozycyjna"]: w["P2"] = dict(w="?", powod="nierówne budżety parametrów")
    elif not pok or not pewne("act"): w["P2"] = dict(w="?", powod="pokrycie lub mianownik", aktywne=int(ak.sum()))
    else: w["P2"] = dict(P.prog(K("pozycyjna", "act")-K("regula", "act"), D0["act"], 1, 10), aktywne=int(ak.sum()))
    # przypadkowe miejsce
    ds = wek(d["D_S"], 24, "D_S"); wym(np.array_equal(ds, np.array(d["kl"]["zero"]["all"], float)[pod]), "D_S inne niż wyłączenie S na tych dokumentach"); m = P24.prog(P24.suma(ds), P24.suma(N["all"][pod]), 1, 50)
    X, Y, Z = (np.array([math.fsum(wek(r[k], 24, "R "+k).tolist()) for r in R]) for k in "XYZ"); s0 = math.fsum(ds.tolist()); E = dict(E_add=4*(X-Y) > s0, E_net=4*(s0-Y) > s0, R_nie_gorsze=Y <= Z); l = {k: int(e.sum()) for k, e in E.items()}; sc = np.array(sc)
    osobno = {t: dict(grup=int(q.sum()), **{k: int((e & q).sum()) for k, e in E.items()}) for t, q in (("scisle", sc), ("sasiednie", ~sc))}
    if not wazne or lim is None or m["w"] != "tak": sw = dict(w="?", powod="ważność, za mało grup lub mały D_S")
    else:
        a, b, c = (l[k] <= lim for k in ("E_add", "E_net", "R_nie_gorsze")); wyw = "tak" if a and b else "nie" if not a and not b else "?"; sw = dict(w=razem(wyw, "tak" if c else "nie"), wywolanie=wyw, nie_gorsze="tak" if c else "nie")
    w["miejsce"] = dict(sw, limit=lim, M=M, M_ext=ext, **l, D_S=m, osobno=osobno)
    pr = w["przypisanie"]["w"]; w["wniosek"] = razem(p1, w["miejsce"], "tak" if pr == "niewykonalne" else pr) if wazne else "?"
    return dict(wazne=True, **w)
def main(p):
    try: d = json.loads(open(p, encoding="utf-8").read(), parse_constant=lambda s: (_ for _ in ()).throw(Blad("liczba "+s))); return ocen(d)
    except (Blad, KeyError, TypeError, IndexError, AttributeError, json.JSONDecodeError) as e: return dict(wazne=False, wniosek="?", powod=f"{type(e).__name__}: {e}")
if __name__ == "__main__": r = main(sys.argv[1]); print(json.dumps(r, ensure_ascii=False, indent=1)); sys.exit(0 if r["wazne"] else 2)
