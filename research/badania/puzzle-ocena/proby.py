"""Sztuczne sumy o znanej prawdzie, uszkodzenia i niezależne przeliczenie granic. Bez modelu."""
import json, random, copy, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import ocena as oc
S0 = [(4, h) for h in (0, 1, 2, 3)]+[(9, h) for h in (6, 7)]+[(15, h) for h in (3, 4, 5)]+[(20, h) for h in (9, 10, 12)]
def losR(S, ile, rng):
    o = oc.obsada(S); pula = {l: sorted(map(sorted, oc.zbiory(oc.wzor(d), set(d)))) for l, d in o.items()}; w = []
    while len(w) < ile:
        r = sorted((l, h) for l in o for h in rng.choice(pula[l]))
        if r not in w: w.append(r)
    return w
def tasuj(rng, n):
    while True:
        p = rng.sample(range(n), n)
        if [i % 2 for i in p] != [i % 2 for i in range(n)]: return p
def dane(kon=True, n=None, S=S0, R=None, F=.7, Fe=None, prz=.2, cudza=.1, poz=.4, perm=.3, szk=.2, kl=.5, akt=.15, Fa=None, poza=.3, szum=.25, wyw=.05, wywnet=None, gl=.8, seed=1, nap=.9):
    g = np.random.default_rng(seed); rng = random.Random(seed); n = n or (96 if kon else 48); N = np.full(n, 200.); e = np.round(N*.4); a = np.round(N*akt); b = np.exp(g.normal(0, szum, n)); s = lambda: np.exp(g.normal(0, .05, n))
    k = lambda f, m: (kl*(1-f)*m*b*s()).tolist(); z = k(0, N); wa = lambda f, fe, fa: dict(all=k(f, N), err=k(fe, e), act=k(fa, a))
    o = 2.5*N*np.exp(g.normal(0, .1, n)); wyl = o+szk*N*b; pod = sorted(rng.sample(range(n), 24)); R = R or losR(S, 100, rng); q = np.array(z)[pod]; K = []
    for i, r in enumerate(R):
        t = lambda: np.exp(g.normal(0, .03, 24)); wr = wyw if not callable(wyw) else wyw(i); wn = wr if wywnet is None else wywnet
        X = q*1.1*t(); Y = q*(1-wn)*t() if wywnet is not None else X-wr*q; K.append(dict(glowice=[list(x) for x in r], X=X.tolist(), Y=Y.tolist(), Z=(q*(1.1-F)*t()).tolist(), **(dict(nll_wyl=(o+.05*N*b)[pod].tolist()) if i < 20 else {})))
    G = [dict(lh=list(x), tresc=i % 2 == 0, regula="powtorzenie:1" if i % 2 == 0 else "odleglosc:0.5", sst=100., sse_regula=30. if i < round(gl*len(S)) else 70., sse_pozycyjna=60.) for i, x in enumerate(S)]
    Fe = F if Fe is None else Fe; Fa = F if Fa is None else Fa
    return dict(schemat="puzzle-sumy 3", progi=oc.V3, czesc="sztuczne-koniec" if kon else "sztuczne-B", ziarno=20270101, dokumenty=[f"d{i}" for i in range(n)], podproba=pod, S=[list(x) for x in S], liczby=dict(all=N.tolist(), err=e.tolist(), act=a.tolist()),
        kl=dict(zero=dict(all=z, err=k(0, e), act=k(0, a)), srednia=wa(-.1, -.1, -.1), regula=wa(F, Fe, Fa), pozycyjna=wa(poz, poz, poza), przesunieta=dict(all=k(prz, N)), cudza=dict(all=k(cudza, N)), pozycyjna_przesunieta=dict(all=k(.1, N)), pozycyjna_cudza=dict(all=k(.1, N)), permutacje=None if perm is None else [k(perm, N) for _ in range(20)]),
        nll=dict(oryginal=o.tolist(), zero=wyl.tolist(), regula=(wyl-nap*(wyl-o)).tolist(), pozycyjna=(wyl-.6*(wyl-o)).tolist(), glowice=[(o+szk/20*N*b).tolist() for _ in S]), glowice=G, R=K, D_S=q.tolist(), parametry=dict(regula=3, pozycyjna=3), permutacje_glowic=None if perm is None else [tasuj(rng, len(S)) for _ in range(20)])
zle = 0
def spr(n, ok, x=""):
    global zle; zle += not ok; print("OK " if ok else "ŹLE", n, x)
def oce(d):
    p = Path(sys.argv[1])/"s.json"; p.write_text(json.dumps(d), encoding="utf-8"); return oc.main(p)
def t(n, pole, want, **k):
    r = oce(dane(**k)); v = r.get(pole); v = v["w"] if isinstance(v, dict) else v; spr(f"{n}: {pole} = {want}", v == want, "" if v == want else f"-> {v} {r.get('powod', r.get(pole))}"); return r
for kon in (True, False):
    c = "koniec" if kon else "B"; kw = dict(kon=kon); nie = "nie"
    t(c+" dobra reguła", "wniosek", "tak", **kw); t(c, "P2", "tak", **kw); t(c, "wspolpraca", "tak", **kw); t(c+" wierność 40%", "P1", nie, F=.4, **kw); t(c+" słabo na błędach", "P1", nie, Fe=.3, **kw); t(c+" przesunięta prawie tak dobra", "P1", nie, prz=.6, **kw); t(c+" cudza prawie tak dobra", "P1", nie, cudza=.6, **kw)
    t(c+" naprawa 7%", "P1", nie, nap=.07, **kw); t(c+" naprawa 190%", "P1", nie, nap=1.9, **kw); t(c+" połowa głowic", "P1", nie, gl=.5, **kw); t(c+" permutacja bez straty", "przypisanie", nie, perm=.68, **kw); t(c+" różne reguły bez permutacji", "wniosek", "?", perm=None, **kw)
    t(c+" grupa nieważna", "wniosek", "?", szk=.02, **kw); t(c+" mały mianownik", "P1", "?", kl=.015, **kw); t(c+" mało aktywnych", "P2", "?", akt=.02, **kw); t(c+" treść nie pomaga", "P2", nie, Fa=.32, **kw)
    t(c+" wywołanie wszędzie", "miejsce", nie, wyw=.5, **kw); t(c+" 4 wywołania", "miejsce", "tak", wyw=lambda i: .5 if i < 4 else 0, **kw); t(c+" 5 wywołań", "miejsce", nie, wyw=lambda i: .5 if i < 5 else 0, **kw)
# rozbieżność E_add i E_net: R ważne, reguła w R oddaje jego pracę
d = dane(); q = np.array(d["D_S"])
for r in d["R"]: r["X"] = (q*1.5).tolist(); r["Y"] = (q*1.05).tolist(); r["Z"] = (q*.7).tolist()
x = oce(d)["miejsce"]; spr("E_add ponad limitem, E_net w limicie = ?", x["w"] == "?" and (x["E_add"], x["E_net"]) == (100, 0))
d = dane(); [r.update(Z=list(r["Y"])) for r in d["R"]]; x = oce(d)["miejsce"]; spr("remis Y = Z liczy się jako nie gorsze", x["R_nie_gorsze"] == 100 and x["w"] == "nie")
d = dane(F=.52, szum=.6, Fe=.9); x = oce(d)["P1"]["calosc"]; spr("wierność przy progu", x["w"] in "?tak", (x["w"], round(x["dol"], 4), round(x["p"], 4)))
# wzór pozycyjny sam wystarcza: P1 dla obu, P2 nie
d = dane(poz=.68, poza=.68); [g.update(sse_pozycyjna=31., tresc=True, regula="powtorzenie:1") for g in d["glowice"]]; x = oce(d); spr("wzór pozycyjny wystarcza", (x["P1"]["w"], x["P1_pozycyjna"]["w"], x["P2"]["w"]) == ("tak", "tak", "nie"))
# uwagi z #2768
for kon in (True, False):
    c = "koniec" if kon else "B"
    def jedna(d, perm): [g.update(regula="powtorzenie:1", tresc=True, sse_regula=20.) for g in d["glowice"]]; return d
    x = oce(jedna(dane(kon=kon, perm=None), 0)); spr(c+" jedna reguła wszędzie: niewykonalne, wniosek tak", (x["przypisanie"]["w"], x["wniosek"]) == ("niewykonalne", "tak"))
    d = dane(kon=kon, gl=.5, kl=.015); x = oce(d); spr(c+" mały D0 i słabe głowice: P1 = ?", x["P1"]["w"] == "?", x["P1"].get("powod"))
    def rowno(d, **k):       # te same sumy w każdym dokumencie, więc każda replika daje dokładnie tę samą wartość
        nn = len(d["dokumenty"]); N = d["liczby"]["all"]
        for a, v in k.items():
            if a == "permutacje": d["kl"][a] = [[v*200.]*nn for _ in range(20)]
            else: d["kl"][a] = {m: [v*{"all": 200., "err": 80., "act": 30.}[m]]*nn for m in ("all", "err", "act")}
        d["D_S"] = [d["kl"]["zero"]["all"][i] for i in d["podproba"]]; return d
    kr = dict(zero=1., srednia=1., regula=.3, przesunieta=.5, cudza=.5, pozycyjna=.4, permutacje=.4)
    x = oce(rowno(dane(kon=kon), **kr)); spr(c+" dokładnie 20 pp, 10 pp w P2 i 10 pp w przetasowaniu", [x["P1"]["nad_przesunieta"]["w"], x["P1"]["nad_cudza"]["w"], x["P2"]["w"], x["przypisanie"]["w"]] == ["tak"]*4, [x["P1"]["nad_cudza"]["p"], x["P2"].get("p"), x["przypisanie"].get("p")])
    x = oce(rowno(dane(kon=kon), **dict(kr, przesunieta=.4999, permutacje=.3999))); y = oce(rowno(dane(kon=kon), **dict(kr, pozycyjna=.3999))); spr(c+" tuż pod progiem", (x["P1"]["nad_przesunieta"]["w"], x["przypisanie"]["w"], y["P2"]["w"]) == ("nie",)*3)
    x = oce(rowno(dane(kon=kon), **dict(kr, regula=.5, przesunieta=.75, cudza=.75))); spr(c+" dokładnie 50% wierności", x["P1"]["calosc"]["w"] == x["P1"]["bledy"]["w"] == "tak")
d = dane(); [d["kl"].pop(k) for k in ("pozycyjna_przesunieta", "pozycyjna_cudza")]; x = oce(d); spr("brak kontroli wzoru pozycyjnego blokuje tylko wniosek o nim", (x["P1_pozycyjna"]["w"], x["P1"]["w"], x["P2"]["w"]) == ("?", "tak", "tak"))
d = dane(); d["parametry"]["pozycyjna"] = 2; x = oce(d); spr("nierówne budżety: P2 = ?, P1 bez zmian", (x["P1"]["w"], x["P2"]["w"]) == ("tak", "?"))
# grupy
b = [(l, h) for l in (0, 1) for h in range(6)]; spr("6+6 na brzegu: M 9, M_ext 69", (oc.ile_scislych(b), len(oc.sasiednie(b))) == (9, 69)); b2 = [(l+30, h) for l, h in b]; spr("to samo w 30 i 31", (oc.ile_scislych(b2), len(oc.sasiednie(b2))) == (9, 69))
for n, S in (("6+6 w 5 i 6", [(l+5, h) for l, h in b]), ("6+6 w 5 i 20", [(5+15*l, h) for l, h in b]), ("6+6+6", [(l, h) for l in (3, 9, 20) for h in range(6)]), ("6+3+3", [(3, h) for h in range(6)]+[(l, h) for l in (9, 20) for h in range(3)])): print("   ", n, "M", oc.ile_scislych(S), "M_ext", len(oc.sasiednie(S)))
E = [sorted(z) for z in sorted(oc.sasiednie(b), key=sorted)]; E.sort(key=lambda z: {l for l, _ in z} != {0, 1}); x = oce(dane(S=b, R=E))["miejsce"]; spr("brzeg: limit 6 z 69, 9 ścisłych", (x["limit"], x["osobno"]["scisle"]["grup"], x["osobno"]["sasiednie"]["grup"], x["w"]) == (6, 9, 60, "tak"), x.get("powod", ""))
# uszkodzenia
def u(n, f):
    d = dane(); f(d); r = oce(d); spr("odmowa: "+n, not r["wazne"] and r["wniosek"] == "?", r.get("powod", "PRZESZŁO")[:80])
def zam(d, i, g): d["R"][i]["glowice"] = [list(x) for x in g]
u("NaN", lambda d: d["kl"]["regula"]["all"].__setitem__(3, float("nan"))); u("ujemne KL", lambda d: d["kl"]["regula"]["all"].__setitem__(3, -1.)); u("brak dokumentu", lambda d: d["kl"]["regula"]["all"].pop()); u("powtórzony dokument", lambda d: d["dokumenty"].__setitem__(1, "d0")); u("95 dokumentów", lambda d: d["dokumenty"].pop())
u("99 grup R", lambda d: d["R"].pop()); u("dwie takie same R", lambda d: zam(d, 5, d["R"][6]["glowice"])); u("R = S", lambda d: zam(d, 5, S0)); u("R z KV grupy S", lambda d: zam(d, 5, [(4, h) for h in (0, 1, 2, 6)]+[x for x in d["R"][5]["glowice"] if x[0] != 4])); u("R z innej warstwy", lambda d: zam(d, 5, [(l+(l == 9), h) for l, h in d["R"][5]["glowice"]]))
u("inna obsada KV", lambda d: zam(d, 5, [(4, h) for h in (6, 7, 9, 10)]+[x for x in d["R"][5]["glowice"] if x[0] != 4])); u("inne D_S", lambda d: d["D_S"].__setitem__(0, 1.)); u("inne progi", lambda d: d.update(progi="0"*64)); u("19 permutacji", lambda d: d["kl"]["permutacje"].pop()); u("przetasowanie bez zmiany", lambda d: d["permutacje_glowic"].__setitem__(0, list(range(len(S0))))); u("ta sama reguła z inną rodzajowością", lambda d: d["glowice"][0].update(tresc=False)); u("cztery rodziny", lambda d: [d["glowice"][i].update(regula=f"r{i}:0") for i in range(4)]); u("brak opisu reguły", lambda d: d["glowice"][0].pop("regula"))
u("brak liczby parametrów", lambda d: d.pop("parametry")); u("True jako liczba", lambda d: d["nll"]["zero"].__setitem__(0, True)); u("23 dokumenty podpróby", lambda d: d["podproba"].pop())
u("trzy KV w warstwie S", lambda d: d["S"].__setitem__(4, [4, 12])); u("błędów więcej niż słów", lambda d: d["liczby"]["err"].__setitem__(0, 999.)); u("brak nll R", lambda d: d["R"][19].pop("nll_wyl"))
# granice: wolne przeliczenie pętlą, z definicji
d = dane(szum=.5); r = oce(d)["P1"]["nad_przesunieta"]; ix = np.random.Generator(np.random.PCG64(20270101)).integers(0, 96, (10000, 96)); v = []
z, m, p, q = (d["kl"][a]["all"] for a in ("zero", "srednia", "regula", "przesunieta"))
for w in ix.tolist():
    s = [math.fsum(y[i] for i in w) for y in (z, m, p, q)]; v.append((s[3]-s[2])/min(s[0], s[1]))
v.sort(); spr("granice jak w wolnej pętli", abs(v[499]-r["dol"]) < 1e-12 and abs(v[9500]-r["gora"]) < 1e-12, (round(r["dol"], 4), round(r["gora"], 4)))
print("błędów", zle)
