"""Niezależne przeliczenie raportu „Słowa w TinyASR” z surowych tabel. Bez modelu i bez kodu sesji."""
import json, subprocess, sys, collections
import numpy as np
B = "origin/claude/tinyasr-slowa:research/tinyasr-slowa/"
g = lambda f: json.loads(subprocess.run(["git", "show", B + f], capture_output=True, check=True).stdout)
A, W, P, R = g("wyniki_a.json"), g("wyniki_b.json"), g("po_fakcie.json"), g("rozstrzygniecia.json")
rng = np.random.default_rng(2027)
def ci(strata, q=(2.5, 97.5), n=10000):
    k = sum(map(len, strata)); s = sum(x[rng.integers(0, len(x), (n, len(x)))].sum(1) for x in strata) / k
    return [round(100 * float(v), 1) for v in (sum(x.sum() for x in strata) / k, *np.percentile(s, q))]
G = ("początek", "środek", "koniec"); S = A["surowe"]
print("pary", {k: len(v) for k, v in A["pary"].items()}, "homofony", len(W["pary"]))
base = None
for L in range(18):
    c = {t: [np.array(S[t][x][L]) for x in G] for t in S}
    acc = ci([x[:, 0] for x in c["słowo"]]); adv = ci([x[:, 1] for x in c["słowo"]])
    if base is None: base = [x[:, 1] for x in c["słowo"]]
    d = ci([x[:, 1] - b for x, b in zip(c["słowo"], base)], (.14, 99.86))
    print(L, "traf", acc, "przew", adv, "wobec dźwięku 99,7%", d, "głos", ci([x[:, 0] for x in c["głos"]])[0:2], "słowo wygrywa", ci([x[:, 0] for x in c["słowo czy głos"]])[0])
print("losowe wagi, wyjście:", [round(100 * A["serie"][f"losowe wagi {s}"]["słowo"]["podobne"]["przewaga"][17]["wynik"][0], 1) for s in (1, 2, 3)])
# homofony z listy zdań
Z = W["zdania"]; V = W["glosy_w_probie"]; print("głosy B", V, "inny dźwięk:", W["ten_sam_dzwiek"])
for side in ("przed", "po"):
    for only in (True, False):
        per = collections.defaultdict(list); shift = collections.defaultdict(list)
        for z in Z:
            if z["warunek"] == side and z["glos"] in V and (z["slyszalne"] or not only):
                per[z["para"], z["glos"]].append(z)
        good, sh = collections.defaultdict(list), collections.defaultdict(list)
        for (p, v), zs in per.items():
            good[p] += [z["zapisano"] == z["znaczenie"] for z in zs]
            sh[p].append(np.mean([z["roznica_ocen"] for z in zs if z["znaczenie"] == 0]) - np.mean([z["roznica_ocen"] for z in zs if z["znaczenie"] == 1]))
        x = np.array([np.mean(v) for v in good.values()]); y = np.array([np.mean(v) for v in sh.values()])
        print(side, "słyszalne" if only else "wszystkie", len(x), "par; dobrze", ci([x]), "; przesunięcie", [v / 100 for v in ci([y])], "mediana", round(float(np.median(y)), 2), "dodatnich", int((y > 0).sum()))
    # zdania wymagające słowa innego niż domyślne (zapis w zdaniu bez podpowiedzi)
    default = {(z["para"], z["glos"]): z["zapisano"] for z in Z if z["warunek"] == "bez podpowiedzi"}
    need = [z for z in Z if z["warunek"] == side and z["glos"] in V and z["slyszalne"] and default[z["para"], z["glos"]] != z["znaczenie"]]
    print(side, "wbrew domyślnemu:", sum(z["zapisano"] == z["znaczenie"] for z in need), "z", len(need))
for z in Z:
    if z["para"] in ("kot/kod",) and z["glos"] in V and not z["warunek"].startswith("obce"): print(z["glos"], z["warunek"], z["znaczenie"], z["roznica_ocen"], z["tekst"])
print(json.dumps(R, ensure_ascii=False)[:2500])
