"""Sprawdziany porównania A/B na SmolLM2 i pokazowy przykład: oryginał obok INT4.

    python research/debugger/checks/ab_smol.py
"""

import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from netdbg import ab, weights
from netdbg.causes import identify
from netdbg.model import Model, fetch

TEXT = "The capital of France is"
SENTENCES = [TEXT, "Lena has a blue bike. Marek has a red bike. The bike that Lena has is", "The cat sat on the mat. The cat sat on the",
             "The opposite of hot is", "One, two, three, four,", "My brother forgot his umbrella, so when it started to rain he got"]


def main():
    folder = fetch()
    m = identify(Model.load(folder), folder)

    def side(model=m, edits=(), texts=(TEXT,), about=None):
        return ab.Side(model, [m.encode(t) for t in texts], list(texts), edits, about)

    def look(a, b, **o):
        r = ab.compare(a, b, causes=False, **o)
        rel = np.array(r["sentences"][0]["rel"])
        f = ab.first(rel)
        return r, rel, f and (r["stages"][f["stage"]], f["word"])
    checks = {}
    equal = [look(side(texts=[t]), side(texts=[t]), where="wszystkie") for t in SENTENCES]
    checks["A = B, zdań z różnicą dokładnie zero"] = sum(np.count_nonzero(x[1]) == 0 and x[0]["distance"]["effect"] == 0 for x in equal)
    right, tried = 0, 0
    for l in (0, 7, 15, 16, 23, 29):
        for edit, stage in ((f"L{l}.H3*0.5", "uwaga"), (f"L{l}.MLP*0.5", "MLP")):
            tried += 1
            right += look(side(), side(edits=[edit]))[2] == (f"L{l} {stage}", 0)
        for kind in ("uwaga", "MLP"):
            tried += 1
            right += look(side(), side(weights.round_model(m, 4, [f"L{l}.{kind}"])))[2] == (f"L{l} {kind}", 0)
    checks["zmiana w jednej warstwie, trafione pierwsze miejsce"] = f"{right} z {tried}"
    k, before = 3, []
    for edit in (f"L5.H2[{k}]=off", f"L20.MLP[{k}]=off"):
        _, rel, f = look(side(), side(edits=[edit]))
        before.append(np.count_nonzero(rel[:, :k]) == 0 and f[1] == k)
    checks["zmiana przy słowie 3, wcześniejsze słowa dokładnie równe"] = f"{sum(before)} z {len(before)}"
    r = ab.compare(side(), side(edits=["L16.H0=off"]))
    checks["L16.H0=off: pierwsza na obu listach i dokładny powrót"] = [r[key][0]["part"] == "L16.H0" and r[key][0]["share"] == 1 for key in ("restore", "insert")] + [r["exact"]]
    checks["L16.H0=off: sekundy, jedno zdanie, 300 części z obu stron"] = r["seconds"]
    one = weights.round_model(m, 4, ["L12.MLP"])
    r = ab.compare(side(), side(one))
    checks["tylko L12.MLP w INT4: pierwsza na obu listach i dokładny powrót"] = [r[key][0]["part"] == "L12.MLP" and r[key][0]["share"] == 1 for key in ("restore", "insert")] + [r["exact"]]
    print(json.dumps(checks, ensure_ascii=False, indent=1), flush=True)

    out = {"sprawdziany": checks, "przyklad": {}}
    for kind in ("int8", "int4"):
        t = time.time()
        small, about = ab.build(m, {"round": kind})
        rounding = time.time() - t
        a, b = side(texts=SENTENCES), side(small, texts=SENTENCES, about=about)
        for where in ab.PLACES:
            r = ab.compare(a, b, where=where, causes=kind == "int4")
            swap = {key: [{"part": x["part"], "share": x["share"], **{k: x["gone"][k] for k in ("effect", "sd", "helps", "n")}} for x in r[key] if x["gone"]["n"]] for key in ("restore", "insert")}
            out["przyklad"][f"{kind}, {where}"] = {
                "odleglosc": r["distance"], "sekundy": r["seconds"], "zaokraglanie_s": round(rounding, 1), "kontrola": r["exact"], **swap,
                "zmiana_szansy": {k: r["change"][k] for k in ("effect", "sd", "helps", "n")},
                "zdania": [{"tekst": s, "odleglosc": x["distance"], "slowo": x["word"], "od_warstwy": None if x["word"] is None else x["since"][x["word"]],
                            "slow_z_inna_odpowiedzia": sum(v is not None for v in x["since"]), "slow": len(x["since"]),
                            "odpowiedz_na_koncu": [x["answers"][0][-1][-1], x["answers"][1][-1][-1]],
                            "pierwsza": ab.first(x["rel"]), "znaczaca": ab.first(x["rel"], ab.LIMIT), "stan_na_koncu": float(np.mean(x["rel"][-2]))} for s, x in zip(SENTENCES, r["sentences"])]}
            print(kind, where, r["distance"]["effect"], r["seconds"], "s", flush=True)
    (HERE / "ab_smol.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")


if __name__ == "__main__":
    main()
