"""Sprawdziany mapy przyczyn: sieci losowe, mała sieć ze znaną odpowiedzią i ciągi robocze w SmolLM2.

    python research/debugger/checks/causes.py            pełne, kilka minut
    python research/debugger/checks/causes.py --male     bez SmolLM2
"""

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from netdbg import synthetic
from netdbg.causes import METHODS, Causes, identify, repeated
from netdbg.model import Model, fetch

SENTENCES = [synthetic.SENTENCE, "ryba kot", "droga okno lampa ser okno"]
CIRCUIT = ("L16.H0", "L17.H3", "L18.H6", "L18.H7")


def effects(r):
    return {x["piece"]: x["effect"] for x in r["parts"]}


def short(r, count=20):
    keep = ("piece", "effect", "sd", "helps", "n", "share", "mark")
    return {"method": r["method"], "measure": r["measure"], "texts": len(r["texts"]), "seconds": r["seconds"], "loss": float(np.mean(r["loss"])),
            "parts": [{k: x[k] for k in keep} for x in r["parts"][:count]],
            "pairs": [{"pieces": x["pieces"], "together": x["together"]["effect"], "extra": x["extra"]["effect"], "extra_sd": x["extra"]["sd"]}
                      for x in sorted(r["pairs"] or [], key=lambda x: -x["extra"]["effect"])]}


def main():
    out = {"losowe": {}, "mala": {}}
    for method in METHODS:
        one, many = [], []
        for seed in range(10):   # Sieci, w których nikt niczego nie wszczepił.
            m = synthetic.control(seed)
            c = Causes(m)
            for text in SENTENCES:
                one += [abs(v) for v in effects(c.run([m.encode(text)], method=method, pairs=False)).values()]
            r = c.run(repeated(m, 1, 32).tolist(), kind="ciagi", method=method, pairs=False)
            many += [abs(v) for v in effects(r).values()]
        out["losowe"][method] = {name: {"mediana": float(np.median(v)), "99 centyl": float(np.percentile(v, 99)), "najwiekszy": max(v), "pomiarow": len(v)}
                                 for name, v in (("jedno zdanie", one), ("średnia z 32 ciągów", many))}
        m = synthetic.planted()
        r = Causes(m).run([m.encode(synthetic.SENTENCE)], method=method)
        out["mala"][method] = {"najwazniejsze": [x["piece"] for x in r["parts"][:2]], **short(r, 4)}
        out["mala"][method]["pairs"] = out["mala"][method]["pairs"][:3]
    if "--male" not in sys.argv:
        folder = fetch()
        m = identify(Model.load(folder), folder)
        c = Causes(m)
        out["ciagi_robocze"] = {}
        for method in METHODS:
            r = c.run(repeated(m, 1, 32).tolist(), kind="ciagi", method=method)
            heads = [x["piece"] for x in r["parts"] if ".H" in x["piece"]]
            out["ciagi_robocze"][method] = {"miejsce_wsrod_270_glowic": {h: heads.index(h) + 1 for h in CIRCUIT},
                                            "miejsce_wsrod_300_czesci": {h: [x["piece"] for x in r["parts"]].index(h) + 1 for h in CIRCUIT},
                                            "glowice": short({**r, "parts": [x for x in r["parts"] if ".H" in x["piece"]], "pairs": None})["parts"],
                                            **short(r)}
            print(method, out["ciagi_robocze"][method]["miejsce_wsrod_270_glowic"], r["seconds"], "s", flush=True)
        (HERE / "causes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("losowe",)}, ensure_ascii=False, indent=1))
    for method, x in out["mala"].items():
        print("mała sieć,", method, x["najwazniejsze"])


if __name__ == "__main__":
    main()
