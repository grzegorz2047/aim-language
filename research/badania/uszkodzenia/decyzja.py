"""Decyzja według PLAN.md: decyzja.py poziom|etap1|etap2 WYNIKI [POZIOM]"""
import json
from pathlib import Path
import sys

import numpy as np

LADDER = ("8", "4", "3", "2")
LOW, HIGH = 0.20, 0.80
TEXTS = {"etap1": "f2fa62964f3e35fa60ff6b9b607822248a77d314c94638c68801021d3a141a06",
         "etap2": "397ffd2ba6f4c182edea1dba2f184ca0ca67a436256297442e79f6ed88dac2c2"}


def gain(r):
    return r[:, 0] - r[:, 1]


def boot(f, n, times=10_000, seed=5):
    rng = np.random.default_rng(seed)
    v = [f(rng.integers(0, n, n)) for _ in range(times)]
    return [float(q) for q in np.percentile(v, [2.5, 97.5])]


def left(base, bad):
    return float(gain(bad).mean() / gain(base).mean())


def rescue(base, bad, kept):
    """Odzysk R. Pierwsza połowa gorsza niż w obu modelach bez ochrony nie liczy się jako zysk."""
    a, b = gain(base), gain(bad)

    def f(i):
        first = min(kept[i, 0].mean(), max(bad[i, 0].mean(), base[i, 0].mean()))
        return (first - kept[i, 1].mean() - b[i].mean()) / (a[i].mean() - b[i].mean())

    return float(f(slice(None))), boot(f, len(a))


def level(data):
    """Pierwsza drabinka z poziomem 20–80%, w niej poziom najbliżej połowy."""
    for kind in "bw":
        if any(kind + b not in data for b in LADDER):
            return None, kind
        ok = [(abs(x - 0.5), kind + b) for b in LADDER if LOW <= (x := left(data["dokladny"], data[kind + b])) <= HIGH]
        if ok:
            return min(ok)[1], kind
    return None, None


def stage1(p4, u24):
    """p4 i u24: przedziały R."""
    if p4[0] > 0.10:
        return "etap 2"
    if p4[1] < 0.20 and u24[0] >= 0.20:
        return "koniec: cztery głowice to za mało, pomaga szersza ochrona warstw 16-24"
    if p4[1] < 0.20 and u24[1] < 0.20:
        return "koniec: ochrona uwagi w warstwach 16-24 nie pomaga przy tym ściśnięciu"
    return "koniec: nierozstrzygnięte"


def stage2(share, p4, ci, others):
    if not LOW <= share <= HIGH:
        return "nieważne: inny stopień uszkodzenia na nowych ciągach"
    best = p4 > max(others)
    if ci[0] >= 0.20 and not best:
        return "pomaga, ale swoistości nie wykazano: co najmniej jeden zestaw kontrolny daje tyle samo"
    if ci[0] >= 0.50:
        return "ochrona 4 głowic ratuje kopiowanie"
    if ci[0] >= 0.20:
        return "ochrona 4 głowic pomaga częściowo"
    if ci[1] >= 0.20:
        return "nierozstrzygnięte"
    return "efekt swoisty, ale za mały" if best and ci[0] > 0 else "nie działa"


def main(what, folder, chosen=None):
    files = {p.stem: np.load(p) for p in Path(folder).glob("*.npz")}
    if {str(f["teksty"]) for f in files.values()} != {TEXTS["etap2" if what == "etap2" else "etap1"]}:
        raise ValueError("wyniki z innych tekstów")
    data = {name: f["wynik"] for name, f in files.items()}
    if what == "etap1" and level(data)[0] != chosen:
        raise ValueError("poziom inny niż wybrany według planu")
    base = data["dokladny"]
    row = lambda r: dict(zip(("błąd 1. połowy", "błąd 2. połowy", "trafienia"), map(float, r.mean(0))), G=float(gain(r).mean()))
    out = {"dokladny": row(base)}
    if what == "poziom":
        for name, r in sorted(data.items()):
            out[name] = {**row(r), "zostaje": left(base, r)}
        out["wybrany poziom"], out["drabinka"] = level(data)
    else:
        bad = data[chosen]
        share = left(base, bad)
        out[chosen] = {**row(bad), "zostaje": share, "przedział": boot(lambda i: gain(bad)[i].mean() / gain(base)[i].mean(), len(base))}
        R = {}
        for name in sorted(n for n in data if n.startswith(chosen + "+")):
            key = name.split("+")[1]
            if key == "T4":
                out[name] = {**row(data[name]), "zostaje": left(base, data[name])}
                continue
            R[key] = rescue(base, bad, data[name])
            out[name] = {**row(data[name]), "R": R[key][0], "przedział R": R[key][1]}
        if what == "etap1":
            out["decyzja"] = stage1(R["P4"][1], R["U24"][1])
        else:
            others = [R[f"K{i:02}"][0] for i in range(20)]
            out["kontrole"] = {"największe R": max(others), "mediana R": float(np.median(others)),
                               "nie gorsze od P4": sum(x >= R["P4"][0] for x in others)}
            out["decyzja"] = stage2(share, *R["P4"], others)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
