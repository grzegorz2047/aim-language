"""Niezależne sprawdzenie próby INT3 z zapisu przy każdym tokenie. Napisane przed wynikami.

python sprawdz_int3.py sub4_int3_replay.jsonl.gz RAPORT.json

ACCEPT (#2370-#2372): na obu nowych zbiorach dolne końce zysku P nad M1, K1 i K2 powyżej 0 i odzysk co najmniej 10% straty (punkt).
Osobno: czy ACCEPT jest wykluczony, bo górny koniec odzysku jest poniżej 10%. Ten przedział losuje razem zysk i stratę,
więc pochodzi z raportu: zapis nie ma błędu zdrowego modelu dla każdego dokumentu (#2384).
"""
import gzip
import json
from math import log
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import regula

ILE = {"oasst1_seen20": 20, "oasst1_fresh30": 30, "stdlib_seen20": 20, "stdlib_fresh40": 40}


def czytaj(plik):
    meta, dok = None, {}
    with gzip.open(plik, "rt", encoding="utf8") as f:
        for r in map(json.loads, f):
            if r["type"] == "meta":
                meta = r
            elif r["type"] == "doc":
                dok[r["split"], r["doc_id"]] = {"n": r["n"], "srednie": r["mean_nll"], "t": []}
            else:
                dok[r["s"], r["id"]]["t"].append(r)
    return meta, dok


def sprawdz_dokument(nazwa, d, okno):
    """Podpowiedzi liczone od nowa z samych tokenów. Zwraca średni błąd i największe odstępstwa od zapisu."""
    t = d["t"]
    if [x["pos"] for x in t] != list(range(d["n"])):
        raise ValueError(f"brakuje miejsc: {nazwa}")
    y = np.array([x["y"] for x in t])
    u, g, dl = regula.podpowiedzi(y, nazwa)
    cel, nr = np.searchsorted(u, y), np.arange(len(y))
    if [x["dl"] for x in t] != dl.tolist():
        raise ValueError(f"inna długość zgodności: {nazwa}")
    odstep = blad = 0.0
    for k, v in (("P", "P"), ("K1", f"K1-{okno}"), ("K2", "K2")):
        h = g[v][nr, cel] / np.maximum(g[v].sum(1), 1)
        odstep = max(odstep, np.abs(h - [x["h" + k] for x in t]).max())
        # Bez podpowiedzi błąd musi być taki jak w M1. Z podpowiedzią λ da się odtworzyć i musi być setną z zakresu 0-0,95.
        for i, x in enumerate(t):
            if x["m1"] < 1e-3:
                continue
            q = np.exp(-x["nll_" + k])
            if not g[v][i].any():
                blad = max(blad, abs(q - x["m1"]) / x["m1"])
            elif abs(h[i] - x["m1"]) > 0.01:
                lam = (q - x["m1"]) / (h[i] - x["m1"])
                blad = max(blad, abs(lam - np.clip(round(lam * 100) / 100, 0, 0.95)))
    e = {k: float(np.mean([x["nll_" + k] for x in t])) for k in ("P", "K1", "K2")}
    e |= {k: float(np.mean([-log(max(x[k.lower()], 5e-8)) for x in t])) for k in ("M0", "M1")}
    # Średnie w zapisie powstały z pełnej dokładności, więc to ich używamy w decyzji.
    return d["srednie"], odstep, blad, max(abs(e[k] - d["srednie"][k]) for k in e)


def przedzial(x):
    los = np.random.default_rng(5).integers(0, len(x), (10000, len(x)))
    return [float(x.mean()), *map(float, np.percentile(x[los].mean(1), (2.5, 97.5)))]


def znajdz(x, klucz):
    """Wszystkie wartości danego klucza w raporcie."""
    if isinstance(x, dict):
        return [v for k, v in x.items() if k == klucz] + [w for v in x.values() for w in znajdz(v, klucz)]
    return [w for v in x for w in znajdz(v, klucz)] if isinstance(x, list) else []


def ocen(meta, dok, raport):
    zamr = raport["pre_registered_frozen_verdict"]
    odz = {s: zamr["pointer_only_recovery_" + s] for s in ("oasst1_fresh30", "stdlib_fresh40")}
    fp32 = {s: raport["results"][s + "_verdict"]["mean_nll"]["FP32_M0"] for s in odz}
    ile = {s: sum(k[0] == s for k in dok) for s in ILE}
    teksty = {k: tuple(x["y"] for x in d["t"]) for k, d in dok.items()}
    out = {"dokumenty": ile, "komplet": ile == ILE and len(set(teksty.values())) == len(teksty)}
    zle = []
    for s in ILE:
        w = [sprawdz_dokument(k[1], d, meta["okno_k1"]) for k, d in dok.items() if k[0] == s]
        if not w:
            continue
        zle.append([max(x[i] for x in w) for i in (1, 2, 3)])
        e = {k: np.array([x[0][k] for x in w]) for k in ("M0", "M1", "K1", "K2", "P", "TempOnly")}
        out[s] = {"błąd": {k: float(v.mean()) for k, v in e.items()}, "zysk P": {k: przedzial(e[k] - e["P"]) for k in ("M1", "M0", "TempOnly", "K1", "K2")}}
        if s in fp32:
            strata = float(e["M0"].mean()) - fp32[s]
            out[s]["strata"] = strata
            out[s]["odzysk P, %"] = 100 * out[s]["zysk P"]["M1"][0] / strata if strata > 0 else None
            out[s]["odzysk z raportu, %"] = [odz[s]["pointer_only_recovery_pct"], *(odz[s]["pointer_only_recovery_ci95_pct_descriptive"] or [None, None])]
    if zle:
        out["największe odstępstwa od zapisu (udział, λ, średnia)"] = np.max(zle, 0).tolist()
    zgodne = znajdz(raport, "r1_oasst1_val_sha256_match")
    out["tokeny doboru"] = zamr["lambda_train_total_tokens"]
    out["dane w porządku"] = out["komplet"] and out["tokeny doboru"] >= 50000 and bool(zgodne) and all(x is True for x in zgodne)
    out["werdykt raportu"] = zamr["verdict"]
    if not out["dane w porządku"] or any(out[s]["odzysk P, %"] is None for s in fp32):
        out["werdykt"] = "REVISE"
        return out
    out["ACCEPT"] = all(out[s]["odzysk P, %"] >= 10 and all(out[s]["zysk P"][k][1] > 0 for k in ("M1", "K1", "K2")) for s in fp32)
    gora = [out[s]["odzysk z raportu, %"][2] for s in fp32]
    out["ACCEPT wykluczony"] = any(g is not None and g < 10 for g in gora)
    out["werdykt"] = "ACCEPT" if out["ACCEPT"] else "REVISE"
    return out


if __name__ == "__main__":
    with open(sys.argv[2], encoding="utf8") as f:
        print(json.dumps(ocen(*czytaj(sys.argv[1]), json.load(f)), ensure_ascii=False, indent=1))
