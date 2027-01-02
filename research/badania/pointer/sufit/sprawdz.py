"""Druga droga: czysty Python bez kodu z sufit.py i tabela.py. Odtwarza też liczby z raportu Antigravity.

python sprawdz.py track_a_replay.jsonl.gz WYNIK.json track_a_x86_64.json
"""
import gzip
import json
from math import log
from pathlib import Path
import sys

wspolne = set(json.loads((Path(__file__).resolve().parent.parent / "pospolite.json").read_text("utf8"))["numery"])
dok, tok = {}, {}
with gzip.open(sys.argv[1], "rt", encoding="utf8") as f:
    for r in map(json.loads, f):
        if r["type"] == "doc":
            dok[r["split"], r["doc_id"]] = r
        elif r["type"] == "tok":
            tok[r["split"], r["doc_id"], r["pos"]] = r
wynik = json.loads(Path(sys.argv[2]).read_text("utf8"))
raport = json.loads(Path(sys.argv[3]).read_text("utf8"))
skalar = raport["tuned_hyperparams_no_test_leakage"]["lam_ptr_uni_scalar"]
for zbior in wynik:
    n = {d: r["n_steps"] for (s, d), r in dok.items() if s == zbior}
    pola, po_tokenach, po_dok = {}, 0.0, 0.0
    for (s, d, t), r in tok.items():
        if s != zbior or not r["features"]["match_len"]:
            continue
        cel, p = r["label"]["true_id"], max(r["label"]["base_true_p"], 5e-8)
        h = sum(x[2] for x in r["support"] if x[0] == cel)
        z = log(1 - skalar + skalar * h / p)
        po_tokenach += z / sum(n.values())
        po_dok += z / n[d] / len(n)
        top = min((x for x in r["support"] if x[2] > 0), key=lambda x: (-x[2], x[0]))
        przed = tok.get((s, d, t - 1))
        nr = (r["features"]["match_len"], przed is not None and przed["label"]["true_id"] in wspolne, sum(top[1] > g for g in (0.01, 0.1, 0.5, 0.9)))
        pola.setdefault(nr, []).append((1 / n[d] / len(n), h / p))
    sufit = 0.0
    for v in pola.values():
        if len(v) >= 100:
            sufit += max(sum(w * log(1 - i / 100 + i / 100 * q) for w, q in v) for i in range(96))
    ich = -raport["splits"][zbior]["ptr_only_uniform_k_le_t"]["delta_nll"]
    print(f"{zbior}: sufit {sufit:.6f}, w wynik.json {wynik[zbior]['sufit plan'][0]:.6f} | jedna λ={skalar}: po tokenach {po_tokenach:.6f}, "
          f"po dokumentach {po_dok:.6f}, w raporcie {ich:.6f}")
