"""Ocena raportu bloków według zasad z OCZEKIWANIA-etap0.md (sha256 cba7831a...).

Prawda odniesienia pochodzi z nazw węzłów (ścieżka modułu). Rodzaj jest znaleziony, gdy dla
każdego egzemplarza jakiś rodzaj z raportu (albo grupa rodzajów o wspólnym szablonie) ma wystąpienie
z Jaccardem >= 0,8 i ma co najmniej tyle wystąpień, ile egzemplarzy.
"""
import json
import re
import sys
from collections import defaultdict

import onnx


def references(model, kind):
    names = [n.name for n in model.graph.node]
    layer_of = [int(m.group(1)) if (m := re.search(r"/layers\.(\d+)/", s)) else None for s in names]
    groups = defaultdict(lambda: defaultdict(list))

    def add(ref, key, i):
        groups[ref][key].append(i)

    lfm3 = kind.startswith("lfm3")
    full = {2, 6, 10, 14, 18, 22} if lfm3 else set()
    for i, s in enumerate(names):
        L = layer_of[i]
        if re.search(r"/(operator|ffn|post_operator|post_ffn|input|post_attention)_layernorm/|final_norm_layernorm", s):
            add("norma RMS", s.rsplit("/", 1)[0], i)
        if re.search(r"/attn/[qk]_norm/", s):
            add("norma głowicy Q/K", s.rsplit("/", 1)[0], i)
        if re.search(r"/attn/[qk]_rotary/", s):
            add("RoPE", s.rsplit("/", 1)[0], i)
        if s.endswith("/attn/GroupQueryAttention"):
            ref = "rdzeń uwagi" if not lfm3 else ("rdzeń uwagi pełnej" if L in full else "rdzeń uwagi w oknie")
            add(ref, s, i)
        if "/attn/gate_proj/" in s:
            add("bramka głowicy", L, i)
        if "/conv/" in s:
            add("blok filtra", L, i)
        if "/mlp/" in s:
            add("MLP", L, i)
        if L is not None and "final_norm" not in s:
            add("warstwa", L, i)
    # Warstwy dzielimy na rodzaje po typie (filtr, uwaga pełna, okno).
    if "warstwa" in groups:
        layers = groups.pop("warstwa")
        for L, nodes in layers.items():
            types = {names[i].split("/")[3] for i in nodes if names[i].count("/") >= 4}
            if "conv" in types:
                ref = "warstwa z filtrem"
            elif lfm3:
                ref = "warstwa z pełną uwagą" if L in full else "warstwa z oknem"
            elif kind.startswith("lfm"):
                ref = "warstwa z uwagą"
            else:
                ref = "warstwa"
            groups[ref][L] = nodes
    return {ref: [sorted(v) for v in inst.values()] for ref, inst in groups.items()}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def score(model, report, kind):
    refs = references_by_module(model) if kind == "moduły" else references(model, kind)
    kinds = {k["signature"]: k for k in report["kinds"]}
    candidates = [([s], k["occurrences"]) for s, k in kinds.items()]
    for group in report["similar_templates"]:
        candidates.append((group, sum(kinds[s]["occurrences"] for s in group if s in kinds)))
    out = {}
    for ref, instances in sorted(refs.items()):
        best = None
        for signatures, count in candidates:
            occ = [o for s in signatures if s in kinds for o in kinds[s]["node_indices"]]
            if count < len(instances):
                continue
            worst = min(max(jaccard(inst, o) for o in occ) for inst in instances)
            if best is None or worst > best[0]:
                best = (worst, signatures, count)
        ok = best is not None and best[0] >= 0.8
        trivial = all(len(inst) == 1 for inst in instances)
        out[ref] = {"egzemplarze": len(instances), "węzły": len(instances[0]),
                    "znaleziony": ok, "jeden operator": trivial,
                    "najsłabszy Jaccard": round(best[0], 3) if best else None,
                    "przez wspólny szablon": bool(best and len(best[1]) > 1),
                    "wystąpienia": best[2] if best else 0}
    return out



def references_by_module(model):
    """Prawda z nazw dla dowolnego grafu z nazwami /model/layers.N/<moduł>/..."""
    names = [n.name for n in model.graph.node]
    groups = defaultdict(lambda: defaultdict(list))
    layer_mods = defaultdict(set)
    for i, s in enumerate(names):
        m = re.match(r"/model/layers\.(\d+)/([^/]+)(?:/([^/]+))?", s)
        if not m:
            continue
        L, mod, sub = int(m.group(1)), m.group(2), m.group(3)
        layer_mods[L].add(mod)
        groups[mod][L].append(i)
        if sub in ("q_norm", "k_norm"):
            groups["norma głowicy"][(L, sub)].append(i)
        groups["warstwa"][L].append(i)
    layers = groups.pop("warstwa")
    for L, nodes in layers.items():
        mods = layer_mods[L]
        if "ple" in mods or all(x.startswith("final_") for x in mods):
            continue
        groups["warstwa liniowa" if "linear_attn" in mods else "warstwa rzadka"][L] = nodes
    return {ref: [sorted(v) for v in inst.values()] for ref, inst in groups.items() if len(inst) > 1}


if __name__ == "__main__":
    model = onnx.load(sys.argv[1], load_external_data=False)
    report = json.load(open(sys.argv[2], encoding="utf8"))
    report = report.get("blocks", report)
    result = score(model, report, sys.argv[3])
    found = sum(r["znaleziony"] for r in result.values())
    multi = [r for r in result.values() if not r["jeden operator"]]
    print(json.dumps({"rodzaje": result, "znalezione": f"{found}/{len(result)}",
                      "bez pojedynczych operatorów": f"{sum(r['znaleziony'] for r in multi)}/{len(multi)}"},
                     ensure_ascii=False, indent=1))
