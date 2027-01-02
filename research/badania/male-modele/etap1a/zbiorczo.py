"""Wynik zbiorczy rundy 2 (zasady w PROTOKOL-runda2.md, część „Decyzja”).

Użycie: zbiorczo.py ocena2.py nazwa=graf.onnx=raport.json [...]
Dla każdego grafu: ocena narzędzia (ścisła na oryginale, rozbita informacyjnie) i ocena punktu
odniesienia (bezmyślne okna, LMAX = 64) tą samą oceną. Brak raportu, błąd narzędzia albo przerwanie
oceny = 0 znalezionych rodzajów w tym grafie.
"""
import importlib.util
import json
import sys
from collections import defaultdict

import onnx

LMAX = 64
NEW = ("gemma", "granite")          # nowe architektury; reszta to bliźniaki grafów strojących
POOL, EACH, PRECISION, MIN_GRAPHS = 0.8, 0.6, 0.15, 3


def load(path):
    spec = importlib.util.spec_from_file_location("ocena2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def windows(model):
    """Punkt odniesienia: każde okno 2..LMAX kolejnych węzłów pliku, grupy po ciągu typów operatorów."""
    ops = [(n.domain or "") + ":" + n.op_type for n in model.graph.node]
    groups = defaultdict(list)
    for size in range(2, LMAX + 1):
        for i in range(len(ops) - size + 1):
            groups[(size, tuple(ops[i:i + size]))].append(list(range(i, i + size)))
    kinds = [{"signature": f"g{j}", "nodes_per_occurrence": key[0], "occurrences": len(v), "node_indices": v}
             for j, (key, v) in enumerate(groups.items()) if len(v) >= 2]
    return {"nodes": len(ops), "kinds": kinds, "similar_templates": []}


def counts(text):
    found, total = text.split("/")
    return int(found), int(total)


def main():
    ocena = load(sys.argv[1])
    rows = []
    for spec in sys.argv[2:]:
        name, graph, report = (spec.split("=", 2) + [""])[:3]
        model = onnx.load(graph, load_external_data=False)
        refs, named, _, _ = ocena.references(model)
        kinds = sum(1 for inst in refs.values() if not all(len(x) == 1 for x in inst))
        row = {"graf": name, "nowa_architektura": any(x in name.lower() for x in NEW),
               "nazwane_węzły": round(named, 3), "do_oceny": named >= 0.9, "rodzaje": kinds}
        try:
            data = json.load(open(report, encoding="utf8"))
            tool = ocena.score(model, data["blocks"])
            row["narzędzie"] = tool["ścisłe"]
            row["precyzja_raportu"] = tool["precyzja_raportu"]
            row["z_podziałem"] = tool["z_podziałem"]
            split = data.get("blocks_unfused")
            if split and split.get("split_nodes", 0) >= 2:
                row["rozbity"] = ocena.score(model, split, unfused=True)["ścisłe"]
        except (OSError, KeyError, ValueError, SystemExit) as error:
            row["narzędzie"] = f"0/{kinds}"
            row["precyzja_raportu"] = 0.0
            row["błąd"] = str(error)[:200]
        base = ocena.score(model, windows(model))
        row["odniesienie"] = base["ścisłe"]
        row["precyzja_odniesienia"] = base["precyzja_raportu"]
        rows.append(row)
    scored = [r for r in rows if r["do_oceny"]]
    found = sum(counts(r["narzędzie"])[0] for r in scored)
    total = sum(counts(r["narzędzie"])[1] for r in scored)
    share = found / total if total else 0.0
    weakest = min((counts(r["narzędzie"])[0] / max(1, counts(r["narzędzie"])[1]) for r in scored), default=0.0)
    lowest = min((r["precyzja_raportu"] for r in scored), default=0.0)
    new = {r["graf"] for r in scored if r["nowa_architektura"]}
    if len(scored) < MIN_GRAPHS or not all(any(x in g.lower() for g in new) for x in NEW):
        decision = "nierozstrzygnięty"
    elif share >= POOL and weakest >= EACH and lowest >= PRECISION:
        decision = "przechodzi"
    else:
        decision = "nie przechodzi"
    print(json.dumps({"grafy": rows, "łącznie": f"{found}/{total}", "udział": round(share, 3),
                      "najsłabszy_graf": round(weakest, 3), "najniższa_precyzja_raportu": lowest,
                      "decyzja": decision}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
