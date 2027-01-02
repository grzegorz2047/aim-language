"""Ocena raportu bloków, runda 2 (zasady w PROTOKOL-runda2.md).

Prawda z nazw węzłów według jednej ogólnej reguły: `…/layers.N/<moduł>/...` (dowolny przedrostek).
- rodzaj modułu = nazwa modułu; egzemplarz = węzły jednego modułu w jednej warstwie;
  przedrostek przed `layers.N` wyznacza stos warstw: przy kilku stosach rodzaj i warstwa
  zależą też od przedrostka;
- `q_norm` i `k_norm` w dowolnym miejscu ścieżki w warstwie = rodzaj „norma głowicy”;
- warstwa = wszystkie węzły warstwy N; rodzaj warstwy = zbiór nazw jej modułów;
  grupa złożona tylko z modułów `final_*` nie jest warstwą;
- egzemplarze z 1 węzłem pomijamy; rodzaj z mniej niż 2 egzemplarzami pomijamy
  (pominięte rodzaje warstw wypisujemy w polu „pominięte_warstwy”).
Tryb „rozbity”: graf po rozbiciu Skip…Norm według tej samej reguły co w narzędziu, liczonej tu
osobno; część „dodawanie” należy do warstwy głębszego z dwóch producentów wejść 0 i 1
(wynik podwarstwy; głębokość = najdłuższa droga od wejść grafu).
Graf, w którym mniej niż 90% węzłów (po rozbiciu) ma nazwę warstwy, jest „nie do oceny”.

Miary (rodzaje z egzemplarzami po 1 węźle nie wchodzą do głównej miary):
- znaleziony_ścisły: jeden zgłoszony rodzaj (>= 2 węzły) albo grupa z similar_templates pokrywa
  każdy egzemplarz dopasowaniem 1:1 z Jaccardem >= 0,8, a precyzja tego rodzaju wynosi co najmniej 0,8;
  precyzja = wystąpienia pasujące (J >= 0,8) do jakiegokolwiek egzemplarza prawdy dowolnego rodzaju
  (ta sama budowa może pełnić kilka ról, np. dwie normy warstwy) / wszystkie wystąpienia;
- znaleziony_z_podziałem (tylko informacyjnie, bez progu: da się go wygrać zalewem propozycji):
  to samo dla dowolnej sumy zgłoszonych rodzajów (>= 2 węzły), bez progu precyzji;
- pokrycie i precyzja najlepszego pojedynczego rodzaju: dopasowane / egzemplarze,
  dopasowane / wystąpienia tego rodzaju;
- propozycje: zgłoszone rodzaje >= 2 węzły; trafione: mają choć jedno wystąpienie z J >= 0,8
  z jakimkolwiek egzemplarzem;
- objętość poza wzorcem: suma węzłów wszystkich wystąpień bez J >= 0,8 z żadnym egzemplarzem;
- precyzja raportu: węzły wystąpień trafionych / węzły wszystkich wystąpień (rodzaje >= 2 węzły).
"""
import json
import re
import sys
from collections import defaultdict

import onnx
from onnx import helper

LAYER = re.compile(r"(?:^|/)layers\.(\d+)/([^/]+)(?:/([^/]+))?")
FUSED = {("com.microsoft", "SkipSimplifiedLayerNormalization"): 3,
         ("com.microsoft", "SkipLayerNormalization"): 4}


def expand(model):
    """Rozbicie Skip…Norm: lista (nazwa, numer w oryginale, rola, węzeł wejścia 0 lub None)."""
    graph = model.graph
    used = {v for n in graph.node for v in n.input} | {v.name for v in graph.output}
    producer = {o: k for k, n in enumerate(graph.node) for o in n.output if o}
    preds = [{producer[v] for v in n.input if v in producer} for n in graph.node]
    depth = {}
    left = list(range(len(graph.node)))
    while left:  # nie zakładamy kolejności topologicznej w pliku
        ready = [k for k in left if all(q in depth for q in preds[k])]
        if not ready:
            raise SystemExit("Graf ma cykl.")
        for k in ready:
            depth[k] = 1 + max((depth[q] for q in preds[k]), default=0)
        left = [k for k in left if k not in depth]
    out = []
    for k, n in enumerate(graph.node):
        bias_at = FUSED.get((n.domain or "", n.op_type))
        extra = [v for v in list(n.output)[1:3] if v and v in used]
        if bias_at is None or extra or len(n.input) < 3:
            out.append((n.name, k, "bez zmian", None))
            continue
        a, b = producer.get(n.input[0]), producer.get(n.input[1])
        src = max((x for x in (a, b) if x is not None), key=lambda x: depth[x], default=None)
        out.append((n.name, k, "dodawanie resztkowe", src))
        if len(n.input) > bias_at and n.input[bias_at]:
            out.append((n.name, k, "dodawanie biasu", src))
        out.append((n.name, k, "norma", None))
    return out


def references(model, unfused=False):
    names = [n.name for n in model.graph.node]
    if unfused:
        rows = expand(model)
    else:
        rows = [(s, k, "bez zmian", None) for k, s in enumerate(names)]
    stacks = {name[:m.start()] for name in names for m in [LAYER.search(name)] if m}
    def kind(prefix, mod):
        return mod if len(stacks) < 2 else f"{prefix}:{mod}"
    groups = defaultdict(lambda: defaultdict(list))
    layer_mods = defaultdict(set)
    named = 0
    for i, (name, k, role, src) in enumerate(rows):
        if role.startswith("dodawanie"):
            m = LAYER.search(names[src]) if src is not None else None
            if not m:
                continue
            named += 1
            groups["warstwa"][(names[src][:m.start()], int(m.group(1)))].append(i)
            continue
        m = LAYER.search(name)
        if not m:
            continue
        named += 1
        prefix, L, mod = name[:m.start()], int(m.group(1)), m.group(2)
        layer = (prefix, L)
        layer_mods[layer].add(kind(prefix, mod))
        groups[kind(prefix, mod)][layer].append(i)
        path = [mod, *name[m.end(2):].split("/")]
        heads = [c for c in path if c in ("q_norm", "k_norm")]
        if heads:
            groups[kind(prefix, "norma głowicy")][(layer, heads[0])].append(i)
        groups["warstwa"][layer].append(i)
    layers = groups.pop("warstwa", {})
    for layer, nodes in layers.items():
        mods = layer_mods[layer]
        if not mods or all(x.split(":")[-1].startswith("final_") for x in mods):
            continue
        groups["warstwa: " + "+".join(sorted(mods))][layer] = nodes
    refs, single_layers = {}, []
    for ref, inst in groups.items():
        kept = [sorted(v) for v in inst.values() if len(v) > 1]
        if len(inst) > 1 and all(len(v) == 1 for v in inst.values()):
            refs[ref] = [sorted(v) for v in inst.values()]  # rodzaj z jednego operatora (poza główną miarą)
        elif len(kept) > 1:
            refs[ref] = kept
        elif ref.startswith("warstwa: "):
            single_layers.append(ref)
    return refs, named / max(1, len(rows)), rows, sorted(single_layers)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def match(instances, occurrences):
    """Dopasowanie 1:1, zachłannie od największego Jaccarda (>= 0,8)."""
    pairs = sorted(((jaccard(a, b), i, j) for i, a in enumerate(instances) for j, b in enumerate(occurrences)
                    if set(a) & set(b)), reverse=True)
    used_i, used_j = set(), set()
    for J, i, j in pairs:
        if J < 0.8:
            break
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
    return len(used_i)


def score(model, report, unfused=False):
    refs, named, rows, single_layers = references(model, unfused)
    if unfused:
        mine = [[k, role] for _, k, role, _ in rows]
        if report.get("origin") != mine:
            raise SystemExit("Rozbicie w ocenie różni się od rozbicia w raporcie.")
    if report.get("nodes") is not None and report["nodes"] != len(rows):
        raise SystemExit("Raport dotyczy innego grafu (inna liczba węzłów).")
    if any(i < 0 or i >= len(rows) for k in report.get("kinds", []) for o in k["node_indices"] for i in o):
        raise SystemExit("Raport ma numery węzłów spoza grafu.")
    kinds = [k for k in report.get("kinds", []) if k["nodes_per_occurrence"] >= 2]
    by_sig = {k["signature"]: k for k in kinds}
    singles = [[k] for k in kinds]
    for group in report.get("similar_templates", []):
        members = [by_sig[s] for s in group if s in by_sig]
        if len(members) > 1:
            singles.append(members)
    out = {}
    hit = set()
    truth = [inst for instances in refs.values() for inst in instances if len(inst) > 1]
    def precision(occ):
        return sum(any(jaccard(o, inst) >= 0.8 for inst in truth) for o in occ) / len(occ)
    for ref, instances in sorted(refs.items()):
        if all(len(x) == 1 for x in instances):
            out[ref] = {"egzemplarze": len(instances), "jeden operator": True}
            continue
        # Najlepszy kandydat: najpierw spełnia oba warunki (pełne 1:1 i precyzja >= 0,8),
        # potem więcej dopasowań, potem wyższa precyzja.
        best, best_key = (0, 0.0, None), (False, 0, 0.0)
        for members in singles:
            occ = [o for k in members for o in k["node_indices"]]
            m = match(instances, occ)
            if not m:
                continue
            prec = precision(occ)
            key = (m == len(instances) and prec >= 0.8, m, prec)
            if key > best_key:
                best, best_key = (m, prec, members), key
        everything = [o for k in kinds for o in k["node_indices"]]
        split = match(instances, everything)
        out[ref] = {"egzemplarze": len(instances), "węzły": sorted(len(x) for x in instances)[len(instances) // 2], "jeden operator": False,
                    "znaleziony_ścisły": best_key[0],
                    "znaleziony_z_podziałem": split == len(instances),
                    "pokrycie": round(best[0] / len(instances), 3), "precyzja": round(best[1], 3),
                    "rodzaje": len(best[2]) if best[2] else 0}
    volume = outside = 0
    for k in kinds:
        for o in k["node_indices"]:
            volume += len(o)
            if any(jaccard(o, inst) >= 0.8 for inst in truth):
                hit.add(k["signature"])
            else:
                outside += len(o)
    multi = [r for r in out.values() if not r["jeden operator"]]
    return {
        "nazwane_węzły": round(named, 3),
        "do_oceny": named >= 0.9,
        "rodzaje": out,
        "ścisłe": f"{sum(r['znaleziony_ścisły'] for r in multi)}/{len(multi)}",
        "z_podziałem": f"{sum(r['znaleziony_z_podziałem'] for r in multi)}/{len(multi)}",
        "propozycje": len(kinds),
        "trafione_propozycje": len(hit),
        "objętość_poza_wzorcem": outside,
        "precyzja_raportu": round((volume - outside) / max(1, volume), 3),
        "pominięte_warstwy": single_layers,
    }


if __name__ == "__main__":
    model = onnx.load(sys.argv[1], load_external_data=False)
    data = json.load(open(sys.argv[2], encoding="utf8"))
    result = {"ścisły": score(model, data["blocks"])}
    if "blocks_unfused" in data:
        result["rozbity"] = score(model, data["blocks_unfused"], unfused=True)
    print(json.dumps(result, ensure_ascii=False, indent=1))
