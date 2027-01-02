"""Ocena raportu bloków, runda 3 (zasady w PLAN-runda3.md, wersja 5, części 4.1-4.7).

Punkt wyjścia: zamrożony etap1a/ocena2.py (runda 2). Prawda z nazw (references) jest liczona tym
samym kodem co w ocena2, ze zmianami 4.5:
- wzorzec warstwy (?:^|/)(layers|h|blocks|block|layer)\\.(\\d+)/ obejmuje cały człon ścieżki;
  przy kilku dopasowaniach wygrywa najbardziej zewnętrzne (pierwsze od lewej, re.search);
- moduł = następny człon ścieżki zakończony ukośnikiem (`…/h.0/attn/…`); węzeł leżący wprost pod
  warstwą (`…/h.0/Add`) należy tylko do warstwy (nie jest modułem, nie wchodzi do nazwy rodzaju
  warstwy). W ocena2 taki węzeł był modułem z jednego operatora („Add”, „Add_1”);
- stos warstw = para (przedrostek przed dopasowaniem, słowo wzorca): `/m/layers.0/` i `/m/h.0/`
  to dwa stosy. Przy jednym stosie rodzaj = nazwa modułu, przy kilku „<stos>:<moduł>”, gdzie
  <stos> = przedrostek (jak w ocena2), a gdy ten sam przedrostek ma kilka słów: „<przedrostek>/<słowo>.*”.
Dla grafów z samym `layers.N` i bez węzłów wprost pod warstwą wynik references() jest identyczny
co do bajtu z ocena2.

Zmiany rundy 3 (wszystko liczy ocena, bez narzędzia, na grafie miary głównej 4.4):
- 4.1 klucz budowy, dwa kroki.
  Klucz węzła = (domena, op, atrybuty, wejścia z inicjalizatorów). Wejście z inicjalizatora =
  (numer wejścia, klucz tensora); dla działań przemiennych numer wejścia pomijam.
  Reguła tensorów (atrybut TENSOR i wejście z inicjalizatora): wartości liczą się tylko wtedy, gdy
  tensor ma najwyżej 64 elementy i każdy element jest liczbą całkowitą (także float o wartości
  całkowitej, bool jako 0/1) z |x| <= 64; inaczej sam typ i wymiary. Tensor z danymi zewnętrznymi
  albo nieczytelny -> typ i wymiary. TENSORS -> lista kluczy tensorów; SPARSE_TENSOR -> klucz
  tensora wartości i wymiary; GRAPH -> ten sam klucz rekurencyjnie, bez nazw: wielozbiór kluczy
  węzłów podgrafu po 3 rundach odświeżania (cały podgraf jako egzemplarz; inicjalizatory podgrafu
  i zewnętrzne widoczne jako inicjalizatory); rolę daje nazwa atrybutu (then_branch/else_branch/
  body); GRAPHS -> lista w kolejności; pozostałe atrybuty po wartości. Atrybuty sortuję po nazwie.
  Odświeżanie: 3 rundy; w każdej klucz węzła = skrót (klucz z poprzedniej rundy, posortowana lista
  par (klucz poprzednika w egzemplarzu z poprzedniej rundy albo „z zewnątrz”, numer wejścia)).
  Pary tworzą jawne niepuste wejścia (także z inicjalizatorów: „z zewnątrz”); dla działań
  przemiennych domeny ""/ai.onnx (Add, Mul, Sum, Max, Min, Mean, And, Or, Xor, Equal,
  BitwiseAnd, BitwiseOr, BitwiseXor) numer wejścia pomijam. Klucz egzemplarza = posortowany
  wielozbiór końcowych kluczy węzłów.
  Każdy rodzaj z nazw z egzemplarzami wielowęzłowymi (moduły, „norma głowicy”, warstwy) dzielę na
  grupy według klucza. Kolejność grup = kolejność pierwszego egzemplarza; nazwa grupy = nazwa
  rodzaju, gdy grupa jest jedna, inaczej „<rodzaj> [j/n]”. Rodzajów z jednego operatora nie dzielę
  (są poza główną miarą, jak w ocena2). Grupa z < 2 egzemplarzami odpada z mianownika. Moduł
  z jednym egzemplarzem wielowęzłowym (ocena2 pomijała go bez śladu) to też grupa odrzucona.
- Precyzja (rodzaju i raportu): wystąpienie jest trafione, gdy ma J >= 0,8 z którymkolwiek
  egzemplarzem (>= 2 węzły) pełnej prawdy z nazw sprzed podziału 4.1 i sprzed 4.3: egzemplarze
  references() oraz egzemplarze grup odrzuconych bez pary (moduł albo „norma głowicy” z jednym
  egzemplarzem wielowęzłowym; rodzaj warstwy z jednym egzemplarzem, np. inna warstwa 0).
  Suma kolejnych całych warstw NIE jest trafieniem (wersja 4 to dopuszczała, wersja 5 wycofała).
- 4.5 warstwa złożona wyłącznie z węzłów wprost pod nią (bez modułów) zostaje w prawdzie jako
  rodzaj warstwy bez modułów („warstwa: (bez modułów)”, przy kilku stosach z etykietą stosu).
  Pomijam tylko warstwę, której wszystkie moduły (co najmniej jeden) to final_*.
- 4.3 egzemplarz niespójny: więcej niż jedna słabo spójna składowa, licząc wszystkie krawędzie
  między jego węzłami na grafie pomiaru (także od Shape/Size). Krawędź = wartość wyprodukowana
  przez jeden węzeł i użyta przez drugi jako wejście albo wewnątrz jego podgrafu. Grupa 4.1
  z choć jednym niespójnym egzemplarzem odpada z mianownika (zostaje w prawdzie precyzji).
- 4.4 graf rozbity budowany przez ocenę z expand() (tej samej co w ocena2): dodawanie resztkowe
  i dodawanie biasu = węzeł Add bez atrybutów; norma = SimplifiedLayerNormalization (dla
  SkipSimplifiedLayerNormalization) albo LayerNormalization (dla SkipLayerNormalization), domena "",
  atrybuty węzła oryginalnego bez zmian. Liczba węzłów do rozbicia = liczba wierszy „norma” z
  expand(). Miara główna = rozbita, gdy ta liczba >= 2, inaczej oryginalna. Brak albo awaria
  pomiaru głównego = 0 znalezionych.
- 4.7 „nie do oceny”: udział węzłów z nazwą warstwy < 0,9 (na grafie ORYGINALNYM, przed
  rozbiciem) albo po 4.1 i 4.3 mniej niż 2 rodzaje wielowęzłowe w mianowniku albo suma (unia)
  węzłów odrzuconych grup MODUŁÓW (także „norma głowicy”) / węzły warstw grafu pomiaru > 0,1
  (dokładnie 0,1 jeszcze przechodzi; porównanie na ułamkach). Odrzucone grupy warstw (także
  „pominięte_warstwy” z ocena2) wypisuję z udziałem, ale nie liczę do progu.
- Odzysk z nazw (miara dodatkowa): dla każdego rodzaju z nazw z egzemplarzami wielowęzłowymi
  (wszystkie egzemplarze, także z odrzuconych grup i wykluczeń 4.3), g = liczba jego grup 4.1
  łącznie z pojedynczymi. Jednostka = zgłoszony rodzaj >= 2 węzły albo grupa similar_templates
  (jedna jednostka, jak w mierze ścisłej). Kandydaci = jednostki z dopasowaniem i precyzją
  >= 0,8. Sprawdzam istnienie: przeglądam wszystkie zestawy co najwyżej g kandydatów (od
  najmniejszych; w zestawie jednej wielkości w kolejności raportu) i liczę dopasowanie 1:1
  (J >= 0,8) sumy ich wystąpień do wszystkich egzemplarzy. Odzyskany = istnieje zestaw z pełnym
  pokryciem. Wynik: pierwszy zestaw z pełnym pokryciem, a bez niego pierwszy zestaw z największym
  dopasowaniem. Przegląd ma limit RECOVER_LIMIT zestawów; po jego osiągnięciu pole „limit” = True
  (wtedy „nie odzyskany” nie dowodzi braku zestawu).
- Graf z cyklem: expand() zgłasza ValueError (nie SystemExit), więc zbiorczo3.row_for i bramka
  przed_r3 oznaczają ten jeden graf jako błędny zamiast przerywać całe uruchomienie.

Miary ocena2 zostają: znaleziony_ścisły (jeden rodzaj albo grupa similar_templates, pełne 1:1
z J >= 0,8 i precyzja >= 0,8), z_podziałem (informacyjnie), pokrycie, precyzja, propozycje,
trafione, objętość poza wzorcem, precyzja raportu, pominięte warstwy. Dodatkowo „ścisłe_bez_podziału”
= ścisła miara na rodzajach sprzed podziału, tylko informacyjnie. Precyzje porównuję jako ułamki
(bez zaokrągleń); „precyzja_raportu_ułamek” = [węzły trafione, węzły wszystkich wystąpień].
Dopasowania liczone są jak w ocena2; indeks węzłów i filtr rozmiaru (J >= 0,8 wymaga
5*min >= 4*max) tylko przyspieszają i nie zmieniają wyniku.

Użycie: ocena3.py graf.onnx raport.json  (raport z polami blocks i opcjonalnie blocks_unfused).
"""
import hashlib
import itertools
import json
import math
import re
import sys
from collections import Counter, defaultdict, namedtuple
from fractions import Fraction

import onnx
from onnx import AttributeProto as A, TensorProto as T, numpy_helper

LAYER = re.compile(r"(?:^|/)(?P<word>layers|h|blocks|block|layer)\.(?P<num>\d+)/")
FUSED = {("com.microsoft", "SkipSimplifiedLayerNormalization"): 3,
         ("com.microsoft", "SkipLayerNormalization"): 4}
NORM = {"SkipSimplifiedLayerNormalization": ("SimplifiedLayerNormalization", 1),
        "SkipLayerNormalization": ("LayerNormalization", 2)}
COMMUTATIVE = {"Add", "Mul", "Sum", "Max", "Min", "Mean", "And", "Or", "Xor", "Equal",
               "BitwiseAnd", "BitwiseOr", "BitwiseXor"}
OUTSIDE = "z zewnątrz"
BARE = "(bez modułów)"   # 4.5: rodzaj warstwy złożonej tylko z węzłów wprost pod nią
RECOVER_LIMIT = 200000   # odzysk z nazw: najwięcej sprawdzanych zestawów na rodzaj
ROUNDS = 3
SMALL = 64            # |x| <= 64 i najwyżej 64 elementy
J_MIN, PREC_MIN, NAMED_MIN, DROPPED_MAX, SKIP_MIN = 0.8, 0.8, 0.9, 0.1, 2
J_EXACT, PREC_EXACT, NAMED_EXACT, DROPPED_EXACT = Fraction(4, 5), Fraction(4, 5), Fraction(9, 10), Fraction(1, 10)


# ---------------------------------------------------------------- prawda z nazw (jak ocena2)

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
            raise ValueError("Graf ma cykl.")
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


def skip_count(model):
    """4.4: liczba węzłów Skip…Norm, które expand() rozbija."""
    return sum(1 for _, _, role, _ in expand(model) if role == "norma")


def main_unfused(model):
    """4.4: True, gdy miarą główną jest graf rozbity."""
    return skip_count(model) >= SKIP_MIN


def layer_of(name):
    """4.5: (przedrostek, słowo, numer, moduł albo None, ścieżka po warstwie) albo None.

    Moduł = następny człon zakończony ukośnikiem; węzeł wprost pod warstwą ma moduł None."""
    m = LAYER.search(name)
    if not m:
        return None
    rest = name[m.end():]
    mod = rest.split("/", 1)[0] if "/" in rest else None
    return name[:m.start()], m.group("word"), int(m.group("num")), mod or None, rest


def _named(model, unfused=False):
    """Surowe grupy z nazw: kod ocena2 z regułami 4.5."""
    names = [n.name for n in model.graph.node]
    if unfused:
        rows = expand(model)
    else:
        rows = [(s, k, "bez zmian", None) for k, s in enumerate(names)]
    found = [layer_of(s) for s in names]
    stacks = {(f[0], f[1]) for f in found if f}
    prefixes = Counter(p for p, _ in stacks)

    def kind(prefix, word, mod):
        if len(stacks) < 2:
            return mod
        return f"{prefix if prefixes[prefix] < 2 else f'{prefix}/{word}.*'}:{mod}"

    groups = defaultdict(lambda: defaultdict(list))
    layer_mods = defaultdict(set)
    named = 0
    for i, (name, k, role, src) in enumerate(rows):
        if role.startswith("dodawanie"):
            f = found[src] if src is not None else None
            if not f:
                continue
            named += 1
            groups["warstwa"][f[:3]].append(i)
            continue
        f = found[k]
        if not f:
            continue
        named += 1
        prefix, word, L, mod, rest = f
        layer = (prefix, word, L)
        if mod is not None:
            layer_mods[layer].add(kind(prefix, word, mod))
            groups[kind(prefix, word, mod)][layer].append(i)
            heads = [c for c in rest.split("/") if c in ("q_norm", "k_norm")]
            if heads:
                groups[kind(prefix, word, "norma głowicy")][(layer, heads[0])].append(i)
        groups["warstwa"][layer].append(i)
    # 4.5: warstwa bez modułów = rodzaj warstwy z etykietą stosu (stosy się nie sklejają).
    bare = {layer: kind(layer[0], layer[1], BARE) for layer in groups.get("warstwa", {}) if not layer_mods[layer]}
    return rows, groups, layer_mods, named, bare


def _refs(model, unfused=False):
    rows, groups, layer_mods, named, bare = _named(model, unfused)
    layers = groups.pop("warstwa", {})
    for layer, nodes in layers.items():
        mods = layer_mods[layer]
        if mods and all(x.split(":")[-1].startswith("final_") for x in mods):
            continue
        groups["warstwa: " + ("+".join(sorted(mods)) if mods else bare[layer])][layer] = nodes
    refs, single_layers, single_nodes, single_mods, single_layer_insts = {}, [], set(), {}, {}
    for ref, inst in groups.items():
        kept = [sorted(v) for v in inst.values() if len(v) > 1]
        if len(inst) > 1 and all(len(v) == 1 for v in inst.values()):
            refs[ref] = [sorted(v) for v in inst.values()]  # rodzaj z jednego operatora (poza główną miarą)
        elif len(kept) > 1:
            refs[ref] = kept
        elif ref.startswith("warstwa: "):
            single_layers.append(ref)
            single_nodes |= {i for v in inst.values() for i in v}
            single_layer_insts[ref] = kept  # egzemplarz warstwy bez pary: zostaje w prawdzie precyzji
        elif kept:
            single_mods[ref] = kept[0]  # moduł z jednym egzemplarzem wielowęzłowym: grupa odrzucona 4.1
    return {"refs": refs, "named": named, "rows": rows, "single_layers": sorted(single_layers),
            "single_nodes": single_nodes, "single_mods": single_mods,
            "single_layer_insts": single_layer_insts, "layers": dict(layers)}


def precision_truth(r):
    """4.1: prawda precyzji = wszystkie egzemplarze z nazw (>= 2 węzły) sprzed podziału i sprzed
    4.3, także egzemplarze grup odrzuconych bez pary (single_mods, single_layer_insts).
    Kolejność: references(), potem moduły z jednym egzemplarzem, potem warstwy bez pary."""
    out = [inst for instances in r["refs"].values() for inst in instances if len(inst) > 1]
    out += [r["single_mods"][ref] for ref in sorted(r["single_mods"])]
    out += [inst for ref in sorted(r["single_layer_insts"]) for inst in r["single_layer_insts"][ref]]
    return out


def references(model, unfused=False):
    """Prawda z nazw sprzed podziału 4.1 (ten sam wynik co ocena2.references dla `layers.N`
    bez węzłów wprost pod warstwą)."""
    r = _refs(model, unfused)
    return r["refs"], r["named"] / max(1, len(r["rows"])), r["rows"], r["single_layers"]


def named_share_original(model):
    """4.5/4.7: udział węzłów z nazwą warstwy na grafie oryginalnym (przed rozbiciem)."""
    named = _named(model, False)[3]
    return Fraction(named, max(1, len(model.graph.node)))


# ---------------------------------------------------------------- graf pomiaru i klucz budowy

GNode = namedtuple("GNode", "key inputs implicit outputs comm")


def _commutative(domain, op):
    return (domain or "") in ("", "ai.onnx") and op in COMMUTATIVE


def _tensor_values(t):
    """Reguła tensorów 4.1: krotka wartości albo None (wtedy liczą się typ i wymiary)."""
    if t.data_location == T.EXTERNAL:
        return None
    if math.prod(int(d) for d in t.dims) > SMALL:
        return None
    try:
        flat = numpy_helper.to_array(t).reshape(-1).tolist()
    except Exception:  # noqa: BLE001 - brak danych w pliku grafu albo typ nieobsługiwany
        return None
    if len(flat) > SMALL:
        return None
    out = []
    for x in flat:
        if isinstance(x, bool):
            x = int(x)
        if isinstance(x, float):
            if not math.isfinite(x) or x != int(x):
                return None
            x = int(x)
        if not isinstance(x, int) or abs(x) > SMALL:
            return None
        out.append(x)
    return tuple(out)


def _tensor_key(t):
    return ("tensor", int(t.data_type), tuple(int(d) for d in t.dims), _tensor_values(t))


def _digest(obj):
    return hashlib.sha256(repr(obj).encode("utf8")).hexdigest()[:24]


def refine(inst, recs, rounds=ROUNDS):
    """4.1: klucz egzemplarza = posortowany wielozbiór kluczy węzłów po `rounds` rundach."""
    producer = {v: j for j in inst for v in recs[j].outputs}
    keys = {j: recs[j].key for j in inst}
    for _ in range(rounds):
        new = {}
        for j in inst:
            r = recs[j]
            pairs = []
            for port, v in r.inputs:
                p = producer.get(v)
                src = keys[p] if p is not None and p != j else OUTSIDE
                pairs.append((src, None if r.comm else port))
            new[j] = _digest((keys[j], sorted(pairs, key=repr)))
        keys = new
    return tuple(sorted(keys.values()))


def _record(n, scope):
    domain = n.domain or ""
    inputs = [(p, v) for p, v in enumerate(n.input) if v]
    inits = [(p, scope[v]) for p, v in inputs if v in scope]
    return GNode(node_key(domain, n.op_type, n.attribute, inits, scope), inputs,
                 sorted(_subgraph_uses(n)), [v for v in n.output if v], _commutative(domain, n.op_type))


def _graph_key(g, scope):
    inner = dict(scope or {})
    inner.update({t.name: t for t in g.initializer})
    recs = [_record(n, inner) for n in g.node]
    return ("graph", refine(list(range(len(recs))), recs))


def _attr_key(a, scope=None):
    t = a.type
    if t == A.FLOAT:
        return float(a.f)
    if t == A.INT:
        return int(a.i)
    if t == A.STRING:
        return bytes(a.s)
    if t == A.TENSOR:
        return _tensor_key(a.t)
    if t == A.GRAPH:
        return _graph_key(a.g, scope)
    if t == A.SPARSE_TENSOR:
        return ("sparse", _tensor_key(a.sparse_tensor.values), tuple(a.sparse_tensor.dims))
    if t == A.FLOATS:
        return tuple(float(x) for x in a.floats)
    if t == A.INTS:
        return tuple(int(x) for x in a.ints)
    if t == A.STRINGS:
        return tuple(bytes(x) for x in a.strings)
    if t == A.TENSORS:
        return tuple(_tensor_key(x) for x in a.tensors)
    if t == A.GRAPHS:
        return tuple(_graph_key(x, scope) for x in a.graphs)
    if t == A.TYPE_PROTO:
        return a.tp.SerializeToString()
    if t == A.TYPE_PROTOS:
        return tuple(x.SerializeToString() for x in a.type_protos)
    return ("?", int(t))


def node_key(domain, op, attributes, init_inputs=(), scope=None):
    """Klucz węzła 4.1 (przed odświeżaniem) jako napis (repr krotki; deterministyczny).

    init_inputs: pary (numer wejścia, TensorProto) dla wejść z inicjalizatorów."""
    comm = _commutative(domain, op)
    inits = sorted(((("*" if comm else int(p)), _tensor_key(t)) for p, t in init_inputs), key=repr)
    attrs = sorted(((a.name, _attr_key(a, scope)) for a in attributes), key=lambda x: x[0])
    return repr((domain or "", op, tuple(attrs), tuple(inits)))


def _subgraph_uses(node):
    """Wartości spoza podgrafów węzła, użyte wewnątrz (rekurencyjnie)."""
    out = set()
    for a in node.attribute:
        graphs = [a.g] if a.type == A.GRAPH else list(a.graphs) if a.type == A.GRAPHS else []
        for g in graphs:
            defined = ({v.name for v in g.input} | {t.name for t in g.initializer}
                       | {o for n in g.node for o in n.output})
            for n in g.node:
                out |= {v for v in n.input if v and v not in defined}
                out |= _subgraph_uses(n) - defined
            out |= {v.name for v in g.output if v.name not in defined}
    return out


def graph_nodes(model, rows):
    """Węzły grafu pomiaru równoległe do rows: GNode(klucz, wejścia (numer, wartość),
    wartości użyte w podgrafach, wyjścia, przemienny)."""
    nodes = model.graph.node
    scope = {t.name: t for t in model.graph.initializer}
    out = []
    for name, k, role, _ in rows:
        n = nodes[k]
        if role == "bez zmian":
            out.append(_record(n, scope))
            continue
        bias_at = FUSED[(n.domain or "", n.op_type)]
        has_bias = len(n.input) > bias_at and bool(n.input[bias_at])
        total = n.output[3] if len(n.output) > 3 and n.output[3] else f"#ocena3/{k}/suma"
        first = f"#ocena3/{k}/suma_bez_biasu" if has_bias else total
        if role == "dodawanie resztkowe":
            ins = [(p, v) for p, v in enumerate(n.input[:2]) if v]
            op, attrs, outs = "Add", [], [first]
        elif role == "dodawanie biasu":
            ins = [(0, first), (1, n.input[bias_at])]
            op, attrs, outs = "Add", [], [total]
        else:
            op, count = NORM[n.op_type]
            ins = [(0, total)] + [(p, v) for p, v in enumerate(n.input[2:2 + count], start=1) if v]
            attrs, outs = n.attribute, ([n.output[0]] if n.output[0] else [])
        inits = [(p, scope[v]) for p, v in ins if v in scope]
        out.append(GNode(node_key("", op, attrs, inits, scope), ins, [], outs, _commutative("", op)))
    return out


def instance_key(inst, gnodes):
    return refine(list(inst), gnodes)


def _components(inst, gnodes):
    """4.3: liczba słabo spójnych składowych egzemplarza (wszystkie krawędzie między jego węzłami)."""
    inside = set(inst)
    producer = {o: i for i in inst for o in gnodes[i].outputs}
    parent = {i: i for i in inst}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for j in inst:
        for v in [v for _, v in gnodes[j].inputs] + list(gnodes[j].implicit):
            i = producer.get(v)
            if i is not None and i in inside and i != j:
                parent[find(i)] = find(j)
    return len({find(i) for i in inst})


def prawda(model, unfused=False):
    """Prawda rundy 3 na grafie pomiaru: rodzaje z nazw, grupy 4.1, wykluczenia 4.3, 4.7."""
    r = _refs(model, unfused)
    refs, named_count, rows = r["refs"], r["named"], r["rows"]
    gnodes = graph_nodes(model, rows)
    groups, modules = [], {}
    for ref, instances in refs.items():
        if all(len(x) == 1 for x in instances):
            continue
        split = {}
        for inst in instances:
            split.setdefault(instance_key(inst, gnodes), []).append(inst)
        parts = list(split.values())
        modules[ref] = {"grupy": [len(p) for p in parts], "ponad_3_grupy": len(parts) > 3}
        for j, part in enumerate(parts):
            name = ref if len(parts) == 1 else f"{ref} [{j + 1}/{len(parts)}]"
            bad = [inst[0] for inst in part if _components(inst, gnodes) > 1]
            groups.append({"nazwa": name, "rodzaj_z_nazw": ref, "egzemplarze": part,
                           "niespójne": len(bad), "odrzucona": len(part) < 2,
                           "warstwa": ref.startswith("warstwa: ")})
    for ref, inst in r["single_mods"].items():
        modules[ref] = {"grupy": [1], "ponad_3_grupy": False, "jeden_egzemplarz": True}
        groups.append({"nazwa": ref, "rodzaj_z_nazw": ref, "egzemplarze": [inst],
                       "niespójne": int(_components(inst, gnodes) > 1), "odrzucona": True,
                       "warstwa": False, "jeden_egzemplarz": True})
    dropped_mod = {i for g in groups if g["odrzucona"] and not g["warstwa"] for inst in g["egzemplarze"] for i in inst}
    dropped_layer = ({i for g in groups if g["odrzucona"] and g["warstwa"] for inst in g["egzemplarze"] for i in inst}
                     | r["single_nodes"])
    excluded = {i for g in groups if g["niespójne"] and not g["odrzucona"] for inst in g["egzemplarze"] for i in inst}
    share = Fraction(len(dropped_mod), max(1, named_count))
    counted = [g for g in groups if not g["odrzucona"] and not g["niespójne"]]
    named = named_share_original(model)
    reasons = []
    if named < NAMED_EXACT:
        reasons.append(f"nazwane węzły (graf oryginalny) {float(named):.3f} < {NAMED_MIN}")
    if len(counted) < 2:
        reasons.append(f"po 4.1 i 4.3 rodzajów wielowęzłowych {len(counted)} < 2")
    if share > DROPPED_EXACT:
        reasons.append(f"odrzucone grupy modułów {float(share):.3f} > {DROPPED_MAX} węzłów warstw")
    return {
        "refs": refs, "rows": rows, "groups": groups, "modules": modules, "layers": r["layers"],
        "precision_truth": precision_truth(r),
        "named": float(named), "named_exact": named, "named_count": named_count,
        "named_measured": named_count / max(1, len(rows)),
        "dropped_share": float(share), "dropped_exact": share,
        "dropped_layer_share": len(dropped_layer) / max(1, named_count),
        "excluded_share": len(excluded) / max(1, named_count),
        "single_layers": r["single_layers"],
        "single_layers_share": len(r["single_nodes"]) / max(1, named_count),
        "do_oceny": not reasons, "reasons": reasons,
    }


def opis_prawdy(t):
    """Zrzut prawdy (JSON) do bramki i do zapisu przed narzędziem."""
    n = max(1, t["named_count"])
    return {
        "nazwane_węzły": round(t["named"], 3), "nazwane_węzły_graf": "oryginalny",
        "nazwane_węzły_pomiar": round(t["named_measured"], 3),
        "węzły_warstw": t["named_count"], "węzły": len(t["rows"]),
        "rodzaje_z_nazw": {r: {"egzemplarze": len(v), "węzły": sorted(len(x) for x in v),
                               "jeden_operator": all(len(x) == 1 for x in v)} for r, v in sorted(t["refs"].items())},
        "grupy_modułów": t["modules"],
        "moduły_ponad_3_grupy": sorted(r for r, v in t["modules"].items() if v["ponad_3_grupy"]),
        "rodzaje_w_mianowniku": sorted(g["nazwa"] for g in t["groups"] if not g["odrzucona"] and not g["niespójne"]),
        "odrzucone_grupy": [{"grupa": g["nazwa"], "egzemplarze": len(g["egzemplarze"]),
                             "węzły": sum(len(x) for x in g["egzemplarze"]),
                             "udział": round(len({i for x in g["egzemplarze"] for i in x}) / n, 4),
                             "warstwa": g["warstwa"], "liczona_do_progu_10": not g["warstwa"]}
                            for g in t["groups"] if g["odrzucona"]],
        "udział_odrzuconych_grup": round(t["dropped_share"], 4),
        "udział_odrzuconych_grup_ułamek": [t["dropped_exact"].numerator, t["dropped_exact"].denominator],
        "udział_odrzuconych_warstw": round(t["dropped_layer_share"], 4),
        "wykluczone_4_3": [{"grupa": g["nazwa"], "niespójne_egzemplarze": g["niespójne"],
                            "egzemplarze": len(g["egzemplarze"])}
                           for g in t["groups"] if g["niespójne"] and not g["odrzucona"]],
        "udział_wykluczonych_4_3": round(t["excluded_share"], 4),
        "pominięte_warstwy": t["single_layers"],
        "udział_pominiętych_warstw": round(t["single_layers_share"], 4),
        "do_oceny": t["do_oceny"], "powody": t["reasons"],
        "egzemplarze_w_mianowniku": {g["nazwa"]: g["egzemplarze"] for g in t["groups"]
                                     if not g["odrzucona"] and not g["niespójne"]},
        "prawda_precyzji": t["precision_truth"],
    }


# ---------------------------------------------------------------- dopasowania

def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def _j_ok(inter, union):
    """J >= 0,8 bez zaokrągleń."""
    return 5 * inter >= 4 * union


class _Prepared:
    """Egzemplarze z indeksem węzłów (raz na rodzaj prawdy)."""

    def __init__(self, instances):
        self.inst = [set(a) for a in instances]
        self.sizes = sorted({len(a) for a in self.inst})
        self.index = defaultdict(list)
        for i, a in enumerate(self.inst):
            for v in a:
                self.index[v].append(i)
        self._fits = {}

    def __len__(self):
        return len(self.inst)

    def fits(self, n):
        # J >= 0,8 wymaga min/max rozmiarów >= 0,8, czyli 5*min >= 4*max (tylko przyspieszenie).
        if n not in self._fits:
            self._fits[n] = any(5 * min(n, s) >= 4 * max(n, s) for s in self.sizes)
        return self._fits[n]

    def pairs(self, occurrences):
        out = []
        for j, occ in enumerate(occurrences):
            b = set(occ)
            if not self.fits(len(b)):
                continue
            for i in {i for v in b for i in self.index.get(v, ())}:
                inter, union = len(self.inst[i] & b), len(self.inst[i] | b)
                if _j_ok(inter, union):
                    out.append((inter / union, i, j))
        return out

    def hit(self, occ):
        b = set(occ)
        if not self.fits(len(b)):
            return False
        return any(_j_ok(len(self.inst[i] & b), len(self.inst[i] | b))
                   for i in {i for v in b for i in self.index.get(v, ())})


class _Truth:
    """Prawda precyzji 4.1: wszystkie egzemplarze z nazw >= 2 węzły sprzed podziału i 4.3, także
    egzemplarze grup odrzuconych (precision_truth). Suma kolejnych warstw nie jest trafieniem (v5)."""

    def __init__(self, instances):
        self.named = _Prepared([inst for inst in instances if len(inst) > 1])

    def hit(self, occ):
        return self.named.hit(occ)


def match(instances, occurrences):
    """Dopasowanie 1:1, zachłannie od największego Jaccarda (>= 0,8); wynik jak w ocena2."""
    prepared = instances if isinstance(instances, _Prepared) else _Prepared(instances)
    used_i, used_j = set(), set()
    for J, i, j in sorted(prepared.pairs(occurrences), reverse=True):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
    return len(used_i)


def _check(report, rows, unfused):
    if unfused:
        mine = [[k, role] for _, k, role, _ in rows]
        if report.get("origin") != mine:
            raise SystemExit("Rozbicie w ocenie różni się od rozbicia w raporcie.")
    if report.get("nodes") is not None and report["nodes"] != len(rows):
        raise SystemExit("Raport dotyczy innego grafu (inna liczba węzłów).")
    if any(i < 0 or i >= len(rows) for k in report.get("kinds", []) for o in k["node_indices"] for i in o):
        raise SystemExit("Raport ma numery węzłów spoza grafu.")


def _strict(instances, singles, precision):
    instances = _Prepared(instances)
    best, best_key = (0, Fraction(0), None), (False, 0, Fraction(0))
    for members in singles:
        occ = [o for k in members for o in k["node_indices"]]
        m = match(instances, occ)
        if not m:
            continue
        prec = precision(members, occ)
        key = (m == len(instances) and prec >= PREC_EXACT, m, prec)
        if key > best_key:
            best, best_key = (m, prec, members), key
    return best, best_key


def _recover(instances, g, singles, precision, limit=None):
    """Odzysk z nazw: czy ISTNIEJE zestaw najwyżej g jednostek (rodzaj albo grupa
    similar_templates) z precyzją >= 0,8, którego suma wystąpień pokrywa 1:1 wszystkie egzemplarze.

    Przegląd wszystkich zestawów od najmniejszych (w zestawie jednej wielkości w kolejności
    raportu), najwyżej `limit` zestawów (domyślnie RECOVER_LIMIT); po osiągnięciu limitu
    „limit” = True i wynik to najlepszy zestaw spośród sprawdzonych."""
    limit = RECOVER_LIMIT if limit is None else limit
    instances = _Prepared(instances)
    cands = []
    for members in singles:
        occ = [o for k in members for o in k["node_indices"]]
        if match(instances, occ) and precision(members, occ) >= PREC_EXACT:
            cands.append((members, occ))
    chosen, got, checked, capped = (), 0, 0, False
    for size in range(1, min(g, len(cands)) + 1):
        for combo in itertools.combinations(range(len(cands)), size):
            if checked >= limit:
                capped = True
                break
            checked += 1
            m = match(instances, [o for c in combo for o in cands[c][1]])
            if m > got:
                chosen, got = combo, m
                if got == len(instances):
                    break
        if capped or got == len(instances):
            break
    return {"odzyskany": got == len(instances), "egzemplarze": len(instances), "dopasowane": got,
            "g": g, "rodzaje": ["+".join(k["signature"] for k in cands[c][0]) for c in chosen],
            "kandydaci": len(cands), "zestawy_sprawdzone": checked, "limit": capped}


def score(model, report, unfused=False, odzysk=True, t=None):
    if t is None:
        t = prawda(model, unfused)
    refs, rows = t["refs"], t["rows"]
    _check(report, rows, unfused)
    kinds = [k for k in report.get("kinds", []) if k["nodes_per_occurrence"] >= 2]
    by_sig = {k["signature"]: k for k in kinds}
    singles = [(k,) for k in kinds]
    for group in report.get("similar_templates", []):
        members = tuple(by_sig[s] for s in group if s in by_sig)
        if len(members) > 1:
            singles.append(members)
    truth = _Truth(t["precision_truth"])
    hits = {}

    def hit(o):
        key = tuple(o)
        if key not in hits:
            hits[key] = truth.hit(o)
        return hits[key]
    cache = {}

    def precision(members, occ):
        key = tuple(id(k) for k in members)
        if key not in cache:
            cache[key] = Fraction(sum(hit(o) for o in occ), len(occ))
        return cache[key]
    everything = [o for k in kinds for o in k["node_indices"]]

    out = {}
    for g in t["groups"]:
        instances = g["egzemplarze"]
        row = {"rodzaj_z_nazw": g["rodzaj_z_nazw"], "egzemplarze": len(instances),
               "węzły": sorted(len(x) for x in instances)[len(instances) // 2],
               "niespójne": g["niespójne"], "odrzucona": g["odrzucona"],
               "w_mianowniku": not g["odrzucona"] and not g["niespójne"]}
        if not g["odrzucona"]:
            best, best_key = _strict(instances, singles, precision)
            row.update({"znaleziony_ścisły": best_key[0],
                        "znaleziony_z_podziałem": match(_Prepared(instances), everything) == len(instances),
                        "pokrycie": round(best[0] / len(instances), 3), "precyzja": round(float(best[1]), 3),
                        "rodzaje": len(best[2]) if best[2] else 0})
        out[g["nazwa"]] = row
    for ref, instances in sorted(refs.items()):
        if all(len(x) == 1 for x in instances):
            out[ref] = {"egzemplarze": len(instances), "jeden operator": True}

    # Miara bez podziału 4.1 (informacyjnie).
    unsplit = []
    for ref, instances in refs.items():
        if not all(len(x) == 1 for x in instances):
            unsplit.append(_strict(instances, singles, precision)[1][0])

    recovered = {}
    if odzysk:
        for ref, instances in sorted(refs.items()):
            if all(len(x) == 1 for x in instances):
                continue
            g = len(t["modules"][ref]["grupy"])
            recovered[ref] = _recover(instances, g, singles, precision)

    volume = outside = 0
    hit_kinds = set()
    for k in kinds:
        for o in k["node_indices"]:
            volume += len(o)
            if hit(o):
                hit_kinds.add(k["signature"])
            else:
                outside += len(o)
    counted = [r for r in out.values() if r.get("w_mianowniku")]
    found = sum(r["znaleziony_ścisły"] for r in counted)
    summary = opis_prawdy(t)
    summary.pop("egzemplarze_w_mianowniku")
    summary.pop("rodzaje_z_nazw")
    summary.pop("prawda_precyzji")
    return {
        "graf": "rozbity" if unfused else "oryginalny",
        **summary,
        "rodzaje": out,
        "znalezione": found, "mianownik": len(counted),
        "ścisłe": f"{found}/{len(counted)}",
        "z_podziałem": f"{sum(r['znaleziony_z_podziałem'] for r in counted)}/{len(counted)}",
        "ścisłe_bez_podziału": f"{sum(unsplit)}/{len(unsplit)}",
        "odzysk_z_nazw": (f"{sum(r['odzyskany'] for r in recovered.values())}/{len(recovered)}"
                          if odzysk else None),
        "odzysk": recovered,
        "odzysk_limit_osiągnięty": sorted(ref for ref, v in recovered.items() if v["limit"]),
        "propozycje": len(kinds),
        "trafione_propozycje": len(hit_kinds),
        "objętość_poza_wzorcem": outside,
        "precyzja_raportu": round((volume - outside) / max(1, volume), 3),
        "precyzja_raportu_ułamek": [volume - outside, volume],
    }


def ocena_glowna(model, data, odzysk=True):
    """Miara główna 4.4 dla danych narzędzia {blocks, blocks_unfused}; brak/awaria = 0."""
    unfused = main_unfused(model)
    field = "blocks_unfused" if unfused else "blocks"
    t = prawda(model, unfused)
    total = sum(1 for g in t["groups"] if not g["odrzucona"] and not g["niespójne"])
    base = {"miara_główna": "rozbity" if unfused else "oryginalny", "rozbite_węzły_Skip": skip_count(model),
            "do_oceny": t["do_oceny"], "powody": t["reasons"], "mianownik": total}
    try:
        if data is None:
            raise SystemExit("Brak raportu.")
        if field not in data or not isinstance(data[field], dict):
            raise SystemExit(f"Brak pola {field} w raporcie.")
        r = score(model, data[field], unfused, odzysk, t=t)
        base.update({"znalezione": r["znalezione"], "ścisłe": r["ścisłe"], "precyzja_raportu": r["precyzja_raportu"],
                     "precyzja_raportu_ułamek": r["precyzja_raportu_ułamek"], "propozycje": r["propozycje"],
                     "odzysk_z_nazw": r["odzysk_z_nazw"], "odzysk_limit_osiągnięty": r["odzysk_limit_osiągnięty"],
                     "z_podziałem": r["z_podziałem"],
                     "ścisłe_bez_podziału": r["ścisłe_bez_podziału"], "pełna": r})
    except (KeyError, TypeError, ValueError, SystemExit) as error:
        base.update({"znalezione": 0, "ścisłe": f"0/{total}", "precyzja_raportu": 0.0,
                     "precyzja_raportu_ułamek": [0, 0], "propozycje": 0,
                     "odzysk_z_nazw": None, "błąd": str(error)[:200]})
    return base


def main(argv):
    model = onnx.load(argv[1], load_external_data=False)
    with open(argv[2], encoding="utf8") as f:
        data = json.load(f)
    result = {"rozbite_węzły_Skip": skip_count(model),
              "miara_główna": "rozbity" if main_unfused(model) else "ścisły"}
    for field, mode, unfused in (("blocks", "ścisły", False), ("blocks_unfused", "rozbity", True)):
        if field in data:
            try:
                result[mode] = score(model, data[field], unfused)
            except (KeyError, TypeError, ValueError, SystemExit) as error:
                result[mode] = {"błąd": str(error)[:200]}
    g = ocena_glowna(model, data, odzysk=False)
    g.pop("pełna", None)
    if result["miara_główna"] in result and "ścisłe" in result[result["miara_główna"]]:
        g["odzysk_z_nazw"] = result[result["miara_główna"]]["odzysk_z_nazw"]
    result["główna"] = g
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv)
