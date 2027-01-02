"""Przemianuj wszystkie identyfikatory grafu (węzły, wartości, wagi, wejścia, wyjścia) i porównaj raport bloków."""
import sys, json
import onnx
sys.path.insert(0, sys.argv[2])
from aim_lang.net.blocks import find_blocks
m = onnx.load(sys.argv[1], load_external_data=False)
g = m.graph
names = {}
def new(v):
    if not v:
        return v
    return names.setdefault(v, f"id_{len(names)}")
for t in g.initializer: t.name = new(t.name)
for p in (*g.input, *g.output, *g.value_info): p.name = new(p.name)
for k, n in enumerate(g.node):
    n.name = f"węzeł_{k}"
    for j, v in enumerate(n.input): n.input[j] = new(v)
    for j, v in enumerate(n.output): n.output[j] = new(v)
a = find_blocks(onnx.load(sys.argv[1], load_external_data=False)); b = find_blocks(m)
key = lambda r: sorted((k["level"], k["nodes_per_occurrence"], k["occurrences"], k["weight_sets"]) for k in r["kinds"])
sig = lambda r: sorted(k["signature"] for k in r["kinds"])
print(sys.argv[1].rsplit("/",1)[-1], "te same rodzaje i liczby:", key(a) == key(b), "| te same podpisy:", sig(a) == sig(b),
      "| te same węzły:", sorted(map(str, (k["node_indices"] for k in a["kinds"]))) == sorted(map(str, (k["node_indices"] for k in b["kinds"]))))
