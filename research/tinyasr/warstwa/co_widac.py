"""Co można odczytać z wag tej warstwy i z jej uwagi bez zgadywania znaczenia liczb.

Użycie: python co_widac.py KATALOG WYNIK.json   (KATALOG pochodzi z przygotuj_warstwe.py)
"""
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import numpy_helper

from przygotuj_warstwe import WEIGHTS
from sprawdz_warstwe import exposed

folder, out = map(Path, sys.argv[1:])
b = onnx.load(folder / "b.onnx")
v = {t.name: numpy_helper.to_array(t).astype(np.float64) for t in b.graph.initializer}
inputs = np.load(folder / "wejscia.npy")
parts = {"wzorzec uwagi": ("pytania_", "polozenia_"), "trzy bloki mnożenia": ("mnozenie",), "zbieranie z bramką": ("bramkowana_",),
         "dwa zwykłe zbierania": ("zbieranie",), "dwa sploty": ("splot",), "mieszanie i wyrównanie": ("ile_", "poziom_", "wspolny_")}
learned = {k: v[k] for k in WEIGHTS.values()}
# Tabele brzegów mają po jednej kolumnie zer dopisanej przy eksporcie, która nie jest wyuczona.
extra = {k: int((~a.any(axis=0)).sum()) * len(a) for k, a in learned.items() if k.endswith(("_poczatek", "_koniec"))}
sizes = {name: sum(a.size - extra.get(k, 0) for k, a in learned.items() if k.startswith(keys)) for name, keys in parts.items()}
assert sum(sizes.values()) == sum(a.size for a in learned.values()) - sum(extra.values())
spread = lambda a: dict(min=float(a.min()), median=float(np.median(a)), max=float(a.max()))

names = {n.op_type: n.output[0] for n in b.graph.node if n.op_type == "Softmax"}
work = exposed(b, [names["Softmax"]])
distance = np.abs(np.arange(46)[:, None] - np.arange(46))
groups = {}
for name, tables in (("32 tabele z pełnego modelu", inputs[:32]), ("16 losowych", inputs[32:])):
    attention = np.stack([work.run(None, {"wejscie": x})[0] for x in tables]).astype(np.float64)
    groups[name] = [dict(head=h, mean_distance=round(float((attention[:, h] * distance).sum(-1).mean()), 2),
                         within_2_frames=round(float((attention[:, h] * (distance <= 2)).sum(-1).mean()), 3),
                         largest_row_error=float(np.abs(attention[:, h].sum(-1) - 1).max())) for h in range(4)]
uniform = dict(mean_distance=round(float(distance.mean()), 2), within_2_frames=round(float((distance <= 2).mean()), 3))
result = dict(learned_numbers=dict(total=sum(sizes.values()), **sizes), zero_columns_added=extra,
              share_of_new=dict(middle=spread(v["ile_nowego_w_polowie"]), end=spread(v["ile_nowego_na_koncu"])),
              common_multiplier=float(v["wspolny_mnoznik"]),
              edge_strength={k: spread(1 + learned[k]) for k in extra}, attention=groups, equal_attention=uniform)
out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=1))
