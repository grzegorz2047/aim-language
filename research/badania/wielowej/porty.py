"""Wejścia i wyjścia prawdziwych sieci. Tylko odczyt grafów, bez wag i uruchamiania.
Użycie: porty.py LISTA.txt WYNIK.json, a w liście wiersze: nazwa|ścieżka.onnx"""
import json, re, sys
from collections import Counter
from pathlib import Path
import onnx

T = onnx.TensorProto.DataType.Name
wynik = {}
for wiersz in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if not wiersz.strip():
        continue
    nazwa, sciezka = wiersz.split("|")
    try:
        g = onnx.load(sciezka, load_external_data=False).graph
    except OSError as e:
        print(f"{nazwa:16} BRAK PLIKU"); continue
    wagi = {t.name for t in g.initializer}
    we = [v for v in g.input if v.name not in wagi]
    nazwy_we = {v.name for v in we}
    uzyte, zrobione, stale = set(), {}, set(wagi)
    def obejdz(graf):
        for n in graf.node:
            uzyte.update(x for x in n.input if x)
            for a in n.attribute:
                for pod in ([a.g] if a.type == a.GRAPH else a.graphs):
                    obejdz(pod); uzyte.update(o.name for o in pod.output)
    obejdz(g)
    # Od których wejść zależy wynik. Wyniki gałęzi i pętli liczymy ostrożnie: zależą od wszystkiego, co widzą.
    zalezy = {x: {x} for x in nazwy_we}
    def nazwy_w(graf):
        for n in graf.node:
            yield from n.input
            for a in n.attribute:
                for pod in ([a.g] if a.type == a.GRAPH else a.graphs):
                    yield from nazwy_w(pod)
                    yield from (o.name for o in pod.output)
    for n in g.node:
        brane = [*n.input, *(x for a in n.attribute for pod in ([a.g] if a.type == a.GRAPH else a.graphs) for x in nazwy_w(pod))]
        suma = set().union(*(zalezy.get(x, set()) for x in brane))
        for o in n.output:
            if o:
                zalezy[o], zrobione[o] = suma, n.op_type
    wy = [v.name for v in g.output]
    typ = lambda v: v.type.WhichOneof("value")
    def ksztalt(v):
        return tuple(d.dim_value if d.HasField("dim_value") else d.dim_param or "?" for d in v.type.tensor_type.shape.dim)
    sygn = lambda v: (v.type.tensor_type.elem_type, ksztalt(v))
    zle = lambda n: re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", n) is None
    def bliznieta(porty):
        c = Counter(map(sygn, porty)); return sum(v for v in c.values() if v > 1)
    o = dict(wejsc=len(we), wyjsc=len(wy), dzialan=len(g.node),
             typy_wejsc=dict(Counter(T(v.type.tensor_type.elem_type) if typ(v) == "tensor_type" else typ(v) for v in we)),
             wejscia_bez_uzycia=sorted(nazwy_we - uzyte - set(wy)),
             wyjscie_to_wejscie=[x for x in wy if x in nazwy_we], wyjscie_to_waga=[x for x in wy if x in wagi],
             wyjscia_powtorzone=len(wy) - len(set(wy)), wyjscia_uzyte_dalej=sum(x in uzyte for x in wy),
             wyjscia_bez_danych=[x for x in wy if x in zalezy and not zalezy[x]],
             wejscia_bliznieta=bliznieta(we), wyjscia_bliznieta=bliznieta(g.output),
             nazwy_do_zmiany=sum(zle(v) for v in [*nazwy_we, *wy]),
             wagi_jako_wejscia=sum(v.name in wagi for v in g.input),
             wymiary=sorted({str(d) for v in we for d in ksztalt(v) if not isinstance(d, int) or d == 0}),
             wielowynikowe=sum(len([x for x in n.output if x]) > 1 for n in g.node),
             wejscia=[[v.name, T(v.type.tensor_type.elem_type), list(ksztalt(v))] for v in we[:6]],
             wyjscia=[[v.name, T(v.type.tensor_type.elem_type), list(ksztalt(v))] for v in list(g.output)[:6]])
    wynik[nazwa] = o
    print(f"{nazwa:16} we {o['wejsc']:3} wy {o['wyjsc']:3} dz {o['dzialan']:5} bez_uzycia {len(o['wejscia_bez_uzycia']):2} "
          f"wy=we {len(o['wyjscie_to_wejscie'])} dalej {o['wyjscia_uzyte_dalej']:3} bliz {o['wejscia_bliznieta']:3}/{o['wyjscia_bliznieta']:3} "
          f"zle_nazwy {o['nazwy_do_zmiany']:3} bez_danych {len(o['wyjscia_bez_danych'])} wagi_we {o['wagi_jako_wejscia']} wielowyn {o['wielowynikowe']:3} {o['typy_wejsc']}")
Path(sys.argv[2]).write_text(json.dumps(wynik, ensure_ascii=False, indent=1), encoding="utf-8")
