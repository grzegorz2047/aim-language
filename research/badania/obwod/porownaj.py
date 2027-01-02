"""Porównanie dwóch niezależnych rachunków dróg sygnału w wersji 1.1: netdbg/paths.py (debugger) i wzorzec.py. Tylko sztuczne sieci.

    python -B -X utf8 porownaj.py sieci 0 9       losowe sieci o numerach 0-8: każda surowa tablica, każda miara, maska i każdy wiersz
    python -B -X utf8 porownaj.py sieci 9 18      dalsze sieci, każda część to najwyżej około minuty
    python -B -X utf8 porownaj.py znane           12 sieci o znanej odpowiedzi: 6 z sieci.py i 6 od Codex, oczekiwania i probe-2.json
    python -B -X utf8 porownaj.py bledy 0 6       celowe błędy ze SPEC.md i SPEC-1.1.md, wstawiane do kopii paths.py w pamięci
    python -B -X utf8 porownaj.py dopelnienie 0 5 dopełnienie i kolejność tekstów nie zmieniają wyników, a dokładne zera zostają zerami
    python -B -X utf8 porownaj.py brzegi          brak zmiany, martwa głowica, ogromna zmiana źródeł, brak danych do średniej, za krótki tekst
    python -B -X utf8 porownaj.py bity            Runner, Batch, Causes, ab i Session mają te same bity co w commicie OLD
Opcje: --debugger KATALOG (research/debugger), --praca KATALOG (na pliki z commita OLD i na sieci), --codex KATALOG (networks i probe-2.json).
Kod wyjścia 0 oznacza, że wszystko się zgadza.

Różnica względna jest liczona osobno dla każdej tablicy, tekstu, widoku, maski i składnika: max|a - b| / max|b|, gdzie b to wzorzec.
Jedna duża tablica nie zasłania więc błędu w małej. Zera, braki (None) i punkty -inf muszą być w tych samych miejscach, a nazwy takie same.
Granica to 1e-9. Oba programy dostają ten sam stan FP32 przed warstwą s, ze zwykłego przebiegu Runner.
Inną skalę mają tylko:
    cos                     różnica bezwzględna, bo cos jest liczbą od -1 do 1 i może być bliski zera
    kanały: reszta          względem największej liczby całej zmiany, bo reszta = cała - V - QK i może być o wiele mniejsza od nich
    miary kanałów: reszta   z tego samego powodu: długość reszty (pierwiastek miary) względem długości całej zmiany. W via_k reszta jest zerem:
                            wzorzec daje dokładne 0, a debugger 2,5e-32, czyli zaokrąglenie długości 1,6e-16
Inne granice:
    1e-5        stan FP32 policzony osobno przez wzorzec: inna kolejność działań FP32 (błąd jednego działania 6e-8) musi dać inne ostatnie bity.
                Te bity nie wchodzą do pozostałych porównań
    z manifestu zera i dolne granice wielkości w sieciach z sieci.py (0, 1e-24 albo 1e-12), każda z powodem zapisanym w manifeście
    0           dokładne zera w częściach brzegi i dopelnienie, równe bity w części bity
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np

import wzorzec as W


SCRATCH = Path("<brudnopis>")
OLD = "883a417"
LIMIT, PREFIX_LIMIT = 1e-9, 1e-5
METHODS = {"zero": "zero", "srednia": "mean", "dawca": "donor", "stala": "constant"}   # Nazwa sposobu i jej zapis w wierszach.
VIEW = {"q0": "q_raw", "q": "q", "scores": "points", "attention": "att", "z": "z", "h": "h"}   # Nazwa w debuggerze: nazwa we wzorcu.
WAYS = {"v": "V", "qk": "QK", "whole": "calosc"}
TEXT_FIELDS = ("n", "words", "rodzina", "h_suma", "h_kwadrat")
ROW_KEYS = {"document_id", "rodzina", "source_layer", "source_heads", "mask", "intervention", "target", "view", "components", "normalization", "cos",
            "n", "h_suma", "h_kwadrat", "pelna", *(x + tail for x in ("D", "S", "N", "E", "iloczyn_S", "iloczyn_ME") for tail in ("", "_q"))}


# Losowe przypadki.

def make_case(seed):
    """Sieć, teksty różnej długości, źródła, głowica czytająca, grupy i kanały. Ten sam numer daje zawsze to samo."""
    rng, distance = np.random.default_rng(7000 + seed), seed % 3 + 1
    w, cfg = W.random_network(seed, groups=seed // 3 % 3 + 1)
    s = int(rng.integers(cfg.layers - distance))
    t, r = s + distance, int(rng.integers(cfg.heads))
    heads = rng.choice(cfg.heads, int(rng.integers(1, min(3, cfg.heads) + 1)), replace=False).tolist()   # Kolejność też jest losowa.
    same = int(rng.integers(4, 12))   # Dwa teksty tej samej długości, żeby dało się zamienić dawców.
    lengths = [same, 2, int(rng.integers(3, 21)), (3, 20)[seed % 2], same, int(rng.integers(3, 21)), 1]

    def text(n):
        return rng.integers(cfg.vocab, size=n).tolist()
    parts = [f"L{s}.H{h}" for h in heads] + [f"L{s}.MLP"]
    for l in range(s + 1, t):
        parts += [*(f"L{l}.H{h}" for h in range(cfg.heads)), f"L{l}.MLP"]
    count = int(rng.integers(1, min(6, len(parts)) + 1))
    where = rng.permutation(np.r_[np.arange(count), rng.integers(count, size=len(parts) - count)])
    channels = []
    for l in range(s + 1, t):
        some = rng.choice(cfg.heads, int(rng.integers(1, cfg.heads + 1)), replace=False).tolist()
        channels += [f"L{l}.H{some[0]}", "+".join(f"L{l}.H{h}" for h in some), f"L{l}.uwaga", f"L{l}.V0"]
        if cfg.groups > 1:
            channels += [f"L{l}.V1", f"L{l}.V0+L{l}.V1"]
        if cfg.groups > 2:   # Grupa K/V i głowica spoza niej.
            channels += [f"L{l}.V1+L{l}.H{cfg.heads - 1}"]
    c = SimpleNamespace(seed=seed, w=w, cfg=cfg, s=s, t=t, r=r, heads=heads, channels=list(dict.fromkeys(channels)),
                        rows=[text(n) for n in lengths], donors=[text(n) for n in lengths], fit=[text(int(n)) for n in (1, 2, *rng.integers(3, 15, 4))],
                        constants={h: rng.standard_normal(cfg.head) for h in heads}, families=["bajki", None, "listy", "bajki", "kod", None, "kod"],
                        groups={f"grupa {g}": [p for p, i in zip(parts, where) if i == g] for g in range(count)})
    c.fit = [[(i + 1) % cfg.vocab for i in row] if row in c.rows else row for row in c.fit]   # Średnia ma być z innych tekstów niż badane.
    return ready(c, f"losowa {seed}")


def ready(c, name):
    """Dodaj model debuggera i wspólny stan FP32 przed warstwą s."""
    from netdbg.model import Config, Model
    from netdbg.runner import Runner
    c.model = Model(Config(**asdict(c.cfg)), c.w, None, name)
    runner = Runner(c.model)
    c.state = lambda row: runner.run(row).resid[c.s]   # Zwykły przebieg FP32.
    c.kept = [n for n, row in enumerate(c.rows) if len(row) >= 3]
    return c


def channel_heads(c, name):
    return (int(name[1:].split(".")[0]), list(range(c.cfg.heads))) if name.endswith(".uwaga") else W.channel_heads(c.cfg, name)


def larger_groups(c, method="zero"):
    """Pary kanał i grupa M, w których M zawiera cały kanał i coś jeszcze."""
    groups = custom(c, method) or {}
    return sum({f"L{l}.H{h}" for h in heads} < set(g) for l, heads in (channel_heads(c, name) for name in c.channels) for g in groups.values())


def custom(c, method):
    """Grupy domyślne i własne na zmianę: w każdej sieci dwa sposoby z jednymi i dwa z drugimi."""
    return c.groups if (c.seed // 3 + list(METHODS).index(method)) % 2 else None


# Oba rachunki jako płaskie słowniki {(rodzaj, tekst, szczegół): tablica, liczba albo opis}.

def arguments(c, method, groups, which):
    return dict(rows=[c.rows[n] for n in which], sources=[f"L{c.s}.H{h}" for h in c.heads], reader=f"L{c.t}.H{c.r}", method=method, groups=groups,
                channels=list(c.channels), fit_rows=c.fit if method == "srednia" else None,
                donors=[c.donors[n] for n in which] if method == "dawca" else None,
                constants={f"L{c.s}.H{h}": v for h, v in c.constants.items()} if method == "stala" else None)


def debugger(paths, c, method, groups, order=None):
    """Wynik modułu paths (dobrego albo zepsutego). order: które teksty podać razem i w jakiej kolejności."""
    which = range(len(c.rows)) if order is None else order
    args = arguments(c, method, groups, which)
    raw, out = paths.Paths(c.model).raw(**args), {}
    record = json.loads(json.dumps(paths.Paths(c.model).run(**args, rodziny=[c.families[n] for n in which]), allow_nan=False))
    for checks in (raw["checks"], record["checks"]):
        for key, v in checks.items():
            if key not in ("limit", "ok") and v is not None and not v <= LIMIT or key == "ok" and v is not True:
                out["kontrola debuggera", None, key] = float(v)
    for i, k in enumerate(raw["index"]):
        n, T = which[k], len(c.rows[which[k]])

        def put(kind, detail, x, square=False):
            if not np.isnan(x[T:]).all() or square and not np.isin(x[:T, T:], (0, -np.inf)).all():
                raise AssertionError(f"{kind}: słowa dopełnienia udają wynik.")
            out[kind, n, detail] = x[:T, :T] if square else x[:T]

        def put_view(kind, detail, v):
            for name, x in v.items():
                put(f"{kind}: {name}", detail, x, name in ("scores", "attention"))
        for h, x in zip(c.heads, raw["replacement"][i]):
            put("zastąpienie", h, x)
        for name in ("start", "before", "after"):
            put(name, None, raw[name][i])
        for name, x in raw["parts"].items():
            put("składniki", name, x[i])
        for name, x in zip(raw["groups"], raw["changes"][i]):
            put("zmiany grup", name, x)
        for u in range(2 ** len(raw["groups"])):
            put_view("widoki", frozenset(g for k, g in enumerate(raw["groups"]) if u >> k & 1), {key: x[i, u] for key, x in raw["views"].items()})
        put_view("pełna zmiana", None, {key: x[i] for key, x in raw["full"].items()})
        for name, x in raw["channels"].items():
            for way in (*WAYS, "rest"):
                put("kanały: reszta" if way == "rest" else "kanały", (name, way), x[way][i])
            for j, way in enumerate(WAYS):
                put_view("widoki kanałów", (name, way), {key: v[i, j] for key, v in x["views"].items()})
        for key, x in raw["masks"].items():
            for m in range(x.shape[1]):
                for j, way in enumerate(("Q", "pelna")):
                    put(f"maski: {key}", (way, m), x[i, m, j])
    for name, heads in record["channels"].items():
        out["opis kanału", None, name] = sorted(heads)
    rows = iter(record["wiersze"])
    for k, x in enumerate(record["texts"]):
        n = which[k]
        flat_rows(out, n, k, x, [next(rows) for _ in record["groups"]], [g["name"] for g in record["groups"]])
        if x["h"] is None:
            out["odrzucony", n, None] = float(all(x[key] is None for key in ("q", "channels", "maski", "n", "h_suma", "h_kwadrat")))
            continue
        for key in TEXT_FIELDS:
            out["pola tekstu", n, (key,)] = x[key]
        for name in ("h", "q"):
            for key, v in x[name].items():
                kind = {"cos": "miary: cos", "iloczyn_S": "miary: iloczyny", "iloczyn_ME": "miary: iloczyny"}.get(key, "miary")
                out.update({(kind, n, (name, key, g)): one for g, one in v.items()} if isinstance(v, dict) else {(kind, n, (name, key)): v})
        for name, one in x["channels"].items():
            for key, v in one.items():
                out.update({("miary: cos" if key == "cos" else "miary kanałów: reszta" if way == "rest" else "miary kanałów", n, (name, key, way)): y
                            for way, y in v.items()})
        for m, one in enumerate(x["maski"]["masks"]):
            out["maski: opis", n, m] = one["mask"], one["sources"]
            out.update({("maski: D", n, (m, key, way)): v for key in ("h", "q") for way, v in one[key]["D"].items()})
        for one in x["maski"]["interactions"]:
            out.update({(f"interakcje: {what}", n, (tuple(one["sources"]), key, way)): v
                        for key in ("h", "q") for what in ("wektory", "energia") for way, v in one[key][what].items()})
    if next(rows, None) is not None:
        out["za dużo wierszy", None, None] = 1.0
    return out


def flat_rows(out, n, k, x, rows, groups):
    """Wiersze: liczby mają być tymi samymi liczbami co w texts, a opis porównujemy ze wzorcem."""
    for group, row in zip(groups, rows):
        def value(key, name):
            v = x[key] and x[key][name]
            return v[group] if isinstance(v, dict) else v
        same = {**{name: x[name] for name in ("rodzina", "n", "h_suma", "h_kwadrat")}, **{name: value("h", name) for name in ("pelna", "cos")},
                **{name + tail: value(key, name) for key, tail in (("h", ""), ("q", "_q")) for name in ("D", "S", "N", "E", "iloczyn_S", "iloczyn_ME")}}
        about = {key: v for key, v in row.items() if key not in same}
        good = row.keys() == ROW_KEYS and {key: row[key] for key in same} == same and about.pop("document_id") == str(k)
        out["wiersze", n, group] = (good, about)


def replacement(c, method, n):
    length, x = len(c.rows[n]), (c.w, c.cfg, c.s, c.heads)
    if method == "zero":
        return W.source_zero(c.cfg, c.heads, length)
    if method == "srednia":
        return W.source_mean(*x, length, [c.state(row) for row in c.fit])
    if method == "dawca":
        return W.source_donor(*x, length, c.state(c.donors[n]))
    return W.source_constant(c.cfg, c.heads, length, c.constants)


def reference(c, method, groups):
    """To samo ze wzorca, tekst po tekście."""
    out, names = {}, [f"L{c.s}.H{h}" for h in c.heads]
    channels = {name: channel_heads(c, name) for name in c.channels}
    for name, (l, heads) in channels.items():
        out["opis kanału", None, name] = sorted(f"L{l}.H{h}" for h in heads)
    given = groups or {f"L{l}.{x}": ([f"L{l}.MLP"] if x == "MLP" else names if l == c.s else [f"L{l}.H{h}" for h in range(c.cfg.heads)])
                       for l in range(c.s, c.t) for x in ("uwaga", "MLP")}

    def components(group):
        for l in range(c.s, c.t):
            heads = [p for p in group if p.startswith(f"L{l}.H")]
            yield from [f"attn{l}"] if len(heads) == (len(names) if l == c.s else c.cfg.heads) else heads
            yield from [f"ffn{l}"] if f"L{l}.MLP" in group else []
    for n, row in enumerate(c.rows):
        for g, group in given.items():
            out["wiersze", n, g] = True, dict(source_layer=c.s, source_heads=c.heads, mask=2 ** len(c.heads) - 1, intervention=METHODS[method],
                                              target=f"L{c.t}.H{c.r}", view="Q_only", components=list(components(group)), normalization="recomputed")
        x, new = c.state(row), replacement(c, method, n)
        if n not in c.kept:
            try:
                W.analyze(c.w, c.cfg, x, c.s, c.t, c.r, new)
            except ValueError:
                out["odrzucony", n, None] = 1.0
            continue
        a = W.analyze(c.w, c.cfg, x, c.s, c.t, c.r, new, given, c.families[n])
        run, views = a["run"], a["views"]

        def put_view(kind, detail, v):
            for name, key in VIEW.items():
                out[f"{kind}: {name}", n, detail] = v[key]
        for h in c.heads:
            out["zastąpienie", n, h] = new[h]
        out["start", n, None], out["before", n, None], out["after", n, None] = x, run["xA"][c.t], run["xB"][c.t]
        for name, v in run["parts"].items():
            out["składniki", n, name] = v
        for name, group in given.items():
            out["zmiany grup", n, name] = sum(run["parts"][p] for p in group)
        for chosen, v in views.items():
            put_view("pełna zmiana" if chosen == "pelna" else "widoki", None if chosen == "pelna" else chosen, v)
        for key in TEXT_FIELDS:
            out["pola tekstu", n, (key,)] = a["text"]["n" if key == "words" else key]
        out["miary", n, ("h", "D")], out["miary", n, ("h", "pelna")], out["miary", n, ("q", "D")] = (a["text"][key] for key in ("D", "pelna", "D_q"))
        for g, m in a["measures"].items():
            out["miary: cos", n, ("h", "cos", g)] = m["cos"]
            for name, tail in (("h", ""), ("q", "_q")):
                out.update({("miary", n, (name, key, g)): m[key + tail] for key in "SNE"})
                out.update({("miary: iloczyny", n, (name, key, g)): m[key + tail] for key in ("iloczyn_S", "iloczyn_ME")})
        for name, (l, heads) in channels.items():
            found = W.channels(c.w, c.cfg, run, l, heads)
            for way, key in (*WAYS.items(), ("rest", "reszta")):
                total = sum(v[key] for v in found.values())
                out["kanały: reszta" if way == "rest" else "kanały", n, (name, way)] = total
                if way != "rest":
                    out["miary kanałów", n, (name, "size", way)] = W.mean_square(total)
            out["miary kanałów: reszta", n, (name, "size", "rest")] = W.channel_rest(found)
            for way, key in WAYS.items():
                v = W.channel_view(c.w, c.cfg, run, c.r, found, key)
                m = W.channel_measures(views, given, v)
                put_view("widoki kanałów", (name, way), v)
                out["miary kanałów", n, (name, "S", way)], out["miary kanałów", n, (name, "q_S", way)] = m["S"], m["S_q"]
                out["miary: cos", n, (name, "cos", way)] = m["cos"]
        masks = W.source_masks(c.w, c.cfg, x, c.s, c.t, c.r, new, c.heads)
        for m in masks["x"]:
            out["maski: opis", n, m] = m, [name for i, name in enumerate(names) if m >> i & 1]
        for way in ("Q", "pelna"):
            for m, v in masks["views"][way].items():
                out["maski: h", n, (way, m)], out["maski: q", n, (way, m)] = v["h"], v["q"]
                out["maski: D", n, (m, "h", way)], out["maski: D", n, (m, "q", way)] = masks["D"][way][m], masks["D_q"][way][m]
            for key, found in masks["interactions"][way].items():
                for pick, v in found.items():
                    detail = tuple(names[i] for i in pick), key, way
                    out["interakcje: wektory", n, detail], out["interakcje: energia", n, detail] = v["kwadrat"], v["energia"]
    return out


def gap(got, want, size=None):
    """Największa względna różnica. Inny kształt, inny opis, inne miejsca braków albo liczba zamiast zera to nieskończoność."""
    if got is None or want is None or isinstance(want, (str, tuple)) or isinstance(want, list) and isinstance(want[0], str):
        return 0.0 if got == want else np.inf
    got, want = np.asarray(got, float), np.asarray(want, float)
    if got.shape != want.shape or not np.array_equal(np.isfinite(got), np.isfinite(want)) or not np.array_equal(got[~np.isfinite(got)], want[~np.isfinite(want)]):
        return np.inf
    ok = np.isfinite(want)
    off, size = np.abs(got[ok] - want[ok]).max(), np.abs(want[ok]).max() if size is None else size
    return float(off / size) if size else 0.0 if off == 0 else np.inf


def natural(want, kind, n, detail):
    """Skala inna niż sam wynik, opisana na początku pliku. None: skalą jest wynik wzorca."""
    if kind == "miary: cos":
        return 1.0
    if kind == "kanały: reszta":
        return np.abs(want["kanały", n, (detail[0], "whole")]).max()
    if kind == "miary kanałów: reszta":
        return want["miary kanałów", n, (detail[0], "size", "whole")] ** .5
    return None


def differences(got, want):
    """Rodzaj -> (największa różnica, gdzie). Inny zestaw wyników to nieskończoność."""
    worst = {}
    for key in got.keys() | want.keys():
        value = np.inf
        if key in got and key in want:
            a, b = (x[key] ** .5 if key[0] == "miary kanałów: reszta" else x[key] for x in (got, want))
            value = gap(a, b, natural(want, *key))
        if value >= worst.get(key[0], (-1,))[0]:
            worst[key[0]] = value, key
    return worst


# Części.

def networks(first, last):
    from netdbg import paths
    total, prefix, count, kinds = {}, 0.0, {}, {"domyślne": 0, "własne": 0}
    for seed in range(first, last):
        c, started, here = make_case(seed), time.time(), 0.0
        for row in c.rows:
            prefix = max(prefix, gap(W.state_before(c.w, c.cfg, row, c.s), c.state(row)))
        for method in METHODS:
            groups = custom(c, method)
            kinds["własne" if groups else "domyślne"] += 1
            want = reference(c, method, groups)
            for kind, (value, key) in differences(debugger(paths, c, method, groups), want).items():
                here = max(here, value)
                if value >= total.get(kind, (-1,))[0]:
                    total[kind] = value, f"sieć {seed}, {method}, tekst {key[1]}, {key[2]}"
            for kind, *_ in want:
                count[kind] = count.get(kind, 0) + 1
        print(f"sieć {seed:2}: warstw {c.cfg.layers}, głowic {c.cfg.heads} po {c.cfg.head}, grup K/V {c.cfg.groups}, źródła L{c.s}.H{c.heads}, cel L{c.t}.H{c.r}, "
              f"t-s {c.t - c.s}, słów {[len(r) for r in c.rows]}, własnych grup {len(c.groups)}, kanałów {len(c.channels)}, "
              f"par kanał i większa od niego grupa M {larger_groups(c, 'zero') or larger_groups(c, 'srednia')}: {here:.1e}  ({time.time() - started:.1f} s)", flush=True)
    print(f"Porównania: {kinds}. Największe różnice względne (granica {LIMIT:.0e}):")
    for kind, (value, where) in sorted(total.items()):
        print(f"  {'dobrze' if value <= LIMIT else 'BŁĄD  '} {value:8.1e}  {kind} (sztuk: {count.get(kind, 0)})" + (f"  [{where}]" if value > LIMIT or value == max(v[0] for v in total.values()) else ""))
    print(f"  {'dobrze' if prefix <= PREFIX_LIMIT else 'BŁĄD  '} {prefix:8.1e}  stan FP32 przed warstwą s policzony osobno przez wzorzec (granica {PREFIX_LIMIT:.0e})")
    return prefix <= PREFIX_LIMIT and all(v <= LIMIT for v, _ in total.values())


def expectations(c, out, middle):
    """Wielkości z legendy sieci.py, złożone z płaskiego wyniku jednego programu. middle: liczby pośrednika z tego samego programu."""
    found = {**middle, "odbiorca/q_A": np.abs(out["widoki: q", 0, frozenset()]).max()}
    for (kind, n, x), v in out.items():
        if kind in ("miary", "miary: iloczyny"):
            found[(f"grupa/{x[2]}/" if len(x) > 2 else "") + x[1] + "_q" * (x[0] == "q")] = v
        elif kind.startswith("miary kanałów"):
            way = {**WAYS, "rest": "reszta"}[x[2]]
            found[f"kanal/{x[0]}/{way}/" + {"size": "zmiana", "S": "S", "q_S": "S_q"}[x[1]]] = v
        elif kind == "maski: D":
            found[f"maska/{x[2]}/{x[0]}/D" + "_q" * (x[1] == "q")] = v
        elif kind.startswith("interakcje") and not (kind == "interakcje: energia" and x[1] == "q"):
            mask = sum(1 << i for i, h in enumerate(c.heads) if f"L{c.s}.H{h}" in x[0])
            found[f"mieszana/{x[2]}/{mask}/" + (x[1] if kind == "interakcje: wektory" else "energia")] = v
    return found


def middle_head(c, paths=None):
    """Zmiany Q, K i V głowicy L1.H3 oraz najmniejszy rozrzut jej uwagi. paths: z debuggera, bez niego: ze wzorca."""
    T = len(c.rows[0])
    if paths:
        r, e = paths.Paths(c.model).raw(c.rows, [f"L0.H{h}" for h in c.heads], "L1.H3", "zero"), paths.Exact(c.model)
        sides = [(v["q"][0], e.turn(e.project(1, "k", x[0], [3]))[0], e.project(1, "v", x[0], [3])[0], v["attention"][0])
                 for v, x in (({k: a[:, 0] for k, a in r["views"].items()}, r["before"]), (r["full"], r["after"]))]
    else:
        weights, run = W.layer_weights(c.w, 1), W.run_pair(c.w, c.cfg, c.state(c.rows[0]), 0, 2, W.source_zero(c.cfg, c.heads, T))
        sides = [(*x[1:], W.pattern(*x[1:3])[1]) for x in (W.head_inputs(c.cfg, weights, 3, run[k][1]) for k in ("xA", "xB"))]
    return {**{f"posrednik/L1.H3/{name}": np.abs(sides[0][i] - sides[1][i]).max() for i, name in enumerate("qkv")},
            "posrednik/L1.H3/rozrzut": min(np.ptp(a[t, :t + 1]) for *_, a in sides for t in range(2, T))}


def read_networks(folder):
    """Manifest i sieci. Każda tablica musi mieć skrót i kształt z manifestu."""
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    for name, info in manifest["cases"].items():
        path = folder / f"{name}.npz"
        if sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise AssertionError(f"{path}: inny skrót pliku.")
        with np.load(path, allow_pickle=False) as data:
            w = {key: data[key] for key in data.files}
        for key, meta in info["tensors"].items():
            if [list(w[key].shape), w[key].dtype.str, sha256(w[key].tobytes()).hexdigest()] != [meta["shape"], meta["dtype"], meta["sha256"]] or w.keys() != info["tensors"].keys():
                raise AssertionError(f"{path}: inna tablica {key}.")
        ids, places = w.pop("ids").tolist(), w.pop("position_ids").tolist()
        info = {**{k: v for k, v in manifest.items() if k != "cases"}, **info}
        if ids != info["ids"] or places != list(range(len(ids))):
            raise AssertionError(f"{path}: inne tokeny albo pozycje.")
        yield name, info, w


def known_case(name, info, w):
    """Sieć z manifestu jako przypadek. Średnia i dawca pochodzą z innych tekstów z tego samego słownika."""
    cfg = W.Cfg(**info["config"])
    sources = [int(x.removeprefix("L0.H")) for x in info.get("sources", [info.get("source")])]
    reader = info.get("reader", info.get("target"))
    rng, T = np.random.default_rng(5), len(info["ids"])
    groups = info.get("groups") or {"M": [f"L1.H{h}" for h in range(cfg.heads)] + ["L1.MLP"], "reszta": [f"L0.H{h}" for h in sources] + ["L0.MLP"]}
    c = SimpleNamespace(seed=0, w=w, cfg=cfg, s=0, t=2, r=int(reader.removeprefix("L2.H")), heads=sources, groups=groups, families=[name],
                        channels=["L1.V0", "L1.V1", "L1.V2", "L1.V0+L1.V1", "L1.uwaga"], rows=[info["ids"]], donors=[info["ids"][::-1]],
                        fit=[rng.integers(cfg.vocab, size=n).tolist() for n in (T + 1, T + 3)], constants={h: rng.standard_normal(cfg.head) for h in sources})
    for channel, heads in info.get("channels", {}).items():   # Nazwa grupy i lista głowic z manifestu mają znaczyć to samo.
        if W.channel_heads(cfg, channel) != (1, [int(x.removeprefix("L1.H")) for x in heads]):
            raise AssertionError(f"{name}: kanał {channel} ma inne głowice.")
    return ready(c, name)


def known(work, codex):
    """Sieci o znanej odpowiedzi: pełne porównanie czterema sposobami, oczekiwania z manifestu i liczby Codex."""
    import sieci
    from netdbg import paths
    folder = work / "sieci"
    if not folder.exists():
        sieci.export(folder)
    sieci.verify(folder)
    probe, good = json.loads((codex / "probe-2.json").read_text("utf-8")), True
    for name, info, w in (*read_networks(folder), *read_networks(codex / "networks")):
        c, worst, zeros = known_case(name, info, w), {}, [0, 0]
        for method in METHODS:
            got, want = debugger(paths, c, method, c.groups), reference(c, method, c.groups)
            found = differences(got, want)
            worst[method] = max(found.values(), key=lambda x: x[0])
            if method == "zero":
                both = {"debugger": (got, middle_head(c, paths)), "wzorzec": (want, middle_head(c))}
        ok = all(v <= LIMIT for v, _ in worst.values())
        print(f"{name}: różnice programów " + ", ".join(f"{m} {v:.1e}" for m, (v, _) in worst.items()) + "".join(f"\n  BŁĄD {m}: {v:.1e} {k}" for m, (v, k) in worst.items() if v > LIMIT))
        for program, (out, middle) in both.items():
            if "expected" in info:
                values = {k: abs(v) for k, v in expectations(c, out, middle).items()}
                zero = [(x, e["najwyzej"], values.get(x, np.inf)) for e in info["expected"]["zera"] for x in e["wielkosci"]]
                big = [(x, e["co_najmniej"], values.get(x, -np.inf)) for e in info["expected"]["niezerowe"] for x in e["wielkosci"]]
                bad = [x for x in zero if not x[2] <= x[1]] + [x for x in big if not x[2] >= x[1]]
                print(f"  {program}: zer {len(zero)} (dokładnych {sum(v == 0 for *_, v in zero)}, największe {max(v for *_, v in zero):.1e}), niezerowych {len(big)} "
                      f"(najmniejszy zapas {min(v / e for _, e, v in big):.1f} razy), niespełnionych {len(bad)}", *bad[:4])
            else:
                bad, text = against_probe(out, probe[name])
                print(f"  {program}: {text}", *bad[:4])
            ok &= not bad
        good &= ok
    return good


def against_probe(out, probe):
    """Liczby Codex dla tej samej sieci, M = cała warstwa 1. Jego stany pośrednie są w FP32, a odczyt odbiorcy w FP64."""
    m = {**{k: out["miary", 0, x] for k, x in (("D", ("h", "D")), ("S", ("h", "S", "M")), ("N", ("h", "N", "M")), ("E", ("h", "E", "M")), ("pelna", ("h", "pelna")))},
         "iloczyn_S": out["miary: iloczyny", 0, ("h", "iloczyn_S", "M")], **{k: out["pola tekstu", 0, (k,)] for k in ("n", "h_suma", "h_kwadrat")}}
    pairs = {k: (m[k], v) for k, v in probe["metrics"].items()}
    base = out["widoki: h", 0, frozenset()]
    for cut, chosen in (("L1.V0", []), ("L1.V1", ["M"]), ("L1.V2", []), ("L2.Q0", ["reszta"])):   # Przecięcie jednej drogi to widok z tą drogą.
        pairs[f"{cut}: max_change_h"] = np.abs(out["widoki: h", 0, frozenset(chosen)] - base)[2:].max(), probe["cuts"][cut]["max_change_h"]
    off = {k: gap(a, b) for k, (a, b) in pairs.items()}
    bad = [(k, v, pairs[k]) for k, v in off.items() if v > LIMIT]
    return bad, f"pól z probe-2.json {len(pairs)}, zer {sum(not np.any(b) for _, b in pairs.values())}, największa różnica {max(off.values()):.1e}, niezgodnych {len(bad)}"


# Celowe błędy.

def broken(*changes):
    """Kopia paths.py w pamięci z podmienionym tekstem. Plik na dysku zostaje bez zmian."""
    from netdbg import paths
    source = Path(paths.__file__).read_text("utf-8")
    for good, bad in changes:
        if source.count(good) != 1:
            raise AssertionError(f"Wzór do podmiany występuje {source.count(good)} razy: {good}")
        source = source.replace(good, bad)
    module = ModuleType("netdbg.paths_w_pamieci")
    module.__file__, module.__package__ = paths.__file__, "netdbg"
    exec(compile(source, "paths.py w pamięci", "exec"), module.__dict__)
    return module


def used_groups(c):
    """Głowice, które coś liczą, i ich grupy K/V."""
    each = c.cfg.heads // c.cfg.groups
    return [(h, h // each) for h in (range(c.cfg.heads) if c.t - c.s > 1 else (c.r, *c.heads))]


def more_sources(c):
    return len(c.heads) > 1


SWAP = "{{0: 1, 1: 0}}.get({0}, {0})"
MISTAKES = [   # Opis, sposób zastąpienia, dobry zapis, zepsuty zapis, kiedy błąd w ogóle coś zmienia. Najpierw lista ze SPEC.md.
    ("K z B zamiast A", "zero", "self._look(job, states, ka, va)", "self._look(job, states, keys(b)[0], va)", None),
    ("V z B zamiast A", "zero", "self._look(job, states, ka, va)", "self._look(job, states, ka, keys(b)[1])", None),
    ("skala normy z A w widoku", "zero", 'e.project(l, "q", x[:, u], [r])', 'e.project(l, "q", x[:, u], [r], scale(x[:, 0], self.cfg.eps))', None),
    ("średnia dla słowa 0 użyta wszędzie", "srednia", "np.minimum(np.arange(length), 2)", "np.zeros(length, int)", None),
    ("zamieniony dawca (teksty 0 i 4)", "dawca", "self._sources(job, job.donors[n])", "self._sources(job, job.donors[{0: 4, 4: 0}.get(n, n)])", None),
    ("słowa 0 i 1 w mierze", "zero", "measured[:, :FIRST] = False", "pass", None),
    ("słowa dopełnienia w mierze", "zero", 'measured = r["real"].copy()', 'measured = np.ones_like(r["real"])', None),
    ("słowa dopełnienia w średniej", "srednia", "z = self._sources(job, r)[1]", "z = self._sources(job, r + [0] * (max(map(len, rows)) - len(r)))[1]", None),
    ("ΔFFN(s) pominięte", "zero", 'parts[str(Piece("MLP", l))] = fb - fa', 'parts[str(Piece("MLP", l))] = (fb - fa) * (l > s)', None),
    ("zła grupa K/V głowicy", "zero", "[self.m.group(h) for h in heads]", "[h % self.cfg.groups for h in heads]",
     lambda c: any(h % c.cfg.groups != g for h, g in used_groups(c))),
    ("N policzone jak S", "zero", "size(whole - x[:, without])", "size(alone)", lambda c: len(custom(c, "zero") or "dwie") > 1),
    ("RoPE pominięte", "zero", "return rotate(x, *(table", "return x\n        return rotate(x, *(table", None),
    # Część G ze SPEC-1.1.md.
    ("G: RoPE z tablic FP64", "zero", "rotate(x, *(table.astype(np.float64) for table in rope(self.cfg, x.shape[-2])))",
     "rotate(x, *(f(np.tile(np.arange(x.shape[-2])[:, None] * self.cfg.theta ** (-np.arange(0, self.cfg.head, 2) / self.cfg.head), 2)) for f in (np.cos, np.sin)))", None),
    ("G: średnia ważona słowami zamiast tekstami", "srednia", "total[k] += part.mean(1)\n                    count[k] += 1\n",
     "total[k] += part.sum(1)\n                    count[k] += part.shape[1]\n", None),
    ("G: V0 i V1 zamienione w nazwie kanału", "zero", "self.m.group(p.index)) ==", SWAP.format("self.m.group(p.index)") + ") ==", lambda c: c.channels and c.cfg.groups > 1),
    ("G: V0 i V1 zamienione w wagach K i V", "zero", "[self.m.group(h) for h in heads]", "[" + SWAP.format("self.m.group(h)") + " for h in heads]",
     lambda c: c.cfg.groups > 1 and any(g < 2 for _, g in used_groups(c))),
    ("G: zła oś wag Q (i K, V)", "zero", ".reshape(-1, self.cfg.head, self.cfg.width)", ".reshape(self.cfg.head, -1, self.cfg.width).swapaxes(0, 1)", None),
    ("G: zła oś wag O", "zero", "reshape(self.cfg.width, self.cfg.heads, -1).transpose(1, 2, 0)", "reshape(self.cfg.width, -1, self.cfg.heads).transpose(2, 1, 0)", None),
    ("G: stan po FFN w uwadze źródeł", "zero", "x = self._start(row, s)", "x = self._start(row, s + 1)", None),
    ("G: stan po FFN w uwadze warstwy pośredniej", "zero", "wb, vb, zb = heads(l, b)", "wb, vb, zb = heads(l, b + e.mlp(l, b))", lambda c: c.t - c.s > 1),
    ("G: przeciwny znak każdego składnika", "zero", "states[:, has[:, g]] += parts", "states[:, has[:, g]] -= parts", None),
    ("G: przeciwny znak ΔFFN", "zero", 'parts[str(Piece("MLP", l))] = fb - fa', 'parts[str(Piece("MLP", l))] = fa - fb', None),
    ("G: E policzone jak N", "zero", '"E": size(rest)', '"E": size(whole - x[:, without])', None),
    ("G: iloczyn_ME policzony jak iloczyn_S", "zero", '"iloczyn_ME": mean(alone, rest)', '"iloczyn_ME": mean(alone, whole - none)', None),
    ("G: zamienione bity masek", "zero", "if m >> i & 1:\n                        z[", "if m >> (S - 1 - i) & 1:\n                        z[", more_sources),
    ("G: energia podana jako interakcja wektorów", "zero", '"wektory": size(mixed(y))', '"wektory": mixed(size(y))', more_sources),
    # Błędy spoza obu list.
    ("dodatkowo: interakcja wektorów podana jako energia", "zero", '"energia": mixed(size(y))', '"energia": size(mixed(y))', more_sources),
    ("dodatkowo: warianty masek zamienione", "zero", "((ka, va), kv)", "(kv, (ka, va))", None),
    ("dodatkowo: słowo 1 bez osobnej średniej", "srednia", "np.minimum(np.arange(length), 2)", "np.arange(length).clip(0, 1) * 2", None),
    ("dodatkowo: kanał V i kanał Q z K zamienione", "zero", '"v": by_v, "qk": by_qk', '"v": by_qk, "qk": by_v', lambda c: c.channels),
    ("dodatkowo: kanał razem z resztą swojej grupy", "zero", 'for c in channels.values():\n            c["views"] = self._look(job, a[:, None] + np.stack(',
     'for name, c in channels.items():\n            g = next(g for g, group in enumerate(job.groups.values()) if Piece("H", job.channels[name][0], job.channels[name][1][0]) in group)\n'
     '            c["views"] = self._look(job, states[:, [1 << g]] - c["whole"][:, None] + np.stack(', lambda c: larger_groups(c)),
    ("dodatkowo: h_suma razem ze słowami 0 i 1", "zero", "np.where(measured[..., None], base, 0)", 'np.where(r["real"][..., None], base, 0)', None),
    ("dodatkowo: wiersz z liczbami innej grupy", "zero", "{k: value(x[\"h\"], k, group)", "{k: value(x[\"h\"], k, [*job.groups][0])", lambda c: len(custom(c, "zero") or "dwie") > 1),
]


def mistakes(first=0, last=6):
    """Każdy błąd na wielu sieciach. Wykryty znaczy: na każdej sieci, w której coś zmienia, różnica przekracza granicę."""
    from netdbg import paths
    cases, wanted, good = [make_case(n) for n in range(first, last)], {}, True
    print(f"Sieci {first}-{last - 1}. Dobry kod daje najwyżej {LIMIT:.0e}. Najmniejsza i największa różnica względna po sieciach, w których błąd coś zmienia:")
    for name, method, right, wrong, applies in MISTAKES:
        module, found = broken((right, wrong)), []
        for c in cases:
            if applies and not applies(c):
                continue
            groups = custom(c, method)
            if (c.seed, method) not in wanted:
                wanted[c.seed, method] = reference(c, method, groups)
                clean = max(v for v, _ in differences(debugger(paths, c, method, groups), wanted[c.seed, method]).values())
                if clean > LIMIT:
                    good = False
                    print(f"  BŁĄD: dobry kod różni się od wzorca o {clean:.1e} (sieć {c.seed}, {method})")
            kinds = differences(debugger(module, c, method, groups), wanted[c.seed, method])
            # Własne kontrole debuggera się nie liczą: błąd ma wykryć porównanie.
            kinds = {k: v for k, (v, _) in kinds.items() if k != "kontrola debuggera"}
            value = max(kinds.values())
            # Liczba zamiast dokładnego zera i inny opis dają nieskończoność, a tu ma być widać rozmiar różnicy.
            size = max((v for v in kinds.values() if LIMIT < v < np.inf), default=value)
            found.append((value, size, sum(v > LIMIT for v in kinds.values())))
        if not found:
            good = False
            print(f"  NIESPRAWDZONY, brak sieci, w której ten błąd coś zmienia: {name}")
            continue
        caught = sum(v > LIMIT for v, *_ in found)
        good &= caught == len(found)
        print(f"  {'wykryty' if caught == len(found) else 'NIEWYKRYTY'}  {caught:2}/{len(found):<2}  od {min(x[1] for x in found):.1e} do {max(x[1] for x in found):.1e}, "
              f"rodzajów wyników z różnicą od {min(x[2] for x in found)} do {max(x[2] for x in found)}  {name}", flush=True)
    return good


def same_bits(a, b):
    return a.keys() == b.keys() and all(a[k] == b[k] if a[k] is None or isinstance(a[k], (str, tuple, list)) else
                                        b[k] is not None and np.asarray(a[k]).tobytes() == np.asarray(b[k]).tobytes() for k in a)


def lost_zeros(got, want):
    """Ile wyników jest samymi zerami w want i ile z nich przestało nimi być w got."""
    zero = [k for k, v in want.items() if not (v is None or isinstance(v, (str, tuple, list))) and not np.any(v)]
    return len(zero), sum(got.get(k) is None or bool(np.any(got[k])) for k in zero)


def padding(first=0, last=5, work=None):
    from netdbg import paths
    noise = "np.random.default_rng(1).normal(0, 1e3, {})"
    junk = broken(("np.zeros((*real.shape, self.cfg.width)), np.zeros_like(new)", noise.format("(*real.shape, self.cfg.width)") + ", " + noise.format("new.shape")),
                  ('elif job.method == "dawca":', 'elif job.method == "dawca":\n            out[:] = ' + noise.format("out.shape")))
    small = broken(("SIZE = 32_000_000", "SIZE = 1"))   # run liczy wtedy każdy tekst w osobnym bloku.
    alone, turned, exact, bits, blocks, longer, count, zeros = 0.0, 0.0, 0, True, 0.0, 0.0, 0, np.zeros(2, int)
    cases = [make_case(seed) for seed in range(first, last)]
    for c in cases:
        rng = np.random.default_rng(c.seed)
        for method in METHODS:
            groups = custom(c, method)
            both = debugger(paths, c, method, groups, c.kept)
            one = {k: v for n in c.kept for k, v in debugger(paths, c, method, groups, [n]).items()}
            alone = max(alone, max(v for v, _ in differences(both, one).values()))
            exact += sum(np.asarray(both[k]).tobytes() == np.asarray(one[k]).tobytes() for k in both if not isinstance(both[k], (str, tuple, list)))
            count += sum(not isinstance(v, (str, tuple, list)) for v in both.values())
            other = debugger(paths, c, method, groups, rng.permutation(c.kept).tolist())
            turned = max(turned, max(v for v, _ in differences(other, both).values()))
            bits &= same_bits(both, debugger(junk, c, method, groups, c.kept))
            blocks = max(blocks, max(v for v, _ in differences(both, debugger(small, c, method, groups, c.kept)).values()))
            more = SimpleNamespace(**vars(c))   # Dodatkowy tekst z 45 słowami: o wiele więcej dopełnienia w pozostałych.
            more.rows, more.donors = ([*x, rng.integers(c.cfg.vocab, size=45).tolist()] for x in (c.rows, c.donors))
            more.families = [*c.families, None]
            wide = {k: v for k, v in debugger(paths, more, method, groups, [*c.kept, len(c.rows)]).items() if k[1] != len(c.rows)}
            longer = max(longer, max(v for v, _ in differences(both, wide).values()))
            zeros += lost_zeros(both, one)
            zeros += lost_zeros(wide, one)
    print(f"Sieci {first}-{last - 1}, cztery sposoby, tablic i miar: {count}.")
    print(f"  razem a każdy tekst osobno (bez dopełnienia): {alone:.1e}, tablic i miar z tymi samymi bitami: {exact} z {count}")
    print(f"  te same teksty w innej kolejności: {turned:.1e}")
    print(f"  run w jednym bloku a każdy tekst w osobnym bloku: {blocks:.1e}")
    print(f"  dodatkowy tekst z 45 słowami: {longer:.1e}")
    print(f"  losowe liczby rzędu 1000 w miejscach dopełnienia: {'te same bity' if bits else 'INNE BITY'}")
    print(f"  tablice i miary z samych zer bez dopełnienia: {zeros[0]}, z dopełnieniem nie są zerem: {zeros[1]}")
    return bits and not zeros[1] and max(alone, turned, blocks, longer) <= LIMIT and (first > 0 or planted_zeros(work))


def planted_zeros(work):
    """Zera z sieci.py zostają dokładne, gdy tekst stoi między dłuższymi i gdy jest na każdym miejscu w bloku."""
    import sieci
    from netdbg import paths
    folder, good = work / "sieci", True
    if not folder.exists():
        sieci.export(folder)
    for name, info, w in read_networks(folder):
        c, total, far = known_case(name, info, w), np.zeros(2, int), 0.0
        one, rng = debugger(paths, c, "zero", c.groups), np.random.default_rng(3)
        for others in ((5, 9), (13,), (4, 4, 4, 30), (3, 7, 45)):
            for place in range(len(others) + 1):
                more = SimpleNamespace(**vars(c))
                more.rows = [c.rows[0], *(rng.integers(c.cfg.vocab, size=n).tolist() for n in others)]
                more.families = [name] * len(more.rows)
                order = [*range(1, place + 1), 0, *range(place + 1, len(more.rows))]
                got = {k: v for k, v in debugger(paths, more, "zero", c.groups, order).items() if k[1] in (0, None)}
                total += lost_zeros(got, one)
                far = max(far, max(v for v, _ in differences(got, one).values()))
        good &= not total[1] and far <= LIMIT
        print(f"  {name}: zer bez dopełnienia {total[0]}, z dopełnieniem nie są zerem: {total[1]}, największa różnica {far:.1e}")
    return good


def edges():
    """Przypadki, w których wynik ma być dokładnym zerem, a kierunek brakiem (None). Tu granicą jest równość."""
    from netdbg import paths
    good = True

    def zeros(got, want, chosen):
        """Ile zer i braków się zgadza i ile nie."""
        keys = [k for k in want if chosen(k)]
        wrong = [k for k in keys if k[0] == "miary: cos" and not got[k] is want[k] is None or k[0] != "miary: cos" and (np.any(got[k]) or np.any(want[k]))]
        return len(keys), wrong
    total, bad = 0, []
    for seed in range(18):   # Dawca taki sam jak tekst: żadnej zmiany.
        c = make_case(seed)
        c.donors = c.rows
        kinds = ("składniki", "zmiany grup", "kanały", "kanały: reszta", "maski: D")
        n, wrong = zeros(debugger(paths, c, "dawca", None), reference(c, "dawca", None), lambda k: k[0] in kinds or k[0].startswith(("miary", "interakcje")))
        total, bad = total + n, bad + [(seed, k) for k in wrong]
    print(f"Dawca równy tekstowi: {total} zmian, miar i interakcji, niezgodnych z dokładnym zerem albo None: {len(bad)}", *bad[:3])
    good &= not bad
    total, bad, worst, cases = 0, [], 0.0, 0
    for seed in range(18):   # Głowica z zapisem O równym zeru, a reszta sieci się zmienia.
        c = make_case(seed)
        l, n = c.t - 1, c.cfg.head
        h = 0 if l > c.s else c.heads[0]
        c.model.layers[l].o[:, h * n:(h + 1) * n] = 0   # Te same tablice ma słownik wag wzorca.
        dead, rest = f"L{l}.H{h}", [p for g in c.groups.values() for p in g if p != f"L{l}.H{h}"]
        groups = {"początek": rest[:len(rest) // 2], "martwa": [dead], "koniec": rest[len(rest) // 2:]}
        groups = {name: g for name, g in groups.items() if g}
        if l > c.s:
            c.channels = list(dict.fromkeys([dead, *c.channels]))
        got, want = debugger(paths, c, "stala", groups), reference(c, "stala", groups)

        def silent(k):
            """Wszystko, co zależy tylko od martwej głowicy. Gdy jest źródłem, także maska 1 i każda interakcja z nią."""
            if k[0].startswith("miary"):
                return "martwa" in k[2] and "E" not in k[2] or k[2][0] == dead
            return l == c.s and (k[0] == "maski: D" and k[2][0] == 1 or k[0].startswith("interakcje") and dead in k[2][0])
        k, wrong = zeros(got, want, silent)
        total, bad, cases = total + k, bad + [(seed, x) for x in wrong], cases + 1
        worst = max(worst, max(v for v, _ in differences(got, want).values()))
    print(f"Martwa głowica w osobnej grupie, w kanale i wśród źródeł, sieci: {cases}, miar: {total}, niezgodnych z dokładnym zerem albo None: {len(bad)}", *bad[:3])
    print(f"  Wszystkie tablice i miary tych sieci: największa różnica względna {worst:.1e}")
    good &= not bad and worst <= LIMIT
    minus = broken(("        views = self._look(job, states, ka, va)", """        for g in range(G):
            states[:, 2 ** G - 1 - (1 << g)] = b - changes[:, g]
        views = self._look(job, states, ka, va)"""))
    clean, caught = 0.0, []
    for seed in range(6):   # Ogromna zmiana źródeł: odjęcie jej od stanu B gubi cyfry reszty. Widok „bez M” ma być sumą (SPEC-1.1, A.3).
        c = make_case(seed)
        c.constants = {h: 1e9 * v for h, v in c.constants.items()}
        groups = {"źródła": [f"L{c.s}.H{h}" for h in c.heads], "reszta": [p for g in c.groups.values() for p in g if p not in {f"L{c.s}.H{h}" for h in c.heads}]}
        want = reference(c, "stala", groups)
        # Same tablice. Miara N grupy „reszta” jest tu kwadratem różnicy rzędu 1e-10 dwóch zapisów rzędu 1, więc ma tylko kilka pewnych cyfr.
        clean = max(clean, max(v for k, (v, _) in differences(debugger(paths, c, "stala", groups), want).items() if not k.startswith(("miary", "interakcje", "maski: D"))))
        caught.append(differences(debugger(minus, c, "stala", groups), want)["widoki: q0"][0])
    good &= clean <= LIMIT < min(caught)
    print(f"Zmiana źródeł rzędu 1e9, sieci: 6. Największa różnica względna tablic {clean:.1e}. Widok „bez M” liczony przez odejmowanie od B daje w Q co najmniej {min(caught):.1e}")
    c, refused = make_case(0), 0
    for fit in ([[1, 2], [3]], [[1]], []):   # Brak danych dla potrzebnej średniej.
        c.fit = fit
        for program in (lambda: debugger(paths, c, "srednia", None), lambda: reference(c, "srednia", None)):
            try:
                program()
            except ValueError:
                refused += 1
    good &= refused == 6
    print(f"Średnia bez potrzebnych danych: odmów {refused} z 6. Teksty z 1 i 2 słowami są w każdej sieci części „sieci”: oba programy je odrzucają.")
    return good


def old_package(debugger_folder, folder):
    """Wyjmij netdbg z commita OLD do osobnego katalogu i wczytaj pod inną nazwą."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=debugger_folder, capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    target = Path(folder) / "netdbg"
    target.mkdir(parents=True, exist_ok=True)
    for path in git("ls-tree", "--name-only", "--full-name", OLD, "netdbg/").decode().split():
        if path.endswith(".py"):
            (target / Path(path).name).write_bytes(git("show", f"{OLD}:{path}"))
    if "drogi sygnalu 1.1" in (target / "paths.py").read_text("utf-8"):
        raise AssertionError("Stary katalog zawiera wersję 1.1, więc nie jest stary.")
    spec = importlib.util.spec_from_file_location("netdbg_stare", target / "__init__.py", submodule_search_locations=[str(target)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["netdbg_stare"] = module
    spec.loader.exec_module(module)


TEXT, OTHER = "sad lis dom las lis", "ser rower most kot ryba"
EDITS = [["L0.H1=off"], ["L1.R3=2", "L2.MLP*0.3"], ["L0.H0[2]->L1.K0=off"], ["emb->L1.Q2=off", "L0.MLP->L2.V1=off"], ["L0.H2->L0.MLP=off"], ["L1.MLP->L2.N4=off"],
         ["L1.H0*0.5", "L2.N5=3"], ["L2=off"], ["L2.N3->out=off", "L0.H0->L1.H0=off"], ["L2.H1[3:1]=off"], ["L1.H1~takie_samo", "L0.H0->L1.H1=off"]]
DONOR_EDITS = [["L1.H0<-" + OTHER], ["L1<-" + OTHER, "L2.H1[3:1]=off"], ["L1.MLP[2]<-" + OTHER, "L0.H0->out=off"],
               ["L0.H0->L1.Q0<-" + OTHER], ["L0.H2->L1.V1<-" + OTHER, "L1.R3=2"], ["L0.H1->L2.H1<-" + OTHER, "L0.MLP->L2.K0=off"]]


def results(package, nudge=False):
    """Wyniki Runner, Batch, Causes, ab i Session jako {nazwa: bajty}. Bez czasu i sumy kodu."""
    runner, batch, causes, ab, session, synthetic, model = (importlib.import_module(f"{package}.{x}") for x in ("runner", "batch", "causes", "ab", "session", "synthetic", "model"))
    out, count = {}, 0

    def add(name, *arrays):
        nonlocal count
        arrays = [np.asarray(a) for a in arrays]
        out[name] = b"".join(str((a.dtype, a.shape)).encode() + a.tobytes() for a in arrays)
        count += sum(a.size for a in arrays)

    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in ("seconds", "ms", "code")}
        return [strip(v) for v in x] if isinstance(x, (list, tuple)) else x

    def text(name, x):
        add(name, np.frombuffer(json.dumps(strip(x), sort_keys=True).encode(), np.uint8))
    models = [("mała", synthetic.planted()), ("losowa", synthetic.control(3))]
    for seed in range(0, 18, 3):
        w, cfg = W.random_network(seed, groups=seed // 3 % 3 + 1)
        models.append((f"wzorzec {seed}", model.Model(model.Config(**asdict(cfg)), w, None, "losowa")))
    for name, m in models:
        if nudge:   # Kontrola czułości: zapis uwagi jednej warstwy o 0,01% większy.
            m.layers[1].o = m.layers[1].o * np.float32(1.0001)
        rng, R, B = np.random.default_rng(11), runner.Runner(m), batch.Batch(m)
        words = m.tokenizer is not None
        rows = [m.encode(TEXT)] if words else []
        rows += [rng.integers(m.cfg.vocab, size=n).tolist() for n in (3, 5, 11, 20)]
        for n, row in enumerate(rows):
            base = R.run(row)
            for e, edit in enumerate([[], *([x for x in EDITS + DONOR_EDITS] if words and len(row) == 5 else [EDITS[0], EDITS[6]] if words else [["L0.H1=off"], ["L1.R3=2", "L1.MLP*0.3", "L0.H0->L2.H1=off"]])]):
                for start in (None, base):
                    t = R.run(row, edit, base=start)
                    add(f"{name}: Runner {n}.{e}.{start is not None}", *(a for k in ("resid", "mid", "s1", "s2", "attn", "q", "v", "z", "gate", "act") for a in getattr(t, k)), t.logits, t.sf)
        ids, _ = causes.pad(rows)
        clean = B.clean(ids)
        add(f"{name}: Batch bez zmian", *clean.resid, *clean.mid, *clean.z, *clean.mlp, clean.last)
        offs = [{model.Piece("H", 0, 1): None}, {model.Piece("MLP", 1): None, model.Piece("H", 1, 0): None}, {model.Piece("H", 2, 1): clean.z[2][:, 1].mean(0), model.Piece("MLP", 2): clean.mlp[2].mean(0)}]
        for n, off in enumerate(offs):
            x = B.run(clean, off)
            add(f"{name}: Batch {n}", x, B.loss(x, (np.arange(len(rows)), [len(r) - 2 for r in rows], [r[-1] for r in rows])))
        m.word = m.word if words else str   # Sieć bez tokenizera: pokaż numer.
        for measure in ("odpowiedz", "nastepne"):
            text(f"{name}: Causes zero {measure}", causes.Causes(m).run(rows, measure=measure, sets=[["L0.H0", "L1.MLP"]], fixed=["L2.H1"]))
        if words:
            text(f"{name}: Causes srednia", causes.Causes(m).run(rows, method="srednia"))
            text(f"{name}: Causes ciagi", causes.Causes(m).run(causes.repeated(m, 3, 3).tolist(), kind="ciagi", method="srednia"))
            ids, s = rows[0], session.Session(m)
            for n, edit in enumerate(EDITS + DONOR_EDITS):
                text(f"{name}: ab {n}", ab.compare(ab.Side(m, [ids], [TEXT]), ab.Side(m, [ids], [TEXT], edit), where="wszystkie"))
            for n, x in enumerate((s.run(TEXT), s.run(TEXT, edits=DONOR_EDITS[1]), s.compare(ids, EDITS[3]), s.trail(ids, path=[("L1.H0", 4)]))):
                text(f"{name}: Session {n}", x)
    return out, count


def bits(debugger_folder, old_folder):
    old_package(debugger_folder, old_folder)
    (old, count), (new, _), (moved, _) = results("netdbg_stare"), results("netdbg"), results("netdbg", nudge=True)
    wrong = [k for k in old.keys() | new.keys() if old.get(k) != new.get(k)]
    table = {}
    for k in old:
        kind = k.split(": ")[1].split()[0]
        a, b, c = table.get(kind, (0, 0, 0))
        table[kind] = a + 1, b + (k not in wrong), c + (moved[k] != old[k])
    print(f"Commit {OLD} a obecny kod, 8 sieci (2 z synthetic.py, 6 losowych), liczb: {count}.")
    for kind, (every, same, other) in table.items():
        print(f"  {kind}: wyników {every}, te same bity {same}. Kontrola: po zmianie wag O warstwy 1 o 0,01% inne bity ma {other}.")
    for k in wrong:
        print("  RÓŻNICA:", k)
    return not wrong and all(other for *_, other in table.values())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("czesc", choices=("sieci", "znane", "bledy", "dopelnienie", "brzegi", "bity"))
    p.add_argument("zakres", nargs="*", type=int, help="pierwszy numer sieci i numer za ostatnim")
    p.add_argument("--debugger", default=SCRATCH / "obwod/research/debugger", type=Path)
    p.add_argument("--praca", default=SCRATCH / "porownaj11", type=Path)
    p.add_argument("--codex", default="E:/AIM/results/aim-start-2753/H/obwod-15-17-etap0", type=Path)
    a = p.parse_args()
    if len(a.zakres) not in (0, 2) or a.zakres and a.czesc in ("znane", "brzegi", "bity"):
        p.error("Zakres to dwie liczby, tylko dla części sieci, bledy i dopelnienie.")
    if a.zakres and a.zakres[0] >= a.zakres[1]:
        p.error("Zakres jest pusty.")
    sys.path.insert(0, str(a.debugger))
    started = time.time()
    good = {"sieci": lambda: networks(*a.zakres or (0, 9)), "znane": lambda: known(a.praca, a.codex), "bledy": lambda: mistakes(*a.zakres),
            "dopelnienie": lambda: padding(*a.zakres or (0, 5), a.praca), "brzegi": edges, "bity": lambda: bits(a.debugger, a.praca / "stare")}[a.czesc]()
    print(f"Wynik: {'wszystko się zgadza' if good else 'SĄ BŁĘDY'}. Czas: {time.time() - started:.0f} s.")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
