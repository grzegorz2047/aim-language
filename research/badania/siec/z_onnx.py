"""Sam pisze program w języku szkicu z pliku ONNX. Nadal poza AIM: uruchamia go siec.py z tego folderu.

    python z_onnx.py MODEL.onnx KATALOG [--nazwa NAZWA] [--wynik WYJSCIE] [--wejscie NAZWA=ROLA]

Powstają: NAZWA.aim (kod), NAZWA.safetensors (wagi) i NAZWA.zgodnosc.json (co i jak porównano).
Role wejść: tokens, float, ones, zeros, positions, empty_past, false. Zwykle wynikają z nazw.
Kod zostaje tylko wtedy, gdy daje te same wyniki co oryginał. W przeciwnym razie jest odmowa z powodem.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as TP, helper as h, numpy_helper as nh

import siec
from graf_onnx import Graf, Nie, atr, sesja
from przenies import zapisz
from tlumacz import Tlumacz
from uklad_kodu import Kod, liczba

TOL = 2e-4                                              # dopuszczalna różnica względem największej liczby wyniku
KOL = 2e-3                                              # to samo dla każdej kolumny osobno, względem rozrzutu jej wartości
DUZE = 300_000_000                                      # od tylu bajtów wag wolniejszy silnik sprawdzamy krócej


def rozbiez(y, w):
    """Największa różnica, ta sama różnica w każdej kolumnie osobno i skala kolumn. Inny układ NaN i nieskończoności to różnica nieskończona."""
    y, w = np.asarray(y, np.float64), np.asarray(w, np.float64)
    a, b = np.isfinite(y), np.isfinite(w)
    inne = (np.isnan(y) != np.isnan(w)) | (np.isposinf(y) != np.isposinf(w)) | (np.isneginf(y) != np.isneginf(w))
    with np.errstate(invalid="ignore"): d = np.where(a & b, np.abs(y - w), 0.0)
    d[inne] = math.inf
    k = w.shape[-1] if w.ndim else 1
    return float(d.max(initial=0)), d.reshape(-1, k).max(0), np.where(b, np.abs(w), 0).reshape(-1, k).max(0)


class Zakres:
    """Najmniejsza i największa wartość każdej kolumny oryginału w próbach. Miarą kolumny jest jej rozrzut, a nie wielkość:
    program oddający stale 1000 zamiast ocen 999,9-1000,1 ma być zły."""
    def __init__(self): self.a, self.b, self.skala = None, None, 0.0

    def dodaj(self, w):
        w = np.asarray(w, np.float64); w = w.reshape(-1, w.shape[-1] if w.ndim else 1); d = np.isfinite(w)
        a, b = np.where(d, w, math.inf).min(0), np.where(d, w, -math.inf).max(0)
        self.a, self.b = (a, b) if self.a is None else (np.minimum(self.a, a), np.maximum(self.b, b))
        self.skala = max(self.skala, float(np.abs(w[d]).max(initial=0)))

    def rozrzut(self): return np.maximum(self.b - self.a, 0.0)

    def granica(self, inny=None):
        """Dopuszczalna różnica w każdej kolumnie. Inne kolumny mogą ją tylko zaostrzyć, nigdy rozluźnić.
        inny: zakres ze zwykłych prób, gdy ta grupa ma ich za mało, żeby pokazać rozrzut."""
        r = self.rozrzut() if inny is None else np.maximum(self.rozrzut(), inny.rozrzut())
        return np.minimum(KOL * r, TOL * self.skala)


def zla_kolumna(d, granica):
    """Numer kolumny, w której różnica najbardziej przekracza granicę, albo None."""
    zle = d > granica
    return int(np.argmax(np.where(zle, d, -1.0))) if zle.any() else None


# ---------------------------------------------------------------- wzorzec: oryginał bez zaokrągleń
def wzorzec(tl):
    """Graf oryginału, w którym liczby 8- i 16-bitowe w trakcie liczenia są zastąpione 32-bitowymi.

    Zmiany są miejscowe, węzeł po węźle, i nie korzystają z rozpoznania zrobionego przez tłumacza."""
    g, wezly = tl.gr.na32()
    w = []
    ile = [0]

    def nowa(x):
        ile[0] += 1
        t = nh.from_array(np.asarray(x), f"wzorzec/{ile[0]}")
        g.ini[t.name] = t
        return t.name
    for c, s, baza, d in tl.katy:                       # tablica kątów z dokładnych sinusów
        if c not in tl.gr.ini or tl.gr.ini[c].data_type != TP.FLOAT16: continue
        kat = np.arange(tl.gr.ini[c].dims[0])[:, None] * baza ** (-np.arange(0, d, 2) / d)
        wezly = [n for n in wezly if n.output[0] not in (c, s)]
        for n, f in ((c, np.cos), (s, np.sin)): g.ini[n] = nh.from_array(f(kat).astype(np.float32), n)
    z_kwant = {o for n in wezly if n.op_type == "QuantizeLinear" and tl.zal[n.output[0]] == 2 for o in n.output}
    for n in wezly:
        o = n.output[0]
        if n.op_type == "MatMulNBits":
            z = [a for a in n.attribute if a.name != "accuracy_level"]
            del n.attribute[:]
            n.attribute.extend(z + [h.make_attribute("accuracy_level", 1)])
        if n.op_type == "DynamicQuantizeLinear" and tl.zal[o] == 2:
            w += [h.make_node("Identity", [n.input[0]], [o]), h.make_node("Identity", [nowa(np.float32(1))], [n.output[1]]),
                  h.make_node("Identity", [nowa(np.float32(0))], [n.output[2]])]
        elif n.op_type == "MatMulInteger" and tl.zal[o] == 2:
            lewy, prawy = n.input[0], n.input[1]
            if tl.zal[prawy] == 0:
                w.append(h.make_node("Cast", [prawy], [o + "/w"], to=TP.FLOAT)); prawy = o + "/w"
                if len(n.input) > 3 and n.input[3]:
                    w += [h.make_node("Cast", [n.input[3]], [o + "/z"], to=TP.FLOAT), h.make_node("Sub", [prawy, o + "/z"], [o + "/r"])]
                    prawy = o + "/r"
            w.append(h.make_node("MatMul", [lewy, prawy], [o]))
        elif o in z_kwant:                              # bez zaokrąglenia, ale z przycięciem do zakresu
            s, zero = float(np.asarray(tl.tab(n.input[1])).reshape(-1)[0]), np.asarray(tl.tab(n.input[2])) if len(n.input) > 2 and n.input[2] else np.zeros(1, np.uint8)
            i, zero = np.iinfo(zero.dtype), float(zero.reshape(-1)[0])
            w += [h.make_node("Max", [n.input[0], nowa(np.float32((i.min - zero) * s))], [o + "/d"]), h.make_node("Min", [o + "/d", nowa(np.float32((i.max - zero) * s))], [o])]
        elif n.op_type == "DequantizeLinear" and n.input[0] in z_kwant: w.append(h.make_node("Identity", [n.input[0]], [o]))
        else: w.append(n)
    inne = g.f16 or any(a.SerializeToString() != b.SerializeToString() for a, b in zip(w, tl.gr.m.graph.node)) or len(w) != len(tl.gr.m.graph.node)
    return g, w, inne


class Liczy:
    """Jedna sesja wzorca dla wielu wejść."""
    def __init__(self, g, wezly=None):
        self.g, self.s = g, sesja(g.model([g.wyjscie], wezly), g.folder)
        self.we = [i.name for i in self.s.get_inputs()]
        self.typ = {n: h.tensor_dtype_to_np_dtype(t) for n, t in g.typ.items()}

    def __call__(self, we):
        try: return self.s.run(None, {n: we[n].astype(self.typ[n]) for n in self.we})[0]
        except Exception as e: raise Nie(f"oryginał nie liczy się na wejściu próbnym: {str(e).splitlines()[0][:200]}")


class Plik:
    """Nietknięty plik ONNX. Tylko on rozstrzyga, czy kod jest zgodny."""
    def __init__(self, g, jak_zwykle=False):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.log_severity_level, o.enable_mem_pattern = 4, False
        if not jak_zwykle: o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        try: self.s = ort.InferenceSession(str(g.sciezka), o, providers=["CPUExecutionProvider"])
        except Exception as e: raise Nie(f"ONNX Runtime nie otwiera pliku: {str(e).splitlines()[0][:200]}")
        self.we, self.wy = [i.name for i in self.s.get_inputs()], g.wyjscie

    def __call__(self, we):
        try: return self.s.run([self.wy], {n: we[n] for n in self.we})[0]
        except Exception as e: raise Nie(f"oryginał nie liczy się na wejściu próbnym: {str(e).splitlines()[0][:200]}")


# ---------------------------------------------------------------- próby
def zestawy(tl, trudne):
    """Wejścia do porównania: (rodzaj próby, długości, dane)."""
    g, los = tl.gr, np.random.default_rng(20261228)
    for d in tl.dlb + tl.dlugie: yield "zwykła", d, g.dane(d, los)
    maly = sum(math.prod(t.dims) for t in g.ini.values()) < 3_000_000
    if tl.dl and maly:                                  # mały model: każda długość do 64
        for n in range(1, min(tl.maks, 64) + 1):
            d = {x: n if i == 0 else int(los.integers(1, min(tl.maks, 64) + 1)) for i, x in enumerate(tl.dl)}
            yield "zwykła", d, g.dane(d, los)
    baza = tl.dlb[0]
    for _ in range(4): yield "zwykła", baza, g.dane(baza, los)
    for n in g.glowne:
        we = g.dane(baza, los)
        if g.role[n] == "tokens":
            zakazane = g.zakazane.get(n, ())
            for i in (0, g.ile_slow(n) - 1):
                if i not in zakazane: yield "zwykła", baza, {**we, n: np.full_like(we[n], i)}
            ile = we[n].size
            l = [i for i in trudne.get(n, ()) if i not in zakazane]
            for k in range(0, len(l), ile): yield "trudne słowa", baza, {**we, n: np.resize(np.array(l[k:k + ile]), we[n].shape).astype(we[n].dtype)}
            if maly and g.ile_slow(n) <= 60_000:        # mały model: każde słowo ze słownika
                d = {x: min(tl.maks, 128) for x in tl.dl}
                we = g.dane(d, los)
                l = np.setdiff1d(los.permutation(g.ile_slow(n)), list(zakazane), assume_unique=True)
                for k in range(0, len(l), we[n].size): yield "cały słownik", d, {**we, n: np.resize(l[k:k + we[n].size], we[n].shape).astype(we[n].dtype)}
        else:
            for r, x in (("zwykła", np.zeros_like(we[n])), ("razy 10", we[n] * 10), ("zwykła", we[n] * .01)): yield r, baza, {**we, n: x}


def trudne_slowa(tl, kod, prog):
    """Słowa o najmniejszych i największych liczbach w tablicy słów. Losowanie prawie nigdy na nie nie trafia."""
    w, plik = {}, {k: n for n, k in kod.pliki.items()}
    for e, wejscie in tl.tablice_slow:
        if e.op != "stala" or e.k[0] not in plik: continue
        t = prog.plik.tablica(plik[e.k[0]])
        if t.ndim != 2: continue
        if t.shape[0] != e.ks[0][0]: t = t.T
        d = np.concatenate([np.abs(t[i:i + 4096]).max(1) for i in range(0, len(t), 4096)])
        por = np.argsort(d, kind="stable")
        w[wejscie] = list(dict.fromkeys(w.get(wejscie, []) + [int(x) for x in np.concatenate([por[:7], por[-7:]])]))
    return w


def kazda_dlugosc(tl):
    """Liczby, które w próbach były stałe, a mogą zależeć od długości, sprawdzamy dla każdej długości do największej próbowanej."""
    nazwy = list({tl.skroty[n]: n for n in tl.liczby_z_dlugosci if n in tl.gr.skad}.values())
    if not tl.dl or not nazwy: return
    g, los = tl.g32, np.random.default_rng(3)
    s = sesja(g.model(nazwy, tl.w32), g.folder)
    we = [i.name for i in s.get_inputs()]
    for n in range(1, tl.maks + 1):
        d = g.dane({x: n for x in tl.dl}, los)
        try: r = s.run(None, {i: d[i] for i in we})
        except Exception: continue                      # oryginał nie przyjmuje tej długości
        for x, o in zip(r, nazwy):
            v = tl.liczby_z_dlugosci[o]
            if x.size and (np.size(v) not in (1, x.size) or (x.reshape(-1) != np.reshape(v, -1)).any()): raise Nie(f"wartość {o} zmienia się przy długości {n}, a kod ma ją stałą")


def osobne_przyklady(tl, wzor):
    """Założenie „jeden przykład naraz” jest uczciwe tylko wtedy, gdy przykłady w paczce na siebie nie wpływają."""
    g, los = tl.gr, np.random.default_rng(5)
    if not g.wsad: return
    a, b = (g.dane(tl.dlb[0], los) for _ in (0, 1))
    we = {}
    for n in a:
        os = next((k for k, d in enumerate(g.wym[n]) if d == g.wsad or k == 0 and isinstance(d, str) and g.role[n] not in ("tokens", "float")), None)
        we[n] = a[n] if os is None or a[n].ndim == 0 else np.concatenate([a[n], b[n]], os)
    ra, rb = wzor(a), wzor(b)
    try: r = wzor(we)
    except Nie: return                                  # oryginał przyjmuje tylko jeden przykład
    paczka = "batch" in g.wsad.lower()
    if paczka and r.shape != (2,) + ra.shape[1:]: g.zalozenia.append("Kilku przykładów naraz oryginał nie liczy osobno. Kod odpowiada jednemu."); return
    if r.shape != (2,) + ra.shape[1:] or ra.shape[:1] != (1,): raise Nie(f"pierwszy wymiar wejścia ({g.wsad}) nie jest numerem przykładu, bo wynik nie ma osobnej części dla każdego")
    dop = 1e-3 * max(float(np.abs(ra).max()), float(np.abs(rb).max()), 1e-6)
    if np.abs(r[:1] - ra).max() > dop or np.abs(r[1:] - rb).max() > dop:
        if paczka: g.zalozenia.append("Kilka przykładów podanych naraz oryginał miesza ze sobą. Kod liczy tak, jak oryginał dla jednego."); return
        raise Nie(f"pierwszy wymiar wejścia ({g.wsad}) nie jest numerem przykładu, bo jego wiersze wpływają na siebie")


def dla_szkicu(tl, kod, we):
    return [np.asarray(we[n]).reshape([x for x in np.shape(we[n])][max(0, np.ndim(we[n]) - len(tl.wejscia[n].ks)):]) for n in kod.wejscia_net]


def porownaj(tl, kod, prog, wzor, orig, bajtow):
    """Oba silniki szkicu przeciw wzorcowi, a wzorzec przeciw samemu plikowi."""
    ort, wiersze, wyniki = prog.sesja(), [], []
    skale, ile_num, zgod, zakresy, bledy = {}, 0, [0, 0, 0.0], {}, []
    for rodzaj, d, we in zestawy(tl, trudne_slowa(tl, kod, prog)):
        r = wzor(we).astype(np.float64)
        dobre = np.isfinite(r)
        if not dobre.all() and rodzaj in ("zwykła", "razy 10"): raise Nie(f"oryginał daje nieskończone liczby przy długości {d}")
        if rodzaj == "zwykła" and d == tl.dlb[0]: wyniki.append(r)
        dane = dla_szkicu(tl, kod, we)
        w = dict(rodzaj=rodzaj, dlugosc=d)
        gr = "razy 10" if rodzaj == "razy 10" else "zwykła"      # duże wejścia mają własną miarę, żeby nie rozluźniały pozostałych
        if dobre.any(): skale[gr] = max(skale.get(gr, 0.0), float(np.abs(r[dobre]).max()))
        zakresy.setdefault(gr, Zakres()).dodaj(r)
        silniki = [("onnx", ort)]
        if rodzaj != "cały słownik" and (bajtow < DUZE or ile_num < 2 and sum(d.values()) < 20): silniki.append(("numpy", prog.licz)); ile_num += 1
        for n, f in silniki:
            y = np.asarray(f(*dane), np.float64)
            if y.size != r.size or [k for k in y.shape if k != 1] != [k for k in r.shape if k != 1]: raise Nie(f"kod daje rozmiar {list(y.shape)}, a oryginał {list(r.shape)}")
            w[n], dk, _ = rozbiez(y.reshape(r.shape), r)
            bledy.append((gr, dk, w, we, f))
        if orig is not None and len(wiersze) < 6:
            o = orig(we).astype(np.float64)
            zgod[2] = max(zgod[2], float(np.abs(o - r).max()))
            if r.shape[-1] > 1: zgod[0] += int((o.argmax(-1) == r.argmax(-1)).sum()); zgod[1] += math.prod(r.shape[:-1])
        wiersze.append(w)
    if all((np.abs(r - wyniki[0]) <= 1e-7 * np.abs(wyniki[0]).max()).all() for r in wyniki): raise Nie("oryginał daje ten sam wynik dla każdych danych, więc porównanie niczego by nie sprawdziło. Możliwe, że wejście ma inną rolę niż przyjęta, zobacz --wejscie")
    for w in wiersze:
        skala = skale["razy 10" if w["rodzaj"] == "razy 10" else "zwykła"]
        zle = max(w.get("onnx", 0), w.get("numpy", 0))
        if not zle <= TOL * max(skala, 1e-6):
            raise Nie(f"kod nie daje tych samych wyników co oryginał: różnica {zle:.3g} przy długości {w['dlugosc']}, próba: {w['rodzaj']} (największa liczba wyniku {skala:.3g})")
    granice, rozjemca = {k: v.granica(zakresy["zwykła"]) for k, v in zakresy.items()}, None
    for gr, dk, w, we, f in bledy:                      # mała kolumna obok dużej może mieć sam szum, więc rozstrzyga rozjemca
        k = zla_kolumna(dk, granice[gr])
        if k is None: continue
        opis = f"w kolumnie {k} wyniku różnica {dk[k]:.3g}, a dopuszczalna {granice[gr][k]:.3g}, próba: {w['rodzaj']}, długość {w['dlugosc']}"
        if rozjemca is None:
            from rozjemca import Rozjemca
            try: rozjemca = Rozjemca(*wzorzec(tl)[:2], prog, lambda q: dla_szkicu(tl, kod, q), [x[3] for x in bledy if x[0] == "zwykła"][:3])
            except Nie as e: raise Nie(f"{opis}. Nie da się tego rozstrzygnąć w 64 bitach: {e}")
        if not rozjemca(we, f, granice[gr])[0]: raise Nie(f"kod nie daje tych samych wyników co oryginał: {opis}")
    zw = [w for w in wiersze if w["rodzaj"] != "razy 10"]
    return dict(prob=len(wiersze), najwieksza_liczba_wyniku=skale["zwykła"], najwieksza_roznica_onnx=max(w["onnx"] for w in zw), najwieksza_roznica_numpy=max(w.get("numpy", 0) for w in zw),
                prob_numpy=ile_num, dopuszczalna=TOL * max(skale["zwykła"], 1e-6), kolumn=int(granice["zwykła"].size), kolumn_bez_zmian=int((zakresy["zwykła"].rozrzut() == 0).sum()),
                wobec_pliku=None if orig is None else dict(najwieksza_roznica=zgod[2], ten_sam_najwiekszy=zgod[0], miejsc=zgod[1]), proby=wiersze)


def przedzialy(l):
    """[1, 2, 3, 7] -> 1-3 i 7"""
    w = []
    for x in sorted(set(l)):
        if w and x == w[-1][1] + 1: w[-1][1] = x
        else: w.append([x, x])
    w = [f"{a}-{b}" if a != b else str(a) for a, b in w]
    return ", ".join(w[:-1]) + " i " + w[-1] if len(w) > 1 else w[0]


def bloki_test(tl, kod, wzor):
    """Przykłady z oryginału zapisane w kodzie. Test umie podać tylko płaską listę liczb."""
    if any(len(tl.wejscia[n].ks) != 1 for n in kod.wejscia_net): return ""
    g, los, l = tl.gr, np.random.default_rng(7), []
    for i, ile in enumerate((3, 6) if tl.dl else (0, 0)):
        d = {n: ile + k for k, n in enumerate(tl.dl)}
        we = g.dane(d, los)
        dane = []
        for n in kod.wejscia_net:
            x = np.asarray(we[n]).reshape(-1)
            if g.role[n] != "tokens": x = np.round(x, 2)
            we[n] = x.reshape(np.shape(we[n])).astype(we[n].dtype)
            dane.append("[" + ", ".join(str(int(v)) if g.role[n] == "tokens" else liczba(v) for v in x) + "]")
        y = np.asarray(wzor(we), np.float64)
        if not np.isfinite(y).all(): raise Nie(f"oryginał daje nieskończone liczby przy długości {d}")
        y = y.reshape([k for j, k in enumerate(y.shape) if k != 1 or any(q != 1 for q in y.shape[:j]) or j == y.ndim - 1])
        ks = [k for k in kod.korzen.ks]
        if len(ks) != y.ndim or len(ks) not in (1, 2): return ""
        wiersz = "" if y.ndim == 1 else f"[{len(y) - 1}]"
        v = y if y.ndim == 1 else y[-1]
        ile_v = min(len(v), 3)
        wyb = f"[0:{ile_v}]" if ile_v < len(v) else ""
        dok = max(float(f"{TOL * max(np.abs(y).max(), 1e-6):.0e}"), 1e-9)
        cyfr = max(0, int(math.ceil(-math.log10(dok))) + 2)
        w = f"    assert siec({', '.join(dane)}){wiersz}"
        l.append(f"{w}{wyb} near [{', '.join(liczba(round(float(q), cyfr)) for q in v[:ile_v])}] within {liczba(dok)}")
    po = " po zmianach" if tl.uwagi else ""
    return f'\n# Przykłady policzone oryginalnym modelem{po + " opisanych na górze" if po else ""}.\ntest "jak oryginał{po}" {{\n' + "\n".join(dict.fromkeys(l)) + "\n}\n"


def skrot(p):
    s = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22): s.update(b)
    return s.hexdigest()


def obce(g):
    """Sumy plików z wagami, które leżą obok pliku ONNX."""
    return {n: skrot(g.folder / n) for n in g.obce}


def zamien(model, katalog, nazwa=None, wynik=None, role=None, mow=print):
    t0 = time.time()
    model, katalog = Path(model), Path(katalog)
    nazwa = nazwa or (model.parent.name if model.stem == "model" else model.stem)
    nazwa = re.sub(r"[^A-Za-z0-9_-]+", "-", nazwa).strip("-") or "siec"
    gotowe = [katalog / (nazwa + k) for k in (".aim", ".safetensors", ".zgodnosc.json")]
    if any(p.exists() for p in gotowe): raise Nie(f"w folderze {katalog} jest już {nazwa}")
    g = Graf(model, role, wynik)
    tl = Tlumacz(g)
    kod = Kod(tl, tl.tlumacz())
    mow(f"Rozpoznane: {len(g.m.graph.node)} węzłów ONNX, {len(kod.kroki)} kroków kodu, {len(kod.pliki)} tablic wag.")
    if max(kod.petle, default=0) > siec.MAKS_KROKOW: raise Nie(f"sieć ma {max(kod.petle)} takich samych warstw, a szkic pozwala na {siec.MAKS_KROKOW}")
    nowy = not katalog.exists()
    katalog.mkdir(parents=True, exist_ok=True)
    robocze = katalog / f".niedokonczone-{nazwa}-{os.getpid()}"      # gotowe nazwy pojawiają się dopiero po sprawdzeniu
    robocze.mkdir()
    pliki, przeniesione = [robocze / p.name for p in gotowe], []
    prog = None
    try:
        spis = {n: (kod.b.stale[k][0], kod.b.stale[k][1]) for n, k in kod.pliki.items()}
        bajtow = zapisz(pliki[1], spis)
        wz, wezly, inne = wzorzec(tl)
        wzor = Liczy(wz, wezly) if inne else Plik(g)    # bez zaokrągleń w pliku porównujemy wprost z nim
        kazda_dlugosc(tl)
        osobne_przyklady(tl, wzor)
        pominiete = [n for n in g.glowne if n not in kod.wejscia_net]
        zmiany = g.zmiany + tl.uwagi + [f"Wejście {n} nie wpływa na wynik, więc go nie ma." for n in pominiete]
        glowa = ["# SZKIC: dzisiejszy AIM tego nie czyta. Uruchamia go siec.py z folderu narzędzia.", f"# Kod napisany automatycznie z pliku {model.name} ({nazwa})."]
        dl = dict(zip(tl.dl, "NML"))
        if dl: glowa.append("# Długość wejścia: " + ", ".join(f"{b} to {a}" if a[0] != "?" else f"{b} to długość bez nazwy w pliku" for a, b in dl.items()) + f". Z oryginałem porównano długości @DLUGOSCI@. Dłuższych nie sprawdzono.")
        glowa += [f"# Założenie: {x}" for x in g.zalozenia] + [f"# Zmiana: {x}" for x in zmiany]
        if tl.uwagi: glowa.append("# Zmierzone: @ZMIERZONE@")
        glowa = ["".join(z if z.isprintable() else "?" for z in x) for x in glowa]      # nazwy z pliku nie mogą dopisać kodu
        tekst = "\n".join(glowa) + "\n\n" + kod.tekst.replace("@PLIK@", nazwa + ".safetensors")
        przyklady = bloki_test(tl, kod, wzor)
        tekst += przyklady or "\n# Bez przykładów do uruchomienia: test w tym szkicu umie podać tylko listę liczb, a ta sieć przyjmuje albo oddaje tablicę.\n"
        pliki[0].write_text(tekst, encoding="utf-8", newline="\n")
        try:
            prog = siec.Program(pliki[0])
            wynik_prob = porownaj(tl, kod, prog, wzor, Plik(g, jak_zwykle=True) if tl.uwagi else None, bajtow)
            for s in ([prog.licz] if bajtow < DUZE else []) + [prog.sesja()]:
                for n, w, ok, op in prog.testy(s):
                    if not ok: raise Nie(f"przykład w kodzie nie zgadza się: {op}")
        except siec.Blad as e:
            raise Nie(f"szkic nie przyjmuje napisanego kodu (ograniczenie języka albo usterka narzędzia): {e}")
        dl0 = tl.dl[0] if tl.dl else None
        tekst = tekst.replace("@DLUGOSCI@", przedzialy([w["dlugosc"][dl0] for w in wynik_prob["proby"]]) if dl0 else "", 1)
        if tl.uwagi:
            p, sk = wynik_prob["wobec_pliku"], wynik_prob["najwieksza_liczba_wyniku"]
            tekst = tekst.replace("@ZMIERZONE@", f"wyniki samego pliku i kodu różnią się najwyżej o {p['najwieksza_roznica']:.2g} przy liczbach do {sk:.3g}, w sześciu próbach." if p["najwieksza_roznica"] > TOL * sk
                                  else f"na zwykłych danych te zmiany nie wpływają na wynik (różnica do {p['najwieksza_roznica']:.1g} przy liczbach do {sk:.3g}).", 1)
        pliki[0].write_text(tekst, encoding="utf-8", newline="\n")
        raport = dict(model=model.name, sha256=dict(model=skrot(model), kod=skrot(pliki[0]), wagi=skrot(pliki[1])), sha256_osobnych_wag=obce(g),
                      narzedzie={p.name: skrot(p) for p in sorted(Path(__file__).parent.glob("*.py")) if p.name in ("z_onnx.py", "graf_onnx.py", "tlumacz.py", "uklad_kodu.py", "siec.py", "przenies.py", "rozjemca.py")},
                      wersje=dict(python=platform.python_version(), numpy=np.__version__, onnx=onnx.__version__, onnxruntime=__import__("onnxruntime").__version__),
                      role=g.role, wyjscie=g.wyjscie, zalozenia=g.zalozenia, zmiany=zmiany, bajtow_wag=bajtow, wierszy_kodu=prog.wierszy,
                      nazwy_wag={n: kod.b.zrodlo(k) for n, k in kod.pliki.items()}, **wynik_prob, sekund=round(time.time() - t0, 1))
        pliki[2].write_text(json.dumps(raport, ensure_ascii=False, indent=1), encoding="utf-8")
        prog.plik.zamknij()
        for a, b in zip(pliki[::-1], gotowe[::-1]):
            if b.exists(): raise Nie(f"w folderze {katalog} pojawił się w tym czasie plik {b.name}")
            os.rename(a, b); przeniesione.append(b)
        robocze.rmdir()
        return raport
    except BaseException:
        if prog is not None and prog.plik: prog.plik.zamknij()
        for p in pliki + przeniesione: p.unlink(missing_ok=True)      # tylko to, co powstało w tym przebiegu
        if robocze.is_dir() and not any(robocze.iterdir()): robocze.rmdir()
        if nowy and katalog.is_dir() and not any(katalog.iterdir()): katalog.rmdir()
        raise


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"): s.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="Pisze program szkicu z pliku ONNX.")
    p.add_argument("model"); p.add_argument("katalog")
    p.add_argument("--nazwa"); p.add_argument("--wynik")
    p.add_argument("--wejscie", action="append", default=[], metavar="NAZWA=ROLA")
    a = p.parse_args()
    role = {}
    for x in a.wejscie:
        n, _, r = x.rpartition("=")
        if r not in ("tokens", "float", "ones", "zeros", "positions", "empty_past", "false"): p.error(f"nieznana rola {r!r}")
        role[n] = r
    try:
        r = zamien(a.model, a.katalog, a.nazwa, a.wynik, role)
    except (Nie, OSError, MemoryError) as e:
        print(f"Nie zamieniam: {e or 'za mało pamięci'}.", file=sys.stderr)
        return 1
    except RecursionError:
        print("Nie zamieniam: sieć ma za długi łańcuch działań.", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Nie zamieniam: plik jest uszkodzony albo trafił na usterkę narzędzia ({type(e).__name__}: {str(e)[:150]}).", file=sys.stderr)
        return 1
    print(f"Gotowe: {r['wierszy_kodu']} wierszy kodu, {r['bajtow_wag'] / 1e6:.1f} MB wag, {r['sekund']} s.")
    print(f"Zgodność: {r['prob']} prób, największa różnica {max(r['najwieksza_roznica_onnx'], r['najwieksza_roznica_numpy']):.2g} przy liczbach do {r['najwieksza_liczba_wyniku']:.3g}.")
    if r["wobec_pliku"] and r["wobec_pliku"]["najwieksza_roznica"] > r["dopuszczalna"]: print(f"Wobec samego pliku, który zaokrągla po drodze: różnica do {r['wobec_pliku']['najwieksza_roznica']:.2g}, ten sam największy wynik w {r['wobec_pliku']['ten_sam_najwiekszy']} z {r['wobec_pliku']['miejsc']} miejsc.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
