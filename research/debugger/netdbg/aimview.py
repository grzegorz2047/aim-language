"""Część sieci jako program AIM (składnia net) i sprawdzenie, czy liczy to samo.

Kod dokładny zawiera wszystkie działania i wagi części. Uruchamiamy go kompilatorem AIM z tego
repozytorium i ONNX Runtime, na tym samym stanie co sieć. Porównujemy dwa razy:
  FP32  z wynikiem debuggera. Kolejność sumowania jest inna, więc ostatnie bity mogą się różnić.
  FP64  oba programy liczą w FP64, a wynik zaokrąglamy do FP32. Tu bity powinny być te same.
Szkic to krótka reguła uwagi. Sam kod reguły sprawdzamy bit w bit, ale reguła tylko przybliża głowicę.
"""

import hashlib
from pathlib import Path
import sys

import numpy as np

from . import rules
from .model import Piece, parse_piece, rope


ROOT = Path(__file__).resolve().parents[3]
FAR = np.float32(-1e30)  # AIM nie przyjmuje nieskończoności. Po softmax ta wartość też daje dokładne zero.

NORMALIZE = '''\
# Wyrównaj długość każdego wiersza i przeskaluj wymiary wyuczoną wagą (RMSNorm).
fn normalizuj(x: [f32; {T}, {W}], waga: [f32; {W}], eps: [f32; 1]) -> [f32; {T}, {W}] {{
    let kwadraty = x * x
    let srednia = reducemean(kwadraty, axes=[1], keepdims=1)
    let dodatnia = srednia + eps
    let dlugosc = sqrt(dodatnia)
    let rowne = x / dlugosc
    let y = rowne * waga
    return y
}}
'''
HEAD = '''\
# Głowica {piece}. Wejście: stan przed warstwą {l}, jeden wiersz na słowo. Wynik: to, co głowica dopisuje.
opset 17 ir 8

weights "{file}" sha256 "{sha}"
weight waga: [f32; {W}]
weight eps: [f32; 1]
weight Q: [f32; {W}, {D}]
weight K: [f32; {W}, {D}]
weight V: [f32; {W}, {D}]
weight O: [f32; {D}, {W}]
weight kosinus: [f32; {T}, {D}]
weight sinus: [f32; {T}, {D}]
weight zamiana: [f32; {D}, {D}]
weight maska: [f32; {T}, {T}]
weight skala: [f32; 1]

{norm}
# Obróć wektor o kąt zależny od numeru słowa (RoPE). Dzięki temu głowica zna odległości.
fn obroc(x: [f32; {T}, {D}], kosinus: [f32; {T}, {D}], sinus: [f32; {T}, {D}], zamiana: [f32; {D}, {D}]) -> [f32; {T}, {D}] {{
    let a = x * kosinus
    let zamienione = x @ zamiana
    let b = zamienione * sinus
    let y = a + b
    return y
}}

# Na które słowa patrzeć. Maska zakazuje patrzenia w przyszłość.
fn wzor_z_wag(pytania: [f32; {T}, {D}], klucze: [f32; {T}, {D}], skala: [f32; 1], maska: [f32; {T}, {T}]) -> [f32; {T}, {T}] {{
    let klucze_t = transpose(klucze, perm=[1, 0])
    let iloczyny = pytania @ klucze_t
    let oceny = iloczyny / skala
    let dozwolone = oceny + maska
    let wzor = softmax(dozwolone, axis=1)
    return wzor
}}

net {name}(stan: [f32; {T}, {W}]) -> [f32; {T}, {W}] {{
    let x = normalizuj(stan, waga, eps)
    let q = x @ Q
    let k = x @ K
    let pytania = obroc(q, kosinus, sinus, zamiana)
    let klucze = obroc(k, kosinus, sinus, zamiana)
    let wzor = wzor_z_wag(pytania, klucze, skala, maska)
    let wartosci = x @ V
    let zebrane = wzor @ wartosci
    let wynik = zebrane @ O
    return wynik
}}
'''
NEURON = '''\
# {title}. Wejście: stan po uwadze w warstwie {l}, jeden wiersz na słowo. Wynik: to, co dopisuje.
opset 17 ir 8

weights "{file}" sha256 "{sha}"
weight waga: [f32; {W}]
weight eps: [f32; 1]
weight bramka: [f32; {W}, {N}]
weight wejscie: [f32; {W}, {N}]
weight zapis: [f32; {N}, {W}]

{norm}
net {name}(stan: [f32; {T}, {W}]) -> [f32; {T}, {W}] {{
    let x = normalizuj(stan, waga, eps)
    # Bramka decyduje, czy neuron działa. Funkcja SiLU to b * sigmoid(b).
    let b = x @ bramka
    let otwarcie = sigmoid(b)
    let silu = b * otwarcie
    let tresc = x @ wejscie
    let wartosc = silu * tresc
    let wynik = wartosc @ zapis
    return wynik
}}
'''
ZERO = '''\
# 1 tam, gdzie x jest zerem, i 0 przy każdej innej liczbie całkowitej.
fn jest_zerem(x: [f32; {T}, {T}], jeden: [f32; 1]) -> [f32; {T}, {T}] {{
    let odleglosc = abs(x)
    let inne = min(odleglosc, jeden)
    let wynik = jeden - inne
    return wynik
}}
'''
PLACE = '''\
# SZKIC uwagi głowicy {piece}: {text}.
# Wejście: numery słów 0, 1, 2… Wynik: wiersz mówi, skąd dane słowo bierze informację.
opset 17 ir 8

{zero}
net {name}(numery: [f32; 1, {T}]) -> [f32; {T}, {T}] {{
    let jeden = vector_f32(values=[1])
    let kolumna = transpose(numery, perm=[1, 0])
{body}    return wzor
}}
'''
BODIES = {
    "poprzednie": '''\
    let odleglosc = kolumna - numery
    let krok = min(kolumna, jeden)
    let od_poprzedniego = odleglosc - krok
    let wzor = jest_zerem(od_poprzedniego, jeden)
''',
    "samo_siebie": '''\
    let odleglosc = kolumna - numery
    let wzor = jest_zerem(odleglosc, jeden)
''',
    "pierwsze": '''\
    let zero = vector_f32(values=[0])
    let zera = kolumna * zero
    let kazdy_wiersz = zera + numery
    let wzor = jest_zerem(kazdy_wiersz, jeden)
''',
    "rowno": '''\
    let odleglosc = kolumna - numery
    let miejsca = odleglosc + jeden
    let zero = vector_f32(values=[0])
    let dodatnie = max(miejsca, zero)
    let dozwolone = min(dodatnie, jeden)
    let ile = kolumna + jeden
    let wzor = dozwolone / ile
''',
}
SAME = '''\
# SZKIC uwagi głowicy {piece}: {text}.
# Wejście: numery tokenów zdania. Wynik: wiersz mówi, skąd dane słowo bierze informację.
opset 17 ir 8

weights "{file}" sha256 "{sha}"
# numer[i, j] to j + 1 dla wcześniejszych słów (j < i) i zero dla pozostałych.
weight numer: [f32; {T}, {T}]
weight pierwsze: [f32; {T}]
{shift_weight}
{zero}
# Dla każdego słowa wskazuje jego ostatnie wcześniejsze wystąpienie. Bez powtórzenia wiersz ma same zera.
fn ostatnie_takie_samo(ids: [f32; 1, {T}], numer: [f32; {T}, {T}], jeden: [f32; 1]) -> [f32; {T}, {T}] {{
    let kolumna = transpose(ids, perm=[1, 0])
    let roznica = kolumna - ids
    let takie_samo = jest_zerem(roznica, jeden)
    let kandydaci = takie_samo * numer
    let ostatni = reducemax(kandydaci, axes=[1], keepdims=1)
    let brakuje = kandydaci - ostatni
    let trafienie = jest_zerem(brakuje, jeden)
    let jest_powtorzenie = min(ostatni, jeden)
    let wzor = trafienie * jest_powtorzenie
    return wzor
}}

net {name}(ids: [f32; 1, {T}]) -> [f32; {T}, {T}] {{
    let jeden = vector_f32(values=[1])
    let ostatnie = ostatnie_takie_samo(ids, numer, jeden)
{shift}    let jest = reducemax({last}, axes=[1], keepdims=1)
    let brak = jeden - jest
    let awaryjnie = brak * pierwsze
    let wzor = {last} + awaryjnie
    return wzor
}}
'''


def _pack(weights):
    from safetensors.numpy import save
    return save({k: np.ascontiguousarray(v) for k, v in weights.items()})


def _run(source, blobs, x):
    """Zbuduj program kompilatorem AIM i uruchom go w ONNX Runtime na CPU."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import onnxruntime as ort
    from aim_lang.net.build import build_net
    from aim_lang.net.syntax import parse_net
    net = parse_net(source)
    model = build_net(net, blobs)
    options = ort.SessionOptions()  # Bez łączenia działań. Sprawdzamy kod tak, jak jest zapisany.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return session.run(None, {net.input.name: x})[0]


def _compare(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    # Zero dodatnie i ujemne liczymy jako tę samą wartość, resztę porównujemy bit w bit.
    different = int((a != b).sum())
    return {"values": int(a.size), "different": different, "max": float(np.abs(a - b).max()),
            "largest_value": float(np.abs(b).max())}


class AimView:
    def __init__(self, runner):
        self.r, self.m, self.cfg = runner, runner.m, runner.cfg

    def _fill(self, template, weights, **values):
        data = _pack(weights)
        return template.format(sha=hashlib.sha256(data).hexdigest(), **values), data

    def program(self, piece, T, double=False):
        """Kod dokładny. Zwróć (źródło, nazwa pliku wag, bajty wag)."""
        c, l = self.cfg, piece.layer
        L = self.m.layers[l]
        kind = np.float64 if double else np.float32
        name = str(piece).replace(".", "_")
        common = {"T": T, "W": c.width, "l": l, "piece": piece, "name": name.lower(),
                  "file": f"{name}.safetensors", "norm": NORMALIZE.format(T=T, W=c.width)}
        eps = np.array([c.eps])
        if piece.kind == "H":
            q, k, v, o = self.m.head(l, piece.index)
            cos, sin = rope(c, T)
            half, swap = c.head // 2, np.zeros((c.head, c.head))
            swap[np.arange(half) + half, np.arange(half)] = -1
            swap[np.arange(half), np.arange(half) + half] = 1
            weights = {"waga": L.n1, "eps": eps, "Q": q.T, "K": k.T, "V": v.T, "O": o.T, "kosinus": cos,
                       "sinus": sin, "zamiana": swap, "maska": np.where(np.tri(T, dtype=bool), 0, FAR),
                       "skala": np.array([np.float32(np.sqrt(c.head))])}
            template, extra = HEAD, {"D": c.head}
        elif piece.kind in ("N", "MLP"):
            n = slice(piece.index, piece.index + 1) if piece.kind == "N" else slice(None)
            weights = {"waga": L.n2, "eps": eps, "bramka": L.gate[n].T, "wejscie": L.up[n].T, "zapis": L.down[:, n].T}
            title = f"Neuron {piece}" if piece.kind == "N" else f"Cały MLP warstwy {l} ({c.neurons} neuronów)"
            template, extra = NEURON, {"N": len(L.gate[n]), "title": title}
        else:
            raise ValueError(f"Kod AIM pokazujemy dla głowicy, neuronu i MLP, a nie dla {piece}.")
        source, data = self._fill(template, {k: v.astype(kind) for k, v in weights.items()}, **common, **extra)
        return (source.replace("[f32", "[f64") if double else source), common["file"], data

    def exact(self, piece, trace):
        """Zbuduj program, uruchom go na stanie z tego przebiegu i porównaj z siecią."""
        piece = parse_piece(piece, self.cfg) if isinstance(piece, str) else piece
        source, file, data = self.program(piece, len(trace))
        x = (trace.resid if piece.kind == "H" else trace.mid)[piece.layer]
        single = _compare(_run(source, {file: data}, x), self._ours(piece, x))
        source64, _, data64 = self.program(piece, len(trace), double=True)
        x64 = x.astype(np.float64)
        double = _compare(_run(source64, {file: data64}, x64), self._ours(piece, x64))
        return {"piece": str(piece), "source": source, "file": file, "data": data, "f32": single, "f64": double,
                "exact": double["different"] == 0}

    def _ours(self, piece, x):
        if piece.kind == "H":
            return self.r.attention(piece.layer, x)[2][piece.index] @ self.m.head(piece.layer, piece.index)[3].T
        act, down = self.r.mlp(piece.layer, x)[1], self.m.layers[piece.layer].down
        return act @ down.T if piece.kind == "MLP" else act[:, piece.index, None] * down[:, piece.index]

    def sketch(self, piece, trace, rule=None):
        """Najbliższa czytelna reguła uwagi, jej kod AIM i miara zgodności na tym zdaniu."""
        piece = parse_piece(piece, self.cfg) if isinstance(piece, str) else piece
        if piece.kind != "H":
            raise ValueError("Szkic reguły uwagi istnieje tylko dla głowic.")
        fits = rules.compare(trace.attn[piece.layer][piece.index], trace.ids)
        if not fits:
            raise ValueError("Szkic wymaga zdania z co najmniej dwoma tokenami.")
        rule = rule or fits[0][0]
        T = len(trace)
        name = str(piece).replace(".", "_")
        values = {"T": T, "piece": piece, "text": rules.RULES[rule], "name": f"szkic_{name}".lower(),
                  "zero": ZERO.format(T=T)}
        blobs = {}
        if rule in BODIES:
            zero = "" if rule == "rowno" else values.pop("zero")
            source = PLACE.format(**{**values, "zero": zero}, body=BODIES[rule])
            x = np.arange(T, dtype=np.float32)[None]
        else:
            order = np.tri(T, k=-1, dtype=np.float32) * np.arange(1, T + 1, dtype=np.float32)
            weights = {"numer": order, "pierwsze": np.eye(1, T, dtype=np.float32)[0]}
            values |= {"shift_weight": "", "shift": "", "last": "ostatnie", "file": f"{name}.szkic.safetensors"}
            if rule == "po_takim_samym":
                weights["przesun"] = np.eye(T, k=1, dtype=np.float32)
                values |= {"shift_weight": f"weight przesun: [f32; {T}, {T}]\n", "last": "nastepne",
                           "shift": "    let nastepne = ostatnie @ przesun\n"}
            source, data = self._fill(SAME, weights, **values)
            blobs = {values["file"]: data}
            x = np.asarray(trace.ids, np.float32)[None]
        check = _compare(_run(source, blobs, x), rules.pattern(rule, trace.ids))
        return {"piece": str(piece), "rule": rule, "text": rules.RULES[rule], "source": source, "blobs": blobs,
                "fits": [{"rule": r, "overlap": s, "text": rules.RULES[r]} for r, s in fits],
                "overlap": dict(fits)[rule], "code_matches_rule": check["different"] == 0}
