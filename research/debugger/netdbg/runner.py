"""Przejście przez sieć warstwa po warstwie, z zapisem stanu, zmianami i zatrzymaniami.

Zmiany (jeden zapis na stronie i w poleceniach):
    L3.H1=off              wyłącz głowicę (jej wynik to zero)
    L3.H1[4]=off           tylko przy słowie nr 4 (numery od 0)
    L3.H1*0.5              pomnóż wynik głowicy
    L3.H1[5:0]=off         słowo 5 nie bierze nic ze słowa 0 (reszta uwagi bez zmian)
    L3.H1~poprzednie       zastąp uwagę głowicy czytelną regułą (patrz rules.py)
    L3.H1<-Inne zdanie.    wstaw wynik z innego zdania o tej samej liczbie tokenów
    L3.MLP=off, L3=off     wyłącz MLP albo całą warstwę
    L3.N17=2.5             ustaw wartość neuronu (to, co mnoży jego wektor zapisu)
    L3.R40=0               ustaw jedną liczbę stanu po warstwie 3
    L0.H0->L1.H0=off       przetnij jedno połączenie: L1.H0 nie widzi tego, co zapisała L0.H0
    L0.H0[2]->L1.H0=off    tylko tego, co L0.H0 zapisała przy słowie 2
    L0.H0->L1.Q0<-Inne.    L1.Q0 widzi wynik L0.H0 z innego zdania o tej samej liczbie tokenów, a reszta sieci zwykły

Zatrzymania:
    L10                    po warstwie 10
    L10.H1[:0]>0.5         głowica patrzy na słowo 0 z wagą ponad 0.5 (z dowolnego słowa)
    L10.N17>3              neuron przekracza próg
    L10.R40<-5             liczba stanu po warstwie 10 jest poniżej -5
    slowo=␣Paris           krok dochodzi do tego słowa w tekście
    odpowiedz=␣Paris       po danej warstwie najlepszą odpowiedzią na całe zdanie jest to słowo
    odpowiedz[4]=␣Paris    to samo dla dalszego ciągu po słowie nr 4
"""

import re
from dataclasses import dataclass

import numpy as np

from . import rules
from .model import Piece, parse_piece, rope, rotate, scale, silu, softmax


ANY = None
_POS = r"(?:\[(\d*)(:?)(\d*)\])?"
_NUM = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_TARGET = re.compile(r"([A-Za-z0-9.]+)" + _POS + r"\s*(.*)\Z", re.S)


@dataclass(frozen=True)
class Edit:
    text: str
    mode: str  # off, scale, set, rule, patch, cut
    piece: Piece
    pos: int | None = ANY     # przy którym słowie
    source: int | None = ANY  # z którego słowa (tylko uwaga)
    edge: bool = False
    value: object = None
    other: str | None = None  # Zdanie, z którego przecięte połączenie bierze wynik. None: nie bierze nic.

    @property
    def donor(self):
        """Zdanie, którego przebieg jest potrzebny do tej zmiany, albo None."""
        return self.value if self.mode == "patch" else self.other


def _target(text, cfg):
    m = _TARGET.match(text)
    if not m:
        raise ValueError(f"Nie rozumiem zapisu {text!r}.")
    if m[2] == "" and not m[3] and m[4]:
        raise ValueError(f"Nie rozumiem miejsca w zapisie {text!r}.")
    pos = int(m[2]) if m[2] else ANY
    source = int(m[4]) if m[4] else ANY
    return parse_piece(m[1], cfg), pos, bool(m[3]), source, m[5]


def parse_edit(text, cfg) -> Edit:
    text = text.strip()
    m = re.fullmatch(r"([A-Za-z0-9.]+)(?:\[(\d+)\])?\s*->\s*([A-Za-z0-9.]+)\s*(?:=\s*off|<-\s*(\S.*))", text, re.S)
    if m:
        a, b = parse_piece(m[1], cfg), parse_piece(m[3], cfg)
        a = {"O": Piece("H", a.layer, a.index), "down": Piece("MLP", a.layer)}.get(a.kind, a)
        if a.kind not in ("emb", "H", "MLP", "N") or b.kind not in ("H", "Q", "K", "V", "MLP", "N", "out"):
            raise ValueError("Połączenie prowadzi od emb, głowicy, MLP lub neuronu do głowicy "
                             "(także Q, K, V), MLP, neuronu albo out.")
        same_layer = a.kind == "H" and b.kind in ("MLP", "N") and a.layer == b.layer
        if b.kind != "out" and not (a.layer < b.layer or same_layer):
            raise ValueError(f"{a} nie poprzedza {b}, więc nie ma takiego połączenia.")
        return Edit(text, "cut", b, int(m[2]) if m[2] else ANY, value=a, other=m[4])
    piece, pos, edge, source, rest = _target(text, cfg)
    if edge and (piece.kind != "H" or rest != "=off"):
        raise ValueError("Zapis [słowo:źródło] działa tylko jako wyłączenie w głowicy, np. L3.H1[5:0]=off.")
    if re.fullmatch(r"=\s*off", rest):
        ok, mode, value = ("H", "MLP", "N", "R", "L"), "off", 0.0
    elif m := re.fullmatch(rf"=\s*({_NUM})", rest):
        ok, mode, value = ("N", "R"), "set", float(m[1])
    elif m := re.fullmatch(rf"\*\s*({_NUM})", rest):
        ok, mode, value = ("H", "MLP", "N"), "scale", float(m[1])
    elif m := re.fullmatch(r"~\s*(\w+)", rest):
        ok, mode, value = ("H",), "rule", m[1]
        if value not in rules.RULES:
            raise ValueError(f"Nie znam reguły {value!r}. Dostępne: {', '.join(rules.RULES)}.")
    elif rest.startswith("<-") and rest[2:].strip():
        ok, mode, value = ("H", "MLP", "N", "R", "L"), "patch", rest[2:].strip()
    else:
        raise ValueError(f"Nie rozumiem zmiany {text!r}. Przykład: L3.H1=off.")
    if piece.kind not in ok:
        raise ValueError(f"Tej zmiany nie można zastosować do {piece}. Działa dla: {', '.join(ok)}.")
    return Edit(text, mode, piece, pos, source, edge, value)


class Trace:
    """Zapis jednego przejścia. Indeksy: warstwa, głowica, słowo."""
    LISTS = ("resid", "mid", "s1", "s2", "attn", "q", "v", "z", "gate", "act")   # Listy z jednym wpisem na warstwę.

    def __init__(self, ids, edits=()):
        self.ids, self.edits = list(ids), tuple(edits)
        self.resid, self.mid = [], []   # stan przed warstwą i po uwadze
        self.s1, self.s2 = [], []       # skala normalizacji przed uwagą i przed MLP
        self.attn, self.q, self.v, self.z = [], [], [], []   # q po RoPE, takie, jakiego głowica naprawdę użyła
        self.v_used = {}   # (warstwa, głowica) -> V, którego głowica użyła po przecięciu połączenia. W self.v zostaje V bez przecięcia.
        self.gate, self.act = [], []
        self.logits = self.sf = None

    def __len__(self):
        return len(self.ids)

    def bytes(self):
        return sum(a.nbytes for name in self.LISTS for a in getattr(self, name)) + (0 if self.logits is None else self.logits.nbytes)


class Runner:
    def __init__(self, model):
        self.m, self.cfg = model, model.cfg

    # Obliczenia jednej warstwy.
    def attention(self, layer, xq, xk=None, xv=None):
        """Uwaga, V i wyniki głowic."""
        return self._attend(layer, xq, xk, xv)[1:]

    def _attend(self, layer, xq, xk=None, xv=None):
        """To samo, a na początku jeszcze Q po RoPE."""
        L, c, T = self.m.layers[layer], self.cfg, len(xq)
        xk = xq if xk is None else xk
        xv = xq if xv is None else xv

        def project(x, w, count):
            return ((x * scale(x, c.eps)[:, None]) * L.n1 @ w.T).reshape(T, count, c.head).transpose(1, 0, 2)
        cos, sin = rope(c, T)
        q = rotate(project(xq, L.q, c.heads), cos, sin)
        k = rotate(project(xk, L.k, c.groups), cos, sin)
        v = project(xv, L.v, c.groups)
        g = [self.m.group(h) for h in range(c.heads)]
        scores = q @ k[g].transpose(0, 2, 1) / np.float32(np.sqrt(c.head))
        scores[:, ~np.tri(T, dtype=bool)] = -np.inf
        a = softmax(scores)
        return q, a, v, a @ v[g]

    def mlp(self, layer, x):
        L = self.m.layers[layer]
        y = (x * scale(x, self.cfg.eps)[:, None]) * L.n2
        g = y @ L.gate.T
        return g, silu(g) * (y @ L.up.T)

    def output(self, trace, piece):
        """Co dana część dodała do stanu przy każdym słowie."""
        if piece.kind == "emb":
            return trace.resid[0]
        L, l = self.m.layers[piece.layer], piece.layer
        if piece.kind == "H":
            return trace.z[l][piece.index] @ self.m.head(l, piece.index)[3].T
        if piece.kind == "N":
            return trace.act[l][:, piece.index, None] * L.down[:, piece.index]
        if piece.kind == "MLP":
            return trace.act[l] @ L.down.T
        raise ValueError(f"{piece} nie zapisuje do stanu.")

    def _hidden(self, t, e, others):
        """To, czego po przecięciu połączenia nie widzi część czytająca. Wynik z innego zdania wchodzi tu ze znakiem minus."""
        out = self.output(t, e.value)
        if e.other is not None:
            out = out - self.output(others[e.other], e.value)
        return out if e.pos is None else out * (np.arange(len(t)) == e.pos)[:, None].astype(out.dtype)

    def answer_logits(self, x):
        """Logity ze stanu x, także pośredniego."""
        return ((x * scale(x, self.cfg.eps)[..., None]) * self.m.norm) @ self.m.emb.T

    # Całe przejście.
    def steps(self, ids, edits=(), base=None, chat=False):
        """Generator. Po każdym etapie oddaj (warstwa, etap, zapis).

        base to czysty zapis tego samego tekstu. Warstwy przed pierwszą zmianą bierzemy z niego.
        """
        edits = [parse_edit(e, self.cfg) if isinstance(e, str) else e for e in edits]
        T = len(ids)
        for e in edits:
            if e.pos is not None and e.pos >= T or e.source is not None and e.source >= T:
                raise ValueError(f"W zmianie {e.text!r} jest numer słowa spoza zdania (0–{T - 1}).")
        t = Trace(ids, edits)
        others = {}
        for e in edits:
            if e.donor is not None and e.donor not in others:
                other = self.m.encode(e.donor, chat)
                if len(other) != T:
                    raise ValueError(f"Zdanie do wstawienia ma {len(other)} tokenów, a bieżące {T}. "
                                     "Wstawianie wymaga tej samej liczby.")
                others[e.donor] = self.run(other)
        start = 0
        if base is not None:
            if base.ids != t.ids or base.edits:
                raise ValueError("Punkt startu musi pochodzić z czystego przebiegu tego samego tekstu.")
            start = min([self.cfg.layers, *(e.piece.layer for e in edits if e.piece.kind != "out")])
            for name in Trace.LISTS:
                setattr(t, name, list(getattr(base, name)[:start]))
        x = self.m.emb[np.asarray(ids)] if start == 0 else base.resid[start]
        for l in range(self.cfg.layers):
            if l < start:
                yield l, "uwaga", t
                yield l, "mlp", t
                continue
            here = [e for e in edits if e.piece.layer == l]
            t.resid.append(x)
            t.s1.append(scale(x, self.cfg.eps))
            q, a, v, z = self._attend(l, x)
            q, a, z = self._edit_attention(t, l, x, q, a, v, z, here, others)
            t.attn.append(a); t.q.append(q); t.v.append(v); t.z.append(z)
            x = x + z.transpose(1, 0, 2).reshape(T, -1) @ self.m.layers[l].o.T
            t.mid.append(x)
            yield l, "uwaga", t
            t.s2.append(scale(x, self.cfg.eps))
            g, act = self.mlp(l, x)
            act = self._edit_mlp(t, l, x, act, here, others)
            t.gate.append(g); t.act.append(act)
            x = self._edit_state(l, x + act @ self.m.layers[l].down.T, here, others)
            yield l, "mlp", t
        t.resid.append(x)
        t.sf = scale(x, self.cfg.eps)
        for e in edits:
            if e.mode == "cut" and e.piece.kind == "out":
                x = x - self._hidden(t, e, others)
        t.logits = self.answer_logits(x)
        yield self.cfg.layers, "koniec", t

    def run(self, ids, edits=(), base=None, chat=False) -> Trace:
        for _, _, t in self.steps(ids, edits, base, chat):
            pass
        return t

    def _edit_attention(self, t, l, x, q, a, v, z, here, others):
        c = self.cfg
        cuts = [e for e in here if e.mode == "cut" and e.piece.kind in "HQKV"]
        q, z, a = (q.copy(), z.copy(), a.copy()) if here else (q, z, a)
        vh = {}  # Wartości V widziane przez głowicę po przecięciu połączeń.
        for h in range(c.heads):
            g, inputs = self.m.group(h), {}
            for e in cuts:
                index = g if e.piece.kind in "KV" else h
                if e.piece.index == index:
                    for part in "QKV" if e.piece.kind == "H" else e.piece.kind:
                        inputs[part] = inputs.get(part, x) - self._hidden(t, e, others)
            if inputs:
                q2, a2, v2, z2 = self._attend(l, *(inputs.get(p, x) for p in "QKV"))
                q[h], a[h], z[h], vh[h] = q2[h], a2[h], z2[h], v2[g].copy()
                t.v_used[l, h] = vh[h]
        for e in here:
            h = e.piece.index
            at = slice(None) if e.pos is None else e.pos
            if e.piece.kind == "L" and e.mode == "off":
                z[:, at] = 0
            if e.piece.kind != "H" or e.mode == "cut":
                continue
            value = vh.get(h, v[self.m.group(h)])
            if e.edge:
                a[h, at, slice(None) if e.source is None else e.source] = 0
                z[h] = a[h] @ value
            elif e.mode == "rule":
                a[h, at] = rules.pattern(e.value, t.ids)[at]
                z[h, at] = (a[h] @ value)[at]
            elif e.mode == "patch":
                z[h, at] = others[e.value].z[l][h, at]
            else:
                z[h, at] *= e.value
        return q, a, z

    def _edit_mlp(self, t, l, x, act, here, others):
        if here:
            act = act.copy()
        cut = {}
        for e in here:
            if e.mode == "cut" and e.piece.kind in ("MLP", "N"):
                n = slice(None) if e.piece.kind == "MLP" else e.piece.index
                cut.setdefault(e.piece.index, [n, x])
                cut[e.piece.index][1] = cut[e.piece.index][1] - self._hidden(t, e, others)
        for n, y in cut.values():
            act[:, n] = self.mlp(l, y)[1][:, n]
        for e in here:
            at = slice(None) if e.pos is None else e.pos
            if e.mode == "cut" or e.piece.kind not in ("MLP", "N") and (e.piece.kind != "L" or e.mode != "off"):
                continue
            n = e.piece.index if e.piece.kind == "N" else slice(None)
            if e.mode == "patch":
                act[at, n] = others[e.value].act[l][at, n]
            elif e.mode == "set":
                act[at, n] = e.value
            else:
                act[at, n] *= e.value
        return act

    def _edit_state(self, l, x, here, others):
        for e in here:
            if e.piece.kind == "R" or e.piece.kind == "L" and e.mode == "patch":
                at = slice(None) if e.pos is None else e.pos
                n = e.piece.index if e.piece.kind == "R" else slice(None)
                x = x.copy()
                x[at, n] = others[e.value].resid[l + 1][at, n] if e.mode == "patch" else e.value
        return x

    # Zatrzymania.
    def parse_stop(self, text):
        text = text.strip()
        m = re.fullmatch(r"(slowo|słowo|odpowiedz|odpowiedź)(?:\[(\d+)\])?\s*=\s?(.+)", text, re.S)
        if m:
            return text, m[1][0], (self.m.find_word(m[3]), int(m[2]) if m[2] else None), None
        m = _TARGET.match(text)
        piece, pos, edge, source, rest = _target(text, self.cfg)
        if piece.kind == "L" and not rest and not m[2]:
            return text, "L", piece, None
        cmp = re.fullmatch(rf"([<>])\s*({_NUM})", rest)
        if not cmp or piece.kind not in ("H", "N", "R") or piece.kind != "H" and edge:
            raise ValueError(f"Nie rozumiem warunku {text!r}. Przykłady: L10, L10.H1[:0]>0.5, L10.N17>3, "
                             "odpowiedz=␣Paris.")
        return text, piece.kind, (piece, pos, source), (cmp[1], float(cmp[2]))

    def hits(self, stop, t, layer, stage):
        """Numery słów, przy których warunek jest spełniony po tym etapie."""
        _, kind, what, cmp = stop
        everyone = range(len(t))
        if kind == "s":
            return [i for i in everyone if t.ids[i] == what[0] and what[1] in (None, i)] if (layer, stage) == (0, "uwaga") else []
        if kind == "L":
            return [len(t) - 1] if (layer, stage) == (what.layer, "mlp") else []
        if kind == "o":
            if stage != "mlp":
                return []
            i = len(t) - 1 if what[1] is None else what[1]
            return [i] if i < len(t) and self.answer_logits(self.after(t, layer)[i]).argmax() == what[0] else []
        piece, pos, source = what
        if piece.layer != layer or stage != ("uwaga" if kind == "H" else "mlp"):
            return []
        if kind == "H":
            a = t.attn[layer][piece.index]
            a = np.where(np.tri(len(t), dtype=bool), a, np.nan)
            value = a if source is None else a[:, source:source + 1]
        elif kind == "N":
            value = t.act[layer][:, piece.index, None]
        else:
            value = self.after(t, layer)[:, piece.index, None]
        found = value > cmp[1] if cmp[0] == ">" else value < cmp[1]
        return [i for i in everyone if found[i].any() and (pos is None or i == pos)]

    def after(self, t, layer):
        """Stan po warstwie, także gdy następna jeszcze się nie zaczęła."""
        if len(t.resid) > layer + 1:
            return t.resid[layer + 1]
        return t.mid[layer] + t.act[layer] @ self.m.layers[layer].down.T

    def run_until(self, ids, stops, edits=(), max_new=0, after=None, chat=False):
        """Licz, aż któryś warunek będzie spełniony. Po końcu zdania dopisuj do max_new odpowiedzi.

        after=(warstwa, etap) pomija miejsca aż do tego włącznie. Pozwala wznowić bieg.
        """
        stops = [self.parse_stop(s) if isinstance(s, str) else s for s in stops]
        ids = list(ids)
        order = {"uwaga": 0, "mlp": 1, "koniec": 2}
        for new in range(max_new + 1):
            for layer, stage, t in self.steps(ids, edits, chat=chat):
                if stage == "koniec" or new == 0 and after and (layer, order[stage]) <= (after[0], order[after[1]]):
                    continue
                for stop in stops:
                    where = self.hits(stop, t, layer, stage)
                    if new:  # Wcześniejsze słowa były już sprawdzone.
                        where = [i for i in where if i == len(ids) - 1]
                    if where:
                        return {"hit": stop[0], "layer": layer, "stage": stage, "words": where,
                                "ids": ids, "new": new, "trace": t}
            if new < max_new:
                ids.append(int(t.logits[-1].argmax()))
        return {"hit": None, "ids": ids, "new": max_new, "trace": t}
