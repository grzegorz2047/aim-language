"""Ślad odpowiedzi: ile dołożyła każda część i skąd to wzięła.

Logit słowa to iloczyn stanu na końcu sieci i wektora tego słowa. Stan jest sumą tego, co zapisały
wszystkie części, więc logit też rozkłada się na sumę. Każdy składnik można rozłożyć dalej tak samo:
głowica przenosi stan innych słów, a MLP przekształca stan swojego słowa.

Przy cofaniu trzymamy trzy rzeczy na wartościach z tego przebiegu: skale normalizacji, wagi uwagi
i bramki neuronów. Dzięki temu suma się zgadza. Nie jest to jednak dowód przyczyny: po wyłączeniu części
te trzy rzeczy też by się zmieniły. Dowodem jest dopiero próba wyłączenia.
"""

import numpy as np

from .model import Piece, parse_piece, rope, rotate, silu


class Trail:
    """Ślad dla jednego słowa odpowiedzi w miejscu pos. Liczony w FP64 na czystym przebiegu."""

    def __init__(self, runner, trace, target, pos=-1, contrast=None):
        if trace.edits:
            raise ValueError("Ślad liczymy tylko na czystym przebiegu, bez zmian.")
        self.r, self.m, self.cfg, self.t = runner, runner.m, runner.cfg, trace
        self.pos = pos % len(trace)
        d = self.m.emb[target].astype(np.float64)
        self.actual = float(trace.logits[self.pos, target])
        if contrast == "mean":
            d = d - self.m.emb.mean(0, dtype=np.float64)
            self.actual -= float(trace.logits[self.pos].mean(dtype=np.float64))
        elif contrast is not None:
            d = d - self.m.emb[contrast]
            self.actual -= float(trace.logits[self.pos, contrast])
        self.direction = d * self.m.norm * float(trace.sf[self.pos])
        self.root = self._node(self.actual, self._split(self.cfg.layers, True, {self.pos: self.direction}))

    # Rozkład wektora kierunku na wszystkie części przed danym miejscem.
    def _split(self, layer, before_attention, directions):
        """directions: słowo -> kierunek w stanie. Zwróć [(część, słowo, wartość)]."""
        t, c = self.t, self.cfg
        words = list(directions)
        D = np.stack([directions[p] for p in words])
        found = [(Piece("emb"), p, v) for p, v in
                 zip(words, np.einsum("pd,pd->p", D, t.resid[0][words].astype(np.float64)))]
        for l in range(layer if before_attention else layer + 1):
            L = self.m.layers[l]
            w = (D @ L.o).reshape(len(words), c.heads, c.head)
            z = t.z[l][:, words].astype(np.float64)
            heads = np.einsum("phi,hpi->hp", w, z)
            found += [(Piece("H", l, h), p, heads[h, i]) for h in range(c.heads) for i, p in enumerate(words)]
            if l < layer:
                mlp = np.einsum("pn,pn->p", D @ L.down, t.act[l][words].astype(np.float64))
                found += [(Piece("MLP", l), p, v) for p, v in zip(words, mlp)]
        return found

    def _node(self, value, parts, **extra):
        parts = sorted(parts, key=lambda x: -abs(x[2]))
        total = float(sum(x[2] for x in parts))
        return {"value": float(value), "sum": total, "remainder": float(value) - total,
                "parts": [{"piece": str(a), "pos": int(p), "value": float(v)} for a, p, v in parts], **extra}

    def expand(self, path):
        """Rozłóż dalej ostatnią część ścieżki. path to [(część, słowo), …] od odpowiedzi wstecz."""
        d, layer, stage, places = self.direction, self.cfg.layers, True, {self.pos}
        node = self.root
        all_directions = {self.pos: d}
        for name, p in path:
            piece = parse_piece(name, self.cfg)
            earlier = piece.kind == "emb" or piece.layer < layer or (
                piece.layer == layer and not stage and piece.kind == "H")
            if p not in places or not earlier or piece.kind not in ("emb", "H", "MLP", "N"):
                raise ValueError(f"{name} przy słowie {p} nie leży na tym śladzie.")
            d = all_directions[p]
            if piece.kind == "emb":
                value = float(d @ self.t.resid[0][p].astype(np.float64))
                return {"value": value, "sum": value, "remainder": 0.0, "parts": [], "leaf": True}
            value, all_directions, extra = getattr(self, "_" + piece.kind.lower())(piece, p, d)
            places, layer, stage = set(all_directions), piece.layer, piece.kind == "H"
            node = (value, layer, stage, all_directions, extra)
        if not path:
            return self.root
        value, layer, stage, directions, extra = node
        return self._node(value, self._split(layer, stage, directions), **extra)

    def _h(self, piece, p, d):
        t, l, h = self.t, piece.layer, piece.index
        _, _, v, o = self.m.head(l, h)
        w = d @ o
        value = float(w @ t.z[l][h, p].astype(np.float64))
        back = (w @ v) * self.m.layers[l].n1
        a, s1 = t.attn[l][h, p].astype(np.float64), t.s1[l].astype(np.float64)
        moved = a * (t.v[l][self.m.group(h)].astype(np.float64) @ w)
        sources = [{"pos": s, "weight": float(a[s]), "value": float(moved[s])} for s in range(p + 1)]
        return value, {s: back * a[s] * s1[s] for s in range(p + 1)}, {"sources": sources}

    def _mlp(self, piece, p, d):
        t, L, l = self.t, self.m.layers[piece.layer], piece.layer
        w, act = d @ L.down, t.act[l][p].astype(np.float64)
        each = w * act
        back = ((w * silu(t.gate[l][p].astype(np.float64))) @ L.up) * L.n2 * float(t.s2[l][p])
        best = np.argsort(-abs(each))[:12]
        return float(each.sum()), {p: back}, {"neurons": [
            {"piece": f"L{l}.N{n}", "value": float(each[n]), "act": float(act[n])} for n in best]}

    def _n(self, piece, p, d):
        t, L, l, n = self.t, self.m.layers[piece.layer], piece.layer, piece.index
        w, g = float(d @ L.down[:, n]), float(silu(np.float64(t.gate[l][p, n])))
        back = w * g * L.up[n].astype(np.float64) * L.n2 * float(t.s2[l][p])
        return w * float(t.act[l][p, n]), {p: back}, {"act": float(t.act[l][p, n])}

    def why_attention(self, piece, p, s):
        """Dlaczego głowica w miejscu p patrzy na s. Rozkład oceny przed softmax z obu stron."""
        piece = parse_piece(piece, self.cfg) if isinstance(piece, str) else piece
        if piece.kind != "H" or not 0 <= s <= p < len(self.t):
            raise ValueError("Podaj głowicę i dwa słowa, przy czym źródło nie może być późniejsze.")
        l, n1 = piece.layer, self.m.layers[piece.layer].n1.astype(np.float64)
        q, k, _, _ = (w.astype(np.float64) for w in self.m.head(l, piece.index))
        cos, sin = (x.astype(np.float64) for x in rope(self.cfg, len(self.t)))
        x, scale = self.t.resid[l].astype(np.float64), self.t.s1[l].astype(np.float64)
        qx = rotate(q @ (x[p] * scale[p] * n1), cos[p], sin[p]) / np.sqrt(self.cfg.head)
        kx = rotate(k @ (x[s] * scale[s] * n1), cos[s], sin[s])
        # Obrót jest ortogonalny, więc cofamy go zmianą znaku sinusa.
        key = (rotate(qx, cos[s], -sin[s]) @ k) * n1 * scale[s]
        query = (rotate(kx, cos[p], -sin[p]) @ q) * n1 * scale[p] / np.sqrt(self.cfg.head)
        score = float(qx @ kx)
        return {"score": score, "weight": float(self.t.attn[l][piece.index][p, s]),
                "key": self._node(score, self._split(l, True, {s: key})),
                "query": self._node(score, self._split(l, True, {p: query}))}
