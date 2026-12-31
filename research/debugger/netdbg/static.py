"""Widok samych wag, bez żadnego tekstu.

Każdy wynik liczbowy porównujemy z próbą losową: tę samą część obracamy losowo w przestrzeni stanu
i liczymy to samo dla tych samych kandydatów. Próg to największy wynik z prób z zapasem. Wynik poniżej
progu pokazujemy jako „nic nie znaleziono”. Próg mówi tylko, że zgodność nie jest przypadkowym ułożeniem
kierunków. Podobieństwo wag nie dowodzi, że części robią to samo ani że jedna wpływa na drugą.
"""

import threading

import numpy as np

from .model import Piece, parse_piece, rope, rotate, scale, silu


TRIALS = 12       # Liczba losowych obrotów.
SAMPLE = 512      # Liczba słów w próbie kopiowania.
STRONG = 0.1      # Od takiej części próby słowo musi trafić na miejsca 1–10.
DISTANCES = (1, 8, 64)


def _unit(x, axis=-1):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


def _limit(trials):
    """Próg z wyników losowych. Zapas chroni przed ogonem rozkładu maksimum."""
    trials = np.asarray(trials, np.float64)
    return float(max(trials.max(), trials.mean() + 5 * trials.std()))


def _verdict(score, limit, ranks):
    """„tak” wymaga obu miar. Sam wskaźnik często przekracza próg, choć słowo trafia daleko od czoła."""
    top = ranks["top10"] if ranks else 0.0
    verdict = ("tak" if score > limit and top >= STRONG else "slabo" if score > limit else
               "odwrotnie" if score < -limit else "nie")
    return {"score": score, "limit": limit, "verdict": verdict, "ranks": ranks}


class Static:
    def __init__(self, model):
        self.m, self.cfg = model, model.cfg
        self._cache, self._lock = {}, threading.RLock()

    def _once(self, key, make):
        with self._lock:
            if key not in self._cache:
                self._cache[key] = make()
            return self._cache[key]

    # Wspólne tabele dla wszystkich części.
    def inputs(self, layer):
        """Każde słowo słownika tak, jak widzi je warstwa: znormalizowane, bez słowa średniego.

        Warstwa 0 czyta surowe wektory słów. Następne czytają słowo już przerobione, więc dodajemy
        to, co MLP warstwy 0 dopisuje do samego słowa. Uwagi i dalszych warstw nie uwzględniamy.
        """
        def make():
            x, L, c = self.m.emb, self.m.layers[0], self.cfg
            if layer:
                y = x * scale(x, c.eps)[:, None] * L.n2
                x = x + (silu(y @ L.gate.T) * (y @ L.up.T)) @ L.down.T
            x = x * scale(x, c.eps)[:, None]
            return x - x.mean(0)
        layer = min(layer, 1)
        return self._once(("inputs", layer), make)

    def outputs(self):
        """Wektory słów na wyjściu, po końcowej normalizacji i bez słowa średniego."""
        return self._once("outputs", lambda: (self.m.emb - self.m.emb.mean(0)) * self.m.norm)

    def heads(self):
        """Dla każdej głowicy: Q, K, V razem z normalizacją wejścia i macierz zapisu O."""
        def make():
            q, k, v, o = [], [], [], []
            for l, L in enumerate(self.m.layers):
                for h in range(self.cfg.heads):
                    a, b, c, d = self.m.head(l, h)
                    q.append(a * L.n1); k.append(b * L.n1); v.append(c * L.n1); o.append(d.T)
            return {"q": np.stack(q), "k": np.stack(k), "v": np.stack(v), "o": np.stack(o)}
        return self._once("heads", make)

    def writes(self):
        """Zapis głowic: W ma te same iloczyny co pełna macierz „czytaj V, zapisz O”, ale 64 wiersze."""
        def make():
            H = self.heads()
            # O^T (V V^T) O = W^T W dla W = pierwiastek(V V^T) O.
            gram = H["v"] @ H["v"].transpose(0, 2, 1)
            s, u = np.linalg.eigh(gram.astype(np.float64))
            root = (u * np.sqrt(np.clip(s, 0, None))[:, None]) @ u.transpose(0, 2, 1)
            w = root.astype(np.float32) @ H["o"]
            return _unit(w.reshape(len(w), -1)).reshape(w.shape)
        return self._once("writes", make)

    def neurons(self):
        """Znormalizowane kierunki wszystkich neuronów: bramka, wejście, zapis."""
        def make():
            read = lambda part: _unit(np.concatenate([getattr(L, part) * L.n2 for L in self.m.layers]))
            return {"gate": read("gate"), "up": read("up"),
                    "down": _unit(np.concatenate([L.down.T for L in self.m.layers]))}
        return self._once("neurons", make)

    def _rotations(self):
        def make():
            rng = np.random.default_rng(0)
            return [np.linalg.qr(rng.standard_normal((self.cfg.width,) * 2))[0].astype(np.float32)
                    for _ in range(TRIALS)]
        return self._once("rotations", make)

    def _name(self, kind, i):
        n = self.cfg.heads if kind == "H" else self.cfg.neurons
        return str(Piece(kind, i // n, i % n))

    # Słowa.
    def words(self, direction, table, count=8):
        """Słowa o największym i najmniejszym iloczynie z kierunkiem. table to inputs(l) albo outputs()."""
        n = np.linalg.norm(direction)
        if not n:
            return {"more": [], "less": []}
        score = table @ (direction / n)
        order = np.argsort(-score)
        pick = lambda ids: [{"word": self.m.word(i), "id": int(i), "score": float(score[i])} for i in ids]
        return {"more": pick(order[:count]), "less": pick(order[::-1][:count])}

    def head_words(self, layer, head, count=3):
        """Najsilniejsze pary „gdy czyta to, zapisuje tamto” z macierzy przenoszenia głowicy."""
        H, i = self.heads(), layer * self.cfg.heads + head
        # Rozkład na niezależne kanały przez małe macierze.
        qv, rv = np.linalg.qr(H["v"][i].T)
        qo, ro = np.linalg.qr(H["o"][i].T)
        u, s, vt = np.linalg.svd(ro @ rv.T)
        total = float((s ** 2).sum())
        if not total:
            return []
        result = []
        for j in range(min(count, len(s))):
            read, write = qv @ vt[j], qo @ u[:, j]
            a, b = self.words(read, self.inputs(layer), 6), self.words(write, self.outputs(), 6)
            result.append({"share": float(s[j] ** 2 / total), "sides": [
                {"reads": a["more"], "writes": b["more"]}, {"reads": a["less"], "writes": b["less"]}]})
        return result

    # Kopiowanie i dopasowanie.
    @staticmethod
    def _sign(m):
        """Suma wartości własnych przez sumę ich modułów. 1: każde słowo wzmacnia siebie, -1: osłabia."""
        e = np.linalg.eigvals(m)
        total = np.abs(e).sum(-1)
        return np.divide(e.real.sum(-1), total, out=np.zeros_like(total), where=total > 1e-12)

    def overview(self):
        """Wskaźniki kopiowania i dopasowania dla wszystkich głowic oraz progi losowe."""
        def make():
            H, L, c = self.heads(), self.cfg.layers, self.cfg
            both = lambda x, y: np.stack([x[0].T @ y] + [x[1].T @ y] * (L > 1))
            inputs, layer = (self.inputs(0), self.inputs(1)), np.repeat(np.arange(L) > 0, c.heads).astype(int)
            IO, II = both(inputs, self.outputs()), np.stack([x.T @ x for x in inputs])
            vg, kg = H["v"] @ IO[layer], H["k"] @ II[layer]
            copy = vg @ H["o"].transpose(0, 2, 1)
            cos, sin = rope(c, max(DISTANCES) + 1)
            match = [rotate(kg.transpose(0, 2, 1), cos[d], -sin[d]).transpose(0, 2, 1)
                     @ H["q"].transpose(0, 2, 1) for d in DISTANCES]
            some = np.random.default_rng(1).permutation(len(H["o"]))[:12]
            random_copy, random_match = [], []
            for R in self._rotations():
                random_copy.append(self._sign(vg[some] @ (H["o"][some] @ R).transpose(0, 2, 1)))
                random_match.append(self._sign(kg[some] @ (H["q"][some] @ R).transpose(0, 2, 1)))
            grid = lambda x: self._sign(x).reshape(L, c.heads).tolist()
            return {"copying": grid(copy), "matching": {str(d): grid(m) for d, m in zip(DISTANCES, match)},
                    "limit_copying": _limit(np.abs(random_copy)), "limit_matching": _limit(np.abs(random_match))}
        return self._once("overview", make)

    def _ranks(self, read, left, table, right):
        """Dla próbki słów: które miejsce zajmuje to samo słowo wśród wszystkich."""
        n = min(SAMPLE, self.cfg.vocab)
        ids = np.random.default_rng(2).choice(self.cfg.vocab, n, replace=False)
        score = (read[ids] @ left) @ (table @ right).T
        if not score.any():
            return None
        own = score[np.arange(n), ids]
        place = (score > own[:, None]).sum(1) + 1
        return {"sample": n, "vocab": self.cfg.vocab, "top10": float((place <= 10).mean()),
                "median_place": float(np.median(place)), "random_top10": min(1.0, 10 / self.cfg.vocab)}

    def copying(self, layer, head):
        H, i, o = self.heads(), layer * self.cfg.heads + head, self.overview()
        s, limit = o["copying"][layer][head], o["limit_copying"]
        return _verdict(s, limit, self._ranks(self.inputs(layer), H["v"][i].T, self.outputs(), H["o"][i].T))

    def matching(self, layer, head):
        H, i, o = self.heads(), layer * self.cfg.heads + head, self.overview()
        by = {d: o["matching"][str(d)][layer][head] for d in DISTANCES}
        s, limit = by[DISTANCES[0]], o["limit_matching"]
        cos, sin = rope(self.cfg, 2)
        ranks = self._ranks(self.inputs(layer), H["q"][i].T, self.inputs(layer), rotate(H["k"][i].T, cos[1], -sin[1]))
        return _verdict(s, limit, ranks) | {"distances": {str(d): v for d, v in by.items()}}

    # Partnerzy. Siła to długość tego, co czytający widzi w zapisie, względem największej możliwej.
    def _against(self, readers, layer, later):
        """readers: nazwa -> (r, width). Porównaj z głowicami i neuronami przed albo po warstwie."""
        c, out = self.cfg, []
        rows = {name: _unit(r.reshape(1, -1)).reshape(r.shape) for name, r in readers.items()}
        W, N = self.writes(), self.neurons()
        nh, nn = c.heads, c.neurons
        span = lambda n: slice((layer + 1) * n, None) if later else slice(0, layer * n)
        for target in ("H", "N"):
            part, n = span(nh if target == "H" else nn), nh if target == "H" else nn
            offset = part.start or 0
            pool = {}
            if later:
                pool = ({p.upper(): _unit(self.heads()[p][part].reshape(-1, c.head * c.width)).reshape(-1, c.head, c.width)
                         for p in "qkv"} if target == "H" else {p: N[p][part] for p in ("gate", "up")})
            else:
                pool = {"": W[part] if target == "H" else N["down"][part]}
            found, trials = [], np.zeros(TRIALS)
            for name, r in rows.items():
                for port, cand in pool.items():
                    if not len(cand):
                        continue
                    flat = cand.reshape(-1, c.width)

                    def strength(x):
                        s = np.square(flat @ x.T).sum(-1)
                        return np.sqrt(s.reshape(len(cand), -1).sum(-1))
                    s = strength(r)
                    side = np.sign(cand @ r[0]) if target == "N" and len(r) == 1 else None
                    for i in np.argpartition(-s, min(8, len(s) - 1))[:9]:
                        found.append({"piece": self._name(target, offset + int(i)), "port": port, "mine": name,
                                      "strength": float(s[i]) * (float(side[i]) if side is not None else 1)})
                    trials = np.maximum(trials, [strength(r @ R).max() for R in self._rotations()])
            limit = _limit(trials) if found else 0.0
            found.sort(key=lambda x: -abs(x["strength"]))
            out.append({"kind": target, "limit": limit, "checked": sum(len(x) for x in pool.values()) * len(rows),
                        "best": found[0] if found else None,
                        "found": [x for x in found if abs(x["strength"]) > limit][:10]})
        return out

    def partners(self, piece):
        l, i, c = piece.layer, piece.index, self.cfg
        if piece.kind == "H":
            H, j = self.heads(), l * c.heads + i
            reads, writes = {p.upper(): H[p][j] for p in "qkv"}, {"O": self.writes()[j]}
        else:
            L = self.m.layers[l]
            reads = {"gate": L.gate[i:i + 1] * L.n2, "up": L.up[i:i + 1] * L.n2}
            writes = {"down": L.down[:, i][None]}
        return {"earlier": self._against(reads, l, False), "later": self._against(writes, l, True)}

    # Powtórki.
    def repeats(self, piece):
        return self._head_repeats(piece) if piece.kind == "H" else self._neuron_repeats(piece)

    def _head_repeats(self, piece):
        H, j = self.heads(), piece.layer * self.cfg.heads + piece.index
        result = {}
        # Iloczyn skalarny całych macierzy: przenoszenia (O V) i patrzenia (Q^T K).
        for name, a, b in (("output", "o", "v"), ("attention", "q", "k")):
            A, B = H[a], H[b]
            norm = np.sqrt(np.clip(np.einsum("nij,nij->n", A @ A.transpose(0, 2, 1), B @ B.transpose(0, 2, 1)), 0, None))

            def similarity(x, y):
                s = np.einsum("nij,nij->n", x @ A.transpose(0, 2, 1), y @ B.transpose(0, 2, 1))
                return np.divide(s, norm * norm[j], out=np.zeros_like(s), where=norm * norm[j] > 0)
            s = similarity(A[j], B[j])
            other = np.arange(len(s)) != j
            limit = _limit([np.abs(similarity(A[j] @ R, B[j]))[other].max() for R in self._rotations()])
            s[j] = 0
            order = np.argsort(-np.abs(s))[:6]
            result[name] = {"limit": limit, "checked": len(s) - 1,
                            "best": {"piece": self._name("H", int(order[0])), "strength": float(s[order[0]])},
                            "found": [{"piece": self._name("H", int(i)), "strength": float(s[i])}
                                      for i in order if abs(s[i]) > limit]}
        return result

    def _neuron_repeats(self, piece):
        N, j = self.neurons(), piece.layer * self.cfg.neurons + piece.index
        cos = {k: N[k] @ N[k][j] for k in N}

        def both(g, u, d):
            # Zmiana znaku jednocześnie w up i down nie zmienia działania neuronu.
            return np.where(np.sign(u) == np.sign(d), np.clip(np.minimum(g, np.minimum(np.abs(u), np.abs(d))), 0, None), 0)
        limits = {k: _limit([np.abs(np.delete(N[k] @ (N[k][j] @ R), j)).max() for R in self._rotations()]) for k in N}
        result = {}
        for name, s, limit in (("whole", both(*(cos[k] for k in ("gate", "up", "down"))), min(limits.values())),
                               ("output", cos["down"].copy(), limits["down"])):
            s[j] = 0
            order = np.argsort(-np.abs(s))[:6]
            row = lambda i: {"piece": self._name("N", int(i)), "strength": float(s[i]),
                             **{k: float(cos[k][i]) for k in cos}}
            result[name] = {"limit": limit, "checked": len(s) - 1, "best": row(order[0]),
                            "found": [row(i) for i in order if abs(s[i]) > limit]}
        return result

    # Cały widok jednej części.
    def view(self, piece):
        piece = parse_piece(piece, self.cfg) if isinstance(piece, str) else piece
        return self._once(("view", piece), lambda: self._view(piece))

    def _view(self, piece):
        c, l, i = self.cfg, piece.layer, piece.index
        result = {"piece": str(piece), "kind": piece.kind}
        if piece.kind in "QO" and len(piece.kind) == 1:
            piece = Piece("H", l, i)
            result["part_of"] = [str(piece)]
        if piece.kind in ("K", "V"):
            result["part_of"] = [str(Piece("H", l, h)) for h in range(c.heads) if self.m.group(h) == i]
            w = getattr(self.m.layers[l], piece.kind.lower())[i * c.head:(i + 1) * c.head] * self.m.layers[l].n1
            _, s, vt = np.linalg.svd(w, full_matrices=False)
            total = float((s ** 2).sum())
            result["reads"] = [{"share": float(s[j] ** 2 / total), **self.words(vt[j], self.inputs(l), 6)}
                               for j in range(3)] if total else []
            result["numbers"] = {"norm": float(np.linalg.norm(w)), "shape": list(w.shape)}
            return result
        if piece.kind == "H":
            q, k, v, o = self.m.head(l, i)
            result |= {"numbers": {"norm_q": float(np.linalg.norm(q)), "norm_k": float(np.linalg.norm(k)),
                                   "norm_v": float(np.linalg.norm(v)), "norm_o": float(np.linalg.norm(o)),
                                   "group": self.m.group(i),
                                   "sharing": [str(Piece("H", l, h)) for h in range(c.heads)
                                               if h != i and self.m.group(h) == self.m.group(i)]},
                       "channels": self.head_words(l, i), "copying": self.copying(l, i),
                       "matching": self.matching(l, i)}
        elif piece.kind == "N":
            L = self.m.layers[l]
            g, u, d = L.gate[i], L.up[i], L.down[:, i]
            result |= {"numbers": {"norm_gate": float(np.linalg.norm(g)), "norm_up": float(np.linalg.norm(u)),
                                   "norm_down": float(np.linalg.norm(d)),
                                   "gate_up": float(_unit(g * L.n2) @ _unit(u * L.n2))},
                       "gate": self.words(g * L.n2, self.inputs(l)), "up": self.words(u * L.n2, self.inputs(l)),
                       "down": self.words(d, self.outputs())}
        else:
            if piece.kind in ("MLP", "gate", "up", "down"):
                L = self.m.layers[l]
                size = np.linalg.norm(L.down, axis=0) * np.linalg.norm(L.up * L.n2, axis=1)
                result["biggest"] = [{"piece": str(Piece("N", l, int(n))), "strength": float(size[n])}
                                     for n in np.argsort(-size)[:12]]
            return result
        return result | {"partners": self.partners(piece), "repeats": self.repeats(piece)}
