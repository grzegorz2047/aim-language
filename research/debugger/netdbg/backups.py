"""Zapas: części, których wyłączenie prawie nie szkodzi, bo ich pracę przejmują inne.

Zwykła mapa wyłącza części pojedynczo i mierzy pary tylko najsilniejszych, więc dobry zapas omija. Tutaj:

1. Wyłączamy osobno każdą część i w tym samym przebiegu patrzymy, które inne zaczęły dopisywać do odpowiedzi więcej.
2. Dokładamy tę, która wzrosła najbardziej, i patrzymy znowu. Tak powstaje łańcuch: zapas, zapas zapasu i tak dalej.
3. Z łańcucha wyrzucamy części, bez których wynik jest taki sam. Zostaje zestaw, w którym każda jest potrzebna.
4. Zestaw mierzymy na innych tekstach niż te, na których go znaleziono.

Przewaga to logit właściwego słowa minus logarytm sumy exp logitów pozostałych. Niezależne wkłady dodają się w niej, a w natach nie:
gdy sieć jest pewna, dwie niezależne części razem szkodzą w natach dużo bardziej niż osobno. Zestaw musi więc mieć dodatek w przewadze,
a gdy ma go tylko w natach, pisze o tym measure. Rodzaj zależy od tego, co części robią, a nie od dodatku:
    zapas czynny   gdy reszta zestawu nie działa, któraś część dopisuje wyraźnie więcej niż zwykle
    równoległe     każda robi zawsze swoje, a sieci wystarcza jedna

Domyślnie wyłączamy zerem. Średni wynik części może nadal nieść znak „zrobione”, na który czeka zapas, i wtedy zapas się nie budzi.
Czego nie widać: zapasu, który nie pisze wprost do odpowiedzi, tylko podaje coś dalszym częściom. Brak znaleziska nie dowodzi braku zapasu.
"""

from itertools import combinations
import time

import numpy as np

from .batch import Batch, multiply
from .causes import BIG, FIT_SEED, MAX_TEXTS, MEASURES, METHODS, Stopped, _Work, code_version, numbers
from .model import FILES, REVISION, Piece, scale

CODE = ("backups.py", "batch.py", "causes.py", "model.py")
STARTS = 12        # Od tylu części zaczynamy łańcuchy, licząc od największego przejęcia.
QUIET = 8          # Tyle części o dużym wkładzie i małym skutku sprawdzamy w parach.
MAX_SET = 5        # Największy łańcuch przed wyrzuceniem zbędnych części.
SPLIT = 8          # Od tylu tekstów połowa służy do szukania, a druga do sprawdzenia.
MORE = 0.5         # O taką część zwykłego dopisku musi wzrosnąć praca części, żeby zapas nazwać czynnym. To umowa.
SURE = 2           # Tyle błędów standardowych musi dzielić średni dodatek od zera na tekstach sprawdzających.
KINDS = {"czynny": "zapas czynny", "rownolegle": "równoległe"}
SCORES = {"przewaga": "logit właściwego słowa minus logarytm sumy exp pozostałych", "naty": "wzrost błędu, widać go tylko dlatego, że sieć jest bardzo pewna"}


class Backups:
    def __init__(self, causes):
        self.c, self.m, self.cfg, self.b = causes, causes.m, causes.cfg, Batch(causes.m)
        self.pieces, self.at = causes.pieces, {p: n for n, p in enumerate(causes.pieces)}

    def look(self, clean, places, off):
        """Przewaga w każdym miejscu oraz to, ile każda część dopisała wprost: dwie tablice [części, miejsca].

        Druga tablica liczy głowice tak, jakby skala wejścia ich warstwy się nie zmieniła. Po wyłączeniu jednej części stan jest
        mniejszy, więc normalizacja wzmacnia wejście wszystkich dalszych, choć robią one to samo co zwykle.

        Dopisek liczymy względem średniej wszystkich słów i zawsze w skali sieci bez zmian. Inaczej samo
        zmniejszenie stanu po wyłączeniu udawałoby wzrost wszystkich pozostałych części.
        """
        c, m, (b, i, target) = self.cfg, self.m, places
        d = ((m.emb[target] - m.emb.mean(0)) * m.norm * scale(clean.last[b, i], c.eps)[:, None]).astype(np.float64)
        wrote, same, first = np.empty((len(self.pieces), len(b))), np.empty((len(self.pieces), len(b))), min((p.layer for p in off), default=c.layers)
        x = clean.resid[first] if first < c.layers else clean.last
        for l in range(c.layers):
            z, block, touched = clean.z[l], Piece("MLP", l), {p.index: v for p, v in off.items() if p.kind == "H" and p.layer == l}
            steady = None
            if l > first:
                a, z = self.b.attention(l, x)
                v = multiply(x * scale(clean.resid[l], c.eps)[..., None] * m.layers[l].n1, m.layers[l].v)
                v = v.reshape(*x.shape[:2], c.groups, c.head)[:, :, self.b.groups]
                steady = np.einsum("nht,nthd->nhd", a[b, :, i], v[b])
            if touched:
                z = z.copy()
                for h, v in touched.items():
                    z[:, h] = 0 if v is None else v
                    if steady is not None:
                        steady[:, h] = z[b, h, i]
            if l >= first:
                x = x + self.b.join(l, z)
            out = clean.mlp[l] if l < first else self.b.mlp(l, x) if block not in off else \
                np.zeros_like(x) if off[block] is None else np.broadcast_to(off[block], x.shape)
            if l >= first:
                x = x + out
            ways = (d @ m.layers[l].o).reshape(len(b), c.heads, c.head)
            start = self.at[Piece("H", l, 0)]
            wrote[start:start + c.heads] = np.einsum("nhd,nhd->hn", ways, z[b, :, i])
            same[start:start + c.heads] = wrote[start:start + c.heads] if steady is None else np.einsum("nhd,nhd->hn", ways, steady)
            wrote[self.at[block]] = same[self.at[block]] = np.einsum("nd,nd->n", d, out[b, i])
        return self._ahead(x, places), wrote, same

    def _ahead(self, x, places):
        b, i, target = places
        y = x[b, i]
        logits = ((y * scale(y, self.cfg.eps)[:, None] * self.m.norm) @ self.m.emb.T).astype(np.float64)
        row = np.arange(len(y))
        right = logits[row, target]
        logits[row, target] = -np.inf
        top = logits.max(-1)
        return right - top - np.log(np.exp(logits - top[:, None]).sum(-1))

    def run(self, rows, texts=None, kind="zdania", source=None, measure=None, method="zero", pos=-1, target=None, starts=(),
            fixed=(), sets=(), progress=None, stopped=lambda: False):
        measure = measure or ("powtorka" if kind == "ciagi" else "odpowiedz")
        if method not in METHODS or measure not in MEASURES or kind not in ("zdania", "ciagi"):
            raise ValueError(f"Wyłączanie: {', '.join(METHODS)}. Pomiar: {', '.join(MEASURES)}.")
        if fixed or sets:
            raise ValueError("Szukanie zapasu nie przyjmuje części stale wyłączonych ani własnych zestawów. Do tego służy mapa.")
        if not 1 <= len(rows) <= MAX_TEXTS:
            raise ValueError(f"Szukanie przyjmuje od 1 do {MAX_TEXTS} tekstów, a jest {len(rows)}.")
        if target is not None and not 0 <= target < self.cfg.vocab or any(not 0 <= i < self.cfg.vocab for r in rows for i in r):
            raise ValueError("Numer tokenu spoza słownika.")
        starts, began = self.c._parts(starts), time.time()
        every = range(len(rows))
        find, check = (every[::2], every[1::2]) if len(rows) >= SPLIT else (every, ())
        first = 1 if kind == "ciagi" or (source or {}).get("chat") else 0

        def work(which):
            return _Look(self, [list(rows[n]) for n in which], kind, measure, method, pos, target, first, stopped, tell)
        count = [0, len(self.pieces)]

        def tell(stage):
            count[0] += 1
            count[1] = max(count)
            (progress or (lambda *a: None))(*count, stage)
        look, proof = work(find), work(check) if check else None
        if proof:
            proof.proof = True
        out = {"parts": [], "sets": [], "broken": False, "left_out": 0}
        try:
            self._search(look, proof, starts, out, count)
        except Stopped:
            out["broken"] = True
        notes = []
        if out["broken"]:
            notes.append("Przerwane. Lista zestawów jest niepełna.")
        if not check:
            notes.append(f"Tekstów jest mniej niż {SPLIT}, więc zestawów nie sprawdzono na innych tekstach.")
        if out["left_out"]:
            notes.append(f"Łańcuchy zaczęto od {STARTS} części o największym przejęciu. Pominięte początki: {out['left_out']}. Można je wskazać przez --od.")
        if method == "srednia":
            notes.append("Wyłączanie średnią może nie obudzić zapasu czynnego. Porównaj z wyłączaniem zerem.")
        if kind == "ciagi" and method == "srednia" and (source or {}).get("seed") == FIT_SEED:
            notes.append("Średnia pochodzi z ciągów o tym samym ziarnie, więc skutki mogą być trochę zaniżone.")
        files = getattr(self.m, "files", None)
        return {"format": "zapas 1", "model": self.m.name, "revision": REVISION if files == FILES else None, "files": files, "code": code_version(CODE),
                "kind": kind, "source": source or {}, "texts": [{"text": texts[n] if texts else None, "ids": list(map(int, r))} for n, r in enumerate(rows)],
                "measure": measure, "measure_text": MEASURES[measure], "pos": pos, "target": target, "method": method, "method_text": METHODS[method],
                "mean": look.about, "limits": {"big": BIG, "starts": STARTS, "quiet": QUIET, "max_set": MAX_SET, "split": SPLIT, "sure": SURE},
                "found_on": list(find), "checked_on": list(check), "starts": [str(p) for p in starts], "notes": notes,
                "parts": out["parts"], "sets": out["sets"], "stopped": out["broken"], "runs": count[0], "seconds": round(time.time() - began, 1)}

    def _search(self, look, proof, starts, out, count):
        pieces = self.pieces
        look.add([(p,) for p in pieces], "każda część osobno")
        rise = {p: look.wrote[(p,)] - look.wrote[()] for p in pieces}
        for p in pieces:
            rise[p][self.at[p]] = -np.inf
        for p in pieces:
            best = int(rise[p].argmax())
            more = float(rise[p][best])
            out["parts"].append({"piece": str(p), "effect": look.nats((p,)), "ahead": look.ahead((p,)), "share": float(look.wrote[()][self.at[p]]),
                                 "takes_over": str(pieces[best]) if more >= BIG else None, "rise": more if more >= BIG else None})
        able = sorted((p for p in pieces if rise[p].max() >= BIG), key=lambda p: -rise[p].max())
        if not starts:
            starts, out["left_out"] = able[:STARTS], max(0, len(able) - STARTS)
        quiet = sorted((p for p in pieces if look.wrote[()][self.at[p]] >= BIG > look.nats((p,))), key=lambda p: -look.wrote[()][self.at[p]])[:QUIET]
        # Liczba przebiegów zależy od wyników. Podajemy górną granicę tego, co już wiadomo.
        count[1] = count[0] + len(starts) * MAX_SET + len(quiet) * (len(quiet) - 1) // 2
        seen = set()
        for p in starts:
            s = self._grow(look, p)
            self._keep(look, proof, s, seen, out)
        for s in combinations(quiet, 2):
            self._keep(look, proof, s, seen, out)
        order = {"potwierdzony": 0, "bez sprawdzenia": 1, "niepotwierdzony": 2}
        out["sets"].sort(key=lambda x: (order[x["status"]], x["kind"] != "czynny", -x["found"]["extra"]))

    def _grow(self, look, start):
        s = (start,)
        while len(s) < MAX_SET:
            look.add([s], "łańcuchy zapasu")
            more = look.wrote[self._key(s)] - look.wrote[()]
            more[[self.at[p] for p in s]] = -np.inf
            if more.max() < BIG:
                break
            s += (self.pieces[int(more.argmax())],)
        return s

    def _key(self, s):
        return tuple(sorted(s, key=self.at.get))

    def _keep(self, look, proof, s, seen, out):
        """Wyrzuć zbędne części, oceń zestaw i sprawdź go na drugiej połowie tekstów."""
        for score in SCORES:
            small = self._reduce(look, s, score)
            if len(small) < 2 or small in seen:
                if len(small) >= 2:
                    return
                continue
            found = self._judge(look, small, score)
            if not found["good"]:
                continue
            seen.add(small)
            checked = self._judge(proof, small, score) if proof else None
            status = "bez sprawdzenia" if checked is None else "potwierdzony" if checked["good"] and checked["sure"] else "niepotwierdzony"
            out["sets"].append({"pieces": [str(p) for p in small], "kind": found["kind"], "measure": score, "status": status, "found": found, "checked": checked})
            return

    def _reduce(self, look, s, score):
        s = self._key(s)
        while len(s) >= 2:
            rest = [tuple(p for p in s if p != q) for q in s]
            look.add([s, *rest], "wyrzucanie zbędnych części")
            need = [float((look.score(s, score) - look.score(r, score)).mean()) for r in rest]
            worst = int(np.argmin(need))
            if need[worst] >= BIG:
                break
            s = rest[worst]
        return s

    def _judge(self, look, s, score):
        """Dla każdej części: ile kosztuje jej brak, gdy reszta zestawu działa (alone) i gdy nie działa (need)."""
        rest = [tuple(p for p in s if p != q) for q in s]
        look.add([s, *rest, *((p,) for p in s)], "sprawdzenie na innych tekstach" if look.proof else "ocena zestawu")
        members, good, sure, extra, active = [], True, True, np.inf, False
        for p, r in zip(s, rest):
            need, alone = look.score(s, score) - look.score(r, score), look.score((p,), score)
            d = need - alone
            mean, error = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None
            good &= bool(need.mean() >= BIG and mean >= BIG and (score == "przewaga" or look.nats((p,)) < BIG))
            sure &= error is not None and mean > SURE * error
            extra = min(extra, mean)
            usual, without = (float(look.same[self._key(x)][self.at[p]]) for x in ((), r))
            active |= without - usual >= max(BIG, MORE * abs(usual))
            members.append({"piece": str(p), "alone": float(alone.mean()), "need": float(need.mean()),
                            "covered": float(1 - alone.mean() / need.mean()) if need.mean() > 0 else None, "extra": mean, "usual": usual, "without": without, "error": error, "values": numbers(d)})
        return {"kind": "czynny" if active else "rownolegle", "good": good, "sure": sure, "extra": float(extra), "together": float(look.score(s, score).mean()), "together_nats": look.nats(s),
                "n": len(look.rows), "members": members}


class _Look(_Work):
    """Pomiary na jednej części tekstów. Każdy zestaw liczymy raz."""

    def __init__(self, owner, rows, kind, measure, method, pos, target, start, stopped, tell):
        super().__init__(owner.c, rows, kind, measure, method, (), pos, target, start, None, stopped)
        self.o, self.tell, self.proof, self.got, self.wrote, self.same = owner, tell, False, {}, {}, {}   # proof: teksty sprawdzające

    def add(self, sets, stage):
        sets = list(dict.fromkeys(self.o._key(s) for s in sets if self.o._key(s) not in self.got))
        if () not in self.got:
            sets = [(), *sets]
        if not sets:
            return
        new = {s: (np.empty(len(self.rows)), np.empty(len(self.rows)), *np.zeros((2, len(self.o.pieces)))) for s in sets}
        for k, which in enumerate(self.blocks):
            clean, places = self.block(k)
            b = places[0]
            size = np.bincount(b)
            for s in sets:
                if self.stopped():
                    raise Stopped
                ahead, *wrote = self.o.look(clean, places, self.off(s, clean.ids.shape[1]))
                new[s][0][which] = np.bincount(b, ahead) / size
                new[s][1][which] = np.bincount(b, np.logaddexp(0, -ahead)) / size
                for total, w in zip(new[s][2:], wrote):
                    total += (w / size[b]).sum(1) / len(self.rows)
                if s and k == len(self.blocks) - 1:
                    self.tell(stage)
        for s, (ahead, loss, wrote, same) in new.items():
            self.got[s], self.wrote[s], self.same[s] = (ahead, loss), wrote, same

    def score(self, s, name):
        """Strata po wyłączeniu zestawu w każdym tekście: w przewadze albo w natach."""
        s = self.o._key(s)
        return self.got[()][0] - self.got[s][0] if name == "przewaga" else self.got[s][1] - self.got[()][1]

    def nats(self, s):
        return float(self.score(s, "naty").mean())

    def ahead(self, s):
        return float(self.score(s, "przewaga").mean())
