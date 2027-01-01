"""Zapas: części, których wyłączenie prawie nie szkodzi, bo ich pracę przejmują inne.

Zwykła mapa wyłącza części pojedynczo i mierzy pary tylko najsilniejszych, więc dobry zapas omija. Tutaj:

1. Wyłączamy osobno każdą część i w tym samym przebiegu patrzymy, które inne zaczęły dopisywać do odpowiedzi więcej.
2. Dokładamy tę, która wzrosła najbardziej, i patrzymy znowu. Tak powstaje łańcuch: zapas, zapas zapasu i tak dalej.
3. Z łańcucha wyrzucamy części, bez których wynik jest taki sam. Zostaje zestaw, w którym każda jest potrzebna.
4. Zestaw mierzymy na innych tekstach niż te, na których go znaleziono.

Przewaga to logit właściwego słowa minus logarytm sumy exp logitów pozostałych. Liczymy w niej, a nie w natach, bo gdy sieć jest
pewna, dwie niezależne części razem szkodzą w natach dużo bardziej niż osobno. Przewaga też nie dodaje się dokładnie: końcowa
normalizacja sprawia, że dwie części piszące to samo słowo trochę się pokrywają. Dlatego sam dodatek nie wystarcza. Reszta zestawu
musi jeszcze pokrywać dużą część straty każdej części (COVER). Rodzaj zależy od tego, co części robią:
    zapas czynny   gdy reszty zestawu brakuje, któraś część dopisuje co najmniej o połowę więcej niż zwykle
    równoległe     każda robi zawsze swoje, a reszta prawie wystarcza

Zmiana musi być widoczna w tę samą stronę przy dwóch skalach wejścia: prawdziwej i z sieci bez zmian. Liczy się bliższa zera. Gdy skale się
nie zgadzają, przyjmujemy brak zmiany. Każda skala osobno potrafi zmyślić:
    prawdziwa      gdy stan po wyłączeniu maleje, normalizacja wzmacnia wejście wszystkich dalszych części
    bez zmian      gdy stan rośnie, bo wyłączona część coś w nim znosiła, dalsze części dostają wejście wiele razy za duże
Dwie skale nie wykryją wzmocnienia, które dociera do części przez inną, wcześniej wzmocnioną część: jej wejście naprawdę wtedy rośnie.

Domyślnie wyłączamy zerem. Średni wynik części może nadal nieść znak „zrobione”, na który czeka zapas, i wtedy zapas się nie budzi.
Czego nie widać: zapasu, który nie pisze wprost do odpowiedzi, tylko podaje coś dalszym częściom. Brak znaleziska nie dowodzi braku zapasu.
"""

from itertools import combinations
import time

import numpy as np

from .batch import Batch, multiply
from .causes import BIG, FIT_SEED, MAX_TEXTS, MEASURES, METHODS, Stopped, _Work, code_version, numbers
from .model import FILES, REVISION, Piece, rope, rotate, scale, silu, softmax

CODE = ("backups.py", "batch.py", "causes.py", "model.py")
STARTS = 12        # Od tylu części zaczynamy łańcuchy, licząc od największego przejęcia.
QUIET = 8          # Tyle części o dużym wkładzie i małym skutku sprawdzamy razem i w parach.
MAX_SET = 5        # Największy łańcuch przed wyrzuceniem zbędnych części.
SPLIT = 8          # Od tylu tekstów połowa służy do szukania, a druga do sprawdzenia.
MORE = 0.5         # O taką część zwykłego dopisku musi wzrosnąć praca części, żeby zapas nazwać czynnym. To umowa.
COVER = {"czynny": 0.5, "rownolegle": 0.75}   # Tyle straty każdej części musi pokrywać reszta zestawu. To umowa.
SURE = 2           # Tyle błędów standardowych musi dzielić średni dodatek od zera na tekstach sprawdzających.
KINDS = {"czynny": "zapas czynny", "rownolegle": "równoległe", "niepewny": "rodzaj niepewny"}
SPLIT_SEED = 0     # Ziarno podziału tekstów na połowy.


class Backups:
    def __init__(self, causes):
        self.c, self.m, self.cfg, self.b = causes, causes.m, causes.cfg, Batch(causes.m)
        self.pieces, self.at = causes.pieces, {p: n for n, p in enumerate(causes.pieces)}

    def look(self, clean, places, off):
        """Przewaga w każdym miejscu oraz to, ile każda część dopisała wprost: dwie tablice [części, miejsca].

        Druga tablica służy do szukania wzrostu. Każdy dopisek liczymy na tym samym zmienionym stanie dwa razy: z prawdziwą skalą wejścia
        i ze skalą z sieci bez zmian. W każdym miejscu zostaje ten bliższy zwykłemu, a zwykły, gdy jeden jest większy od niego, a drugi mniejszy.

        Dopisek liczymy względem średniej wszystkich słów i zawsze w skali sieci bez zmian. Inaczej samo
        zmniejszenie stanu po wyłączeniu udawałoby wzrost wszystkich pozostałych części.
        """
        c, m, (b, i, target) = self.cfg, self.m, places
        d = ((m.emb[target] - m.emb.mean(0)) * m.norm * scale(clean.last[b, i], c.eps)[:, None]).astype(np.float64)
        (wrote, same, usual), first = np.empty((3, len(self.pieces), len(b))), min((p.layer for p in off), default=c.layers)
        x = clean.resid[first] if first < c.layers else clean.last
        for l in range(c.layers):
            z, block, touched = clean.z[l], Piece("MLP", l), {p.index: v for p, v in off.items() if p.kind == "H" and p.layer == l}
            held = z
            if l > first:
                z, held = self.b.attention(l, x)[1], self._attention(l, x, scale(clean.resid[l], c.eps))
            if touched:
                z, held = z.copy(), held.copy()
                for h, v in touched.items():
                    z[:, h] = held[:, h] = 0 if v is None else v
            if l >= first:
                x = x + self.b.join(l, z)
            if l < first:
                out = kept = clean.mlp[l]
            elif block in off:
                out = kept = np.zeros_like(x) if off[block] is None else np.broadcast_to(off[block], x.shape)
            else:
                out, kept = self.b.mlp(l, x), self._mlp(l, x, scale(clean.mid[l], c.eps))
            if l >= first:
                x = x + out
            ways = (d @ m.layers[l].o).reshape(len(b), c.heads, c.head)
            start = self.at[Piece("H", l, 0)]
            for table, heads, mlp in ((wrote, z, out), (same, held, kept), (usual, clean.z[l], clean.mlp[l])):
                table[start:start + c.heads] = np.einsum("nhd,nhd->hn", ways, heads[b, :, i])
                table[self.at[block]] = np.einsum("nd,nd->n", d, mlp[b, i])
        near = np.where(np.abs(wrote - usual) < np.abs(same - usual), wrote, same)
        return self._ahead(x, places), wrote, np.where((wrote > usual) == (same > usual), near, usual)

    def _attention(self, layer, x, size):
        """Wyniki głowic jak w Batch.attention, ale z podaną skalą wejścia."""
        L, c = self.m.layers[layer], self.cfg
        n, T, _ = x.shape
        y = x * size[..., None] * L.n1
        cos, sin = rope(c, T)
        q, k, v = (multiply(y, w).reshape(n, T, count, c.head).transpose(0, 2, 1, 3) for w, count in ((L.q, c.heads), (L.k, c.groups), (L.v, c.groups)))
        scores = rotate(q, cos, sin) @ rotate(k, cos, sin)[:, self.b.groups].swapaxes(-1, -2) / np.float32(np.sqrt(c.head))
        scores[..., ~np.tri(T, dtype=bool)] = -np.inf
        return softmax(scores) @ v[:, self.b.groups]

    def _mlp(self, layer, x, size):
        """Wynik bloku jak w Batch.mlp, ale z podaną skalą wejścia."""
        L = self.m.layers[layer]
        y = x * size[..., None] * L.n2
        return multiply(silu(multiply(y, L.gate)) * multiply(y, L.up), L.down)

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
        find, check, copies = self._halves(rows)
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
        out = {"parts": [], "sets": [], "broken": False, "left_out": 0, "quiet_out": 0}
        try:
            self._search(look, proof, starts, out, count)
        except Stopped:
            out["broken"] = True
        self._tidy(out)
        notes = []
        if out["broken"]:
            notes.append("Przerwane. Lista zestawów jest niepełna.")
        if not check:
            notes.append(f"Różnych tekstów jest mniej niż {SPLIT}, więc zestawów nie sprawdzono na innych tekstach.")
        if copies:
            notes.append(f"Powtórzone teksty: {copies}. Kopie trafiają do tej samej połowy.")
        if out["quiet_out"]:
            notes.append(f"Zapas bez widocznego przejęcia sprawdzono tylko wśród {QUIET} części o największym wkładzie i małym skutku. Pominięte części: {out['quiet_out']}.")
        if out["left_out"]:
            notes.append(f"Łańcuchy zaczęto od {STARTS} części o największym przejęciu. Pominięte początki: {out['left_out']}. Można je wskazać przez --od.")
        if method == "srednia":
            notes.append("Wyłączanie średnią może nie obudzić zapasu czynnego. Porównaj z wyłączaniem zerem.")
        if kind == "ciagi" and method == "srednia" and (source or {}).get("seed") == FIT_SEED:
            notes.append("Średnia pochodzi z ciągów o tym samym ziarnie, więc skutki mogą być trochę zaniżone.")
        files = getattr(self.m, "files", None)
        return {"format": "zapas 1.1", "model": self.m.name, "revision": REVISION if files == FILES else None, "files": files, "code": code_version(CODE),
                "kind": kind, "source": source or {}, "texts": [{"text": texts[n] if texts else None, "ids": list(map(int, r))} for n, r in enumerate(rows)],
                "measure": measure, "measure_text": MEASURES[measure], "pos": pos, "target": target, "method": method, "method_text": METHODS[method],
                "mean": look.about, "limits": {"big": BIG, "starts": STARTS, "quiet": QUIET, "max_set": MAX_SET, "split": SPLIT, "sure": SURE, "more": MORE, "cover": COVER, "split_seed": SPLIT_SEED},
                "found_on": list(find), "checked_on": list(check), "starts": [str(p) for p in starts], "notes": notes,
                "parts": out["parts"], "sets": out["sets"], "stopped": out["broken"], "runs": count[0], "seconds": round(time.time() - began, 1)}

    def _halves(self, rows):
        """Losowy podział różnych tekstów na połowę do szukania i do sprawdzenia. Kopie tego samego tekstu zostają razem."""
        groups = {}
        for n, r in enumerate(rows):
            groups.setdefault(tuple(map(int, r)), []).append(n)
        groups, copies = list(groups.values()), len(rows) - len(groups)
        if len(groups) < SPLIT:
            return list(range(len(rows))), [], copies
        order = np.random.Generator(np.random.PCG64(SPLIT_SEED)).permutation(len(groups))
        half = (len(groups) + 1) // 2
        return *(sorted(n for g in part for n in groups[g]) for part in (order[:half], order[half:])), copies

    def _tidy(self, out):
        """Zostaw największy potwierdzony zestaw, a nie także jego kawałki. Niepotwierdzony znika, gdy jego kawałek się potwierdził."""
        sets = [(set(x["pieces"]), x["status"] != "niepotwierdzony", x) for x in out["sets"]]
        order = {"potwierdzony": 0, "bez sprawdzenia": 1, "niepotwierdzony": 2}
        kept = [x for s, sure, x in sets if not any(well and (s < t or not sure and t < s) for t, well, _ in sets)]
        out["sets"] = sorted(kept, key=lambda x: (order[x["status"]], x["kind"] != "czynny", -x["found"]["extra"]))

    def _search(self, look, proof, starts, out, count):
        pieces = self.pieces
        look.add([(p,) for p in pieces], "każda część osobno")
        rise = {p: look.same[(p,)] - look.same[()] for p in pieces}
        for p in pieces:
            rise[p][self.at[p]] = -np.inf
        for p in pieces:
            best = int(rise[p].argmax())
            more = float(rise[p][best])
            out["parts"].append({"piece": str(p), "effect": look.nats((p,)), "ahead": look.ahead((p,)), "share": float(look.wrote[()][self.at[p]]),
                                 "takes_over": str(pieces[best]) if more >= BIG else None, "rise": more if more >= BIG else None})
        able = sorted((p for p in pieces if rise[p].max() >= BIG), key=lambda p: -rise[p].max())
        given = bool(starts)
        if not starts:
            starts, out["left_out"] = able[:STARTS], max(0, len(able) - STARTS)
        # Część, która robi to samo co inne, dużo pisze, a jej brak kosztuje mało wobec braku wszystkich piszących naraz.
        writes = [p for p in pieces if look.wrote[()][self.at[p]] >= BIG]
        look.add([tuple(writes)], "części piszące naraz")
        limit = (1 - COVER["rownolegle"]) * look.ahead(writes)
        quiet = sorted((p for p in writes if abs(look.ahead((p,))) <= limit), key=lambda p: (not given or p not in starts, -look.wrote[()][self.at[p]]))
        out["quiet_out"], quiet = max(0, len(quiet) - QUIET), quiet[:QUIET]
        pairs = [s for s in combinations(quiet, 2) if not given or set(s) & set(starts)]
        groups = [quiet] if len(quiet) > 2 and (not given or set(quiet) & set(starts)) else []
        # Liczba przebiegów zależy od wyników. Podajemy górną granicę tego, co już wiadomo.
        count[1] = count[0] + len(starts) * MAX_SET + len(pairs) + len(groups) * QUIET
        seen = set()
        for p in starts:
            s = self._grow(look, p)
            self._keep(look, proof, s, seen, out)
        for s in groups + pairs:
            self._keep(look, proof, s, seen, out)

    def _grow(self, look, start):
        s = (start,)
        while len(s) < MAX_SET:
            look.add([s], "łańcuchy zapasu")
            more = look.same[self._key(s)] - look.same[()]
            more[[self.at[p] for p in s]] = -np.inf
            if more.max() < BIG:
                break
            s += (self.pieces[int(more.argmax())],)
        return s

    def _key(self, s):
        return tuple(sorted(s, key=self.at.get))

    def _keep(self, look, proof, s, seen, out):
        """Wyrzuć zbędne części, oceń zestaw i sprawdź go na drugiej połowie tekstów.

        Gdy zestaw nie przechodzi, próbujemy bez najsłabszej części. Inaczej jedna przypadkowa zasłoniłaby prawdziwy zapas.
        Którą wyrzucić, decydują tylko teksty, na których szukamy.
        """
        s, failed = self._reduce(look, s), None
        while len(s) >= 2 and s not in seen:
            seen.add(s)
            found = self._judge(look, s)
            if found["good"]:
                checked = self._judge(proof, s) if proof else None
                status = "bez sprawdzenia" if checked is None else "potwierdzony" if checked["good"] and checked["sure"] else "niepotwierdzony"
                kind = found["kind"] if checked is None or checked["kind"] == found["kind"] else "niepewny"
                one = {"pieces": [str(p) for p in s], "kind": kind, "status": status, "found": found, "checked": checked}
                if status != "niepotwierdzony":
                    out["sets"].append(one)
                    return
                failed = failed or one
            weak = int(np.argmin([x["extra"] for x in found["members"]]))
            s = self._reduce(look, s[:weak] + s[weak + 1:])
        if failed:
            out["sets"].append(failed)

    def _reduce(self, look, s):
        s = self._key(s)
        while len(s) >= 2:
            rest = [tuple(p for p in s if p != q) for q in s]
            look.add([s, *rest], "wyrzucanie zbędnych części")
            need = [look.ahead(s) - look.ahead(r) for r in rest]
            worst = int(np.argmin(need))
            if need[worst] >= BIG:
                break
            s = rest[worst]
        return s

    def _judge(self, look, s):
        """Dla każdej części: ile kosztuje jej brak, gdy reszta zestawu działa (alone) i gdy nie działa (need)."""
        rest = [tuple(p for p in s if p != q) for q in s]
        look.add([s, *rest, *((p,) for p in s)], "sprawdzenie na innych tekstach" if look.proof else "ocena zestawu")
        members, sure, active = [], True, False
        for p, r in zip(s, rest):
            need, alone = look.lost(s) - look.lost(r), look.lost((p,))
            d = need - alone
            mean, error = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None
            sure &= error is not None and mean > SURE * error
            usual, without = (float(look.same[self._key(x)][self.at[p]]) for x in ((), r))
            active |= without - usual >= max(BIG, MORE * abs(usual))
            members.append({"piece": str(p), "alone": float(alone.mean()), "need": float(need.mean()),
                            "covered": float(1 - alone.mean() / need.mean()) if need.mean() > 0 else None, "extra": mean, "usual": usual, "without": without,
                            "error": error, "texts": int((d >= BIG).sum()), "values": numbers(d)})
        kind = "czynny" if active else "rownolegle"
        # Strata po wyłączeniu samej części ma być mała w obie strony. Gdy wyłączenie bardzo poprawia odpowiedź, część była hamulcem.
        good = all(x["need"] >= BIG and x["extra"] >= BIG and abs(x["alone"]) <= (1 - COVER[kind]) * x["need"] for x in members)
        return {"kind": kind, "good": good, "sure": bool(sure), "extra": min(x["extra"] for x in members), "together": look.ahead(s), "together_nats": look.nats(s),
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

    def lost(self, s):
        """Strata przewagi po wyłączeniu zestawu, osobno w każdym tekście."""
        return self.got[()][0] - self.got[self.o._key(s)][0]

    def ahead(self, s):
        return float(self.lost(s).mean())

    def nats(self, s):
        return float((self.got[self.o._key(s)][1] - self.got[()][1]).mean())
