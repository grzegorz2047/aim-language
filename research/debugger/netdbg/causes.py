"""Mapa przyczyn: wyłącz osobno każdą głowicę i każdy blok MLP, a potem pary najważniejszych części.

Skutek to wzrost błędu w natach, czyli o ile spada logarytm szansy właściwego słowa. Dodatni znaczy, że część
pomagała. Ujemny znaczy, że przeszkadzała. Skutek 0,1 nata to szansa mniejsza mniej więcej o jedną dziesiątą.

Brak pomiaru zapisujemy jako None („nie zmierzono”), nigdy jako zero.
"""

from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from .batch import Batch
from .model import REVISION, Piece, parse_piece, scale


METHODS = {"zero": "wynik części zamieniony na zero", "srednia": "wynik części zamieniony na jej średnią"}
MEASURES = {"odpowiedz": "odpowiedź po ostatnim słowie",
            "powtorka": "następne słowo tam, gdzie bieżące już wystąpiło",
            "nastepne": "każde następne słowo"}
TOP = 12           # Tyle części o największym skutku trafia do par.
BIG = 0.2          # Od tylu natów (skutek) albo jednostek logitu (wkład) mówimy „duży”. To umowa.
RATIO = 3          # Tyle razy muszą się różnić skutek i wkład, żeby zaznaczyć rozbieżność. To umowa.
BLOCK = 2080       # Tyle tokenów liczymy naraz.
MAX_TEXTS = 256
FIT_SEED = 1       # Ziarno ciągów, z których pochodzi średnia dla pozycji.
# Własne zdania, z których pochodzi średnia przy zwykłych zdaniach.
REFERENCE = """The river is wide and slow near the old mill.
My sister plays the piano every evening after dinner.
A red kite flew over the empty school yard.
We need three eggs, some flour and a little milk.
The train to the coast leaves at nine in the morning.
He forgot his keys, so he waited outside for an hour.
Most birds build their nests in the spring.
The teacher wrote two long numbers on the board.
If it rains tomorrow, we will stay at home and read.
The small shop on the corner sells bread and cheese.
She asked why the sky looks blue during the day.
Our dog likes to sleep under the kitchen table.
The bridge was closed because of the strong wind.
Water turns into ice when it gets cold enough.
They painted the fence green and the gate white.
A long time ago, a king lived in a stone tower.
Please put the books back on the top shelf.
The answer to the second question is not correct.
Many people drink coffee or tea with their breakfast.
The farmer counted the sheep twice before sunset.
This road goes from the village to the lake.
I think the blue lamp is better than the yellow one.
The match ended with no goals on either side.
You can see the mountains from the kitchen window.
In winter the lake freezes and children skate on it.
The doctor said that he should rest for a week.
Her new phone is lighter, but the battery is smaller.
There are seven days in a week and twelve months in a year.
The cook added salt, pepper and a few green leaves.
Nobody knew who had left the door open.
The library is quiet, warm and full of old maps.
First we walk to the station, then we take the bus.""".splitlines()


def repeated(model, seed, n):
    """Znak początku, losowe różne słowa i te same słowa jeszcze raz. Dla SmolLM2: 32 słowa, jak w research/puzzle."""
    vocab = model.tokenizer.get_vocab()
    words = np.array(sorted(i for w, i in vocab.items() if re.fullmatch("Ġ[a-z]{3,}", w)) or sorted(vocab.values()))
    half, rng = min(32, len(words) // 4), np.random.default_rng(seed)
    s = np.stack([rng.choice(words, half, replace=False) for _ in range(n)])
    return np.concatenate([np.zeros((n, 1), int), s, s], 1)


def code_version():
    """Suma plików obliczeń i commit, jeśli jest dostępny. Końce wierszy Windows nie zmieniają sumy."""
    folder, h = Path(__file__).resolve().parent, sha256()
    for name in ("batch.py", "causes.py", "model.py"):
        h.update((folder / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")

    def git(*args):
        try:
            r = subprocess.run(["git", *args], cwd=folder, capture_output=True, encoding="utf-8", errors="replace", timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None
    changed = git("status", "--porcelain", "--", ".")
    return {"sha256": h.hexdigest(), "commit": git("rev-parse", "HEAD"), "changed_files": None if changed is None else bool(changed)}


class Stopped(Exception):
    """Ktoś przerwał liczenie."""


class Causes:
    def __init__(self, model):
        self.m, self.cfg, self.batch = model, model.cfg, Batch(model)
        self.pieces = [p for l in range(self.cfg.layers) for p in (*(Piece("H", l, h) for h in range(self.cfg.heads)), Piece("MLP", l))]
        self._means = {}

    # Średnie do wyłączania.
    def means(self, kind, length):
        """Piece -> [słowa, liczby]. Ciągi: osobna średnia dla każdej pozycji. Zdania: osobna dla pierwszego słowa."""
        if kind not in self._means:
            if kind == "ciagi" or self.cfg.vocab < 1000:   # Mała sieć nie zna słów z naszych zdań.
                rows, source = repeated(self.m, FIT_SEED, 32).tolist(), f"32 ciągi z powtórką, ziarno {FIT_SEED}"
            else:
                rows, source = [self.m.encode(t) for t in REFERENCE], f"{len(REFERENCE)} własne zdania z netdbg/causes.py"
            ids, real = pad(rows)
            clean, first, rest = self.batch.clean(ids), real.copy(), real.copy()
            first[:, 1:], rest[:, 0] = False, False
            made = {}
            for p in self.pieces:
                out = clean.mlp[p.layer] if p.kind == "MLP" else clean.z[p.layer][:, p.index]
                made[p] = out.mean(0) if kind == "ciagi" else np.stack([out[first].mean(0), out[rest].mean(0)])
            digest = sha256(np.asarray([i for r in rows for i in (len(r), *r)], "<i8").tobytes()).hexdigest()
            self._means[kind] = made, {"source": source, "sha256": digest,
                                       "per": "pozycja" if kind == "ciagi" else "pierwsze słowo osobno, pozostałe razem"}
        made, about = self._means[kind]
        if kind == "ciagi":
            if any(len(v) != length for v in made.values()):
                raise ValueError("Średnia dla ciągów pasuje tylko do ciągów tej samej długości.")
            return made, about
        return {p: np.concatenate([v[:1], np.repeat(v[1:], length - 1, 0)]) for p, v in made.items()}, about

    # Cała mapa.
    def run(self, rows, texts=None, kind="zdania", source=None, measure=None, method="zero", fixed=(), sets=(),
            pairs=True, pos=-1, target=None, progress=None, stopped=lambda: False):
        """rows: listy tokenów. Zwróć opis gotowy do zapisania w JSON.

        progress(gotowe, wszystkie, etap) dostaje postęp. Gdy stopped() zwróci prawdę, oddajemy to, co już zmierzono.
        """
        measure = measure or ("powtorka" if kind == "ciagi" else "odpowiedz")
        if method not in METHODS or measure not in MEASURES or kind not in ("zdania", "ciagi"):
            raise ValueError(f"Wyłączanie: {', '.join(METHODS)}. Pomiar: {', '.join(MEASURES)}.")
        if not 1 <= len(rows) <= MAX_TEXTS:
            raise ValueError(f"Mapa przyjmuje od 1 do {MAX_TEXTS} tekstów, a jest {len(rows)}.")
        fixed, sets = self._parts(fixed), [self._parts(s) for s in sets]
        for s in sets:
            if len(s) < 2 or set(s) & set(fixed):
                raise ValueError("Własny zestaw to co najmniej dwie różne części spoza stale wyłączonych.")
        job = _Work(self, [list(r) for r in rows], kind, measure, method, fixed, pos, target, progress, stopped)
        started = time.time()
        singles = [p for p in self.pieces if p not in fixed]
        job.plan(len(singles) + len(sets) + (TOP * (TOP - 1) // 2 if pairs else 0))
        one = job.table([(p,) for p in singles], "każda część osobno")
        effect = {s[0]: v for s, v in one.items()}
        share = job.share
        parts = [self._part(p, effect.get(p), share, "stale wyłączona" if p in fixed else None) for p in self.pieces]
        parts.sort(key=lambda r: -abs(r["effect"]) if r["effect"] is not None else 1)
        own = job.table(sets, "własne zestawy")
        best = [parse_piece(r["piece"]) for r in parts[:TOP] if r["effect"] is not None]
        two = job.table(list(combinations(best, 2)), "pary") if pairs and not job.broken else {}
        shown = [[self.m.word(t) for t in w] if w else None for w in job.targets]
        return {
            "format": "mapa przyczyn 1", "model": self.m.name, "revision": REVISION if self.cfg.vocab > 1000 else None,
            "code": code_version(), "kind": kind, "source": source,
            "texts": [{"text": texts[n] if texts else None, "ids": list(map(int, r))} for n, r in enumerate(rows)],
            "measure": measure, "measure_text": MEASURES[measure], "pos": pos, "target": target,
            "places": [{"positions": [int(i) for i in p] if p else None, "words": w} for p, w in zip(job.positions, shown)],
            "method": method, "method_text": METHODS[method], "mean": job.about, "fixed": [str(p) for p in fixed],
            "limits": {"big": BIG, "ratio": RATIO, "top": TOP}, "unit": "naty, wzrost błędu",
            "loss": numbers(job.clean_loss), "loss_fixed": numbers(job.base),
            "parts": parts, "pairs": [self._set(s, two.get(s), effect) for s in two] if pairs else None,
            "sets": [self._set(s, own.get(s), effect) for s in sets],
            "wanted_sets": [[str(p) for p in s] for s in sets], "wanted_pairs": bool(pairs),
            "stopped": job.broken, "measured": sum(r["effect"] is not None for r in parts), "seconds": round(time.time() - started, 1)}

    def _parts(self, names):
        out = [parse_piece(p, self.cfg) if isinstance(p, str) else p for p in names]
        for p in out:
            if p.kind not in ("H", "MLP"):
                raise ValueError(f"Mapa wyłącza całe głowice i bloki MLP, a nie {p}.")
        if len(set(out)) != len(out):
            raise ValueError("Ta sama część jest podana dwa razy.")
        return tuple(sorted(out, key=lambda p: (p.layer, p.kind == "MLP", p.index)))

    def _part(self, piece, values, share, reason):
        r = {"piece": str(piece), **spread(values), "share": None, "share_plain": None, "mark": None}
        if piece in share and not np.isnan(share[piece]).all():
            r["share_plain"], r["share"] = (float(v) for v in np.nanmean(share[piece], 0))
        if r["effect"] is None:
            r["reason"] = reason or "nie zmierzono"
        elif r["share"] is not None:
            e, s = abs(r["effect"]), abs(r["share"])
            r["mark"] = "duży wkład, mały skutek" if s >= BIG > e and s >= RATIO * e else \
                "mały wkład, duży skutek" if e >= BIG and e >= RATIO * s else None
        return r

    def _set(self, pieces, values, effect):
        r = {"pieces": [str(p) for p in pieces], "together": spread(values), "extra": spread(None)}
        if values is not None and all(p in effect for p in pieces):
            r["extra"] = spread(values - sum(effect[p] for p in pieces))
        return r


def pad(rows):
    """Dopełnij zerami z prawej strony. Zwróć tokeny i maskę prawdziwych miejsc."""
    ids = np.zeros((len(rows), max(map(len, rows))), int)
    real = np.zeros(ids.shape, bool)
    for n, r in enumerate(rows):
        ids[n, :len(r)], real[n, :len(r)] = r, True
    return ids, real


def numbers(values):
    return [None if np.isnan(v) else round(float(v), 7) for v in values]


def spread(values):
    """Średnia, odchylenie i liczba tekstów. Bez pomiaru wszędzie None."""
    ok = None if values is None else values[~np.isnan(values)]
    if ok is None or not len(ok):
        return {"effect": None, "sd": None, "n": 0, "helps": None, "values": None}
    return {"effect": float(ok.mean()), "sd": float(ok.std(ddof=1)) if len(ok) > 1 else None, "n": len(ok),
            "helps": int((ok > 0).sum()), "values": numbers(values)}


class _Work:
    """Jedno liczenie: podział tekstów na bloki, miejsca pomiaru, postęp i przerwanie."""

    def __init__(self, causes, rows, kind, measure, method, fixed, pos, target, progress, stopped):
        self.c, self.b, self.rows, self.method, self.fixed = causes, causes.batch, rows, method, fixed
        self.progress, self.stopped, self.broken = progress or (lambda *a: None), stopped, False
        self.kind, self.about = kind, None
        order = sorted(range(len(rows)), key=lambda n: len(rows[n]))
        self.blocks, block = [], []
        for n in order:
            if block and (len(block) + 1) * len(rows[n]) > BLOCK:
                self.blocks.append(block)
                block = []
            block.append(n)
        self.blocks.append(block)
        self.positions, self.targets = [None] * len(rows), [None] * len(rows)
        self.clean_loss, self.base = (np.full(len(rows), np.nan) for _ in range(2))
        self.share, self.done, self.total = {}, 0, 0
        self.measure, self.pos, self.target, self.kept = measure, pos, target, {}

    def plan(self, count):
        self.total = count * len(self.blocks)

    def step(self, stage):
        self.done += 1
        self.progress(self.done, self.total, stage)
        if self.stopped():
            raise Stopped

    def off(self, pieces, length):
        if self.method == "zero":
            return dict.fromkeys(pieces)
        means, self.about = self.c.means(self.kind, length)
        return {p: means[p] for p in pieces}

    def _places(self, n, last_logits):
        """Miejsca pomiaru jednego tekstu: słowa i oczekiwane następne słowa."""
        ids = self.rows[n]
        if self.measure == "odpowiedz":
            if not -len(ids) <= self.pos < len(ids):
                raise ValueError(f"Tekst {n + 1} nie ma słowa nr {self.pos}.")
            i = self.pos % len(ids)
            return [i], [int(last_logits(i).argmax()) if self.target is None else self.target]
        where = [i for i in range(1 if self.measure == "powtorka" else 0, len(ids) - 1)
                 if self.measure == "nastepne" or ids[i] in ids[1:i]]
        if not where:
            raise ValueError(f"W tekście {n + 1} nie ma miejsca do pomiaru: {MEASURES[self.measure]}.")
        return where, [ids[i + 1] for i in where]

    def block(self, k):
        """Przebieg bez zmian dla bloku tekstów. Trzymamy w pamięci tylko ostatni."""
        if k not in self.kept:
            which = self.blocks[k]
            clean = self.b.clean(pad([self.rows[n] for n in which])[0])
            m, cfg = self.c.m, self.c.cfg

            def logits(row, i):
                x = clean.last[row, i]
                return (x * scale(x, cfg.eps) * m.norm) @ m.emb.T
            for row, n in enumerate(which):
                if self.positions[n] is None:
                    self.positions[n], self.targets[n] = self._places(n, lambda i, row=row: logits(row, i))
            b = np.concatenate([np.full(len(self.positions[n]), row) for row, n in enumerate(which)])
            places = b, np.concatenate([self.positions[n] for n in which]), np.concatenate([self.targets[n] for n in which])
            self.kept = {k: (clean, places)}
        return self.kept[k]

    def loss(self, k, x):
        """Średni błąd każdego tekstu z bloku."""
        b, _, _ = places = self.block(k)[1]
        return np.bincount(b, self.b.loss(x, places)) / np.bincount(b)

    def _shares(self, k):
        """Wkład ze śladu, w sieci bez zmian: ile część dodała wprost do logitu właściwego słowa.

        Dwie liczby: sam logit i logit ponad średnią wszystkich słów. Do porównania ze skutkiem służy druga,
        bo podniesienie wszystkich logitów naraz nie zmienia żadnej szansy.
        """
        (clean, (b, i, target)), m, c = self.block(k), self.c.m, self.c.cfg
        size, count = (m.norm * scale(clean.last[b, i], c.eps)[:, None]).astype(np.float64), np.bincount(b)
        both = m.emb[target] * size, m.emb.mean(0, dtype=np.float64) * size
        for p in self.c.pieces:
            if p.kind == "MLP":
                word, mean = (np.einsum("nd,nd->n", d, clean.mlp[p.layer][b, i]) for d in both)
            else:
                o = m.head(p.layer, p.index)[3]
                word, mean = (np.einsum("nd,nd->n", d @ o, clean.z[p.layer][b, p.index, i]) for d in both)
            table = self.share.setdefault(p, np.full((len(self.rows), 2), np.nan))
            table[self.blocks[k]] = np.stack([np.bincount(b, word), np.bincount(b, word - mean)], 1) / count[:, None]

    def table(self, sets, stage):
        """Zestaw -> skutek dla każdego tekstu. Po przerwaniu porównujemy wszystkie części na tych samych tekstach."""
        found = {s: np.full(len(self.rows), np.nan) for s in sets}
        if not sets or self.broken:
            return {} if not sets else dict.fromkeys(sets)
        whole = []
        try:
            for k, which in enumerate(self.blocks):
                clean, _ = self.block(k)
                length = clean.ids.shape[1]
                if np.isnan(self.base[which]).any():
                    self.clean_loss[which] = self.loss(k, clean.last)
                    self.base[which] = self.loss(k, self.b.run(clean, self.off(self.fixed, length)))
                    self._shares(k)
                for s in sets:
                    found[s][which] = self.loss(k, self.b.run(clean, self.off((*self.fixed, *s), length))) - self.base[which]
                    self.step(stage)
                whole += which
        except Stopped:
            self.broken = True
            if whole:
                rest = [n for n in range(len(self.rows)) if n not in whole]
                for v in found.values():
                    v[rest] = np.nan
        return {s: None if np.isnan(v).all() else v for s, v in found.items()}


def again(causes, saved, **options):
    """Powtórz zapisaną mapę i porównaj. Zwróć nową mapę i opis różnic."""
    if not isinstance(saved, dict) or saved.get("format") != "mapa przyczyn 1":
        raise ValueError("To nie jest zapis mapy przyczyn.")
    if saved["model"] != causes.m.name:
        raise ValueError(f"Mapa powstała na modelu {saved['model']}, a wczytany jest {causes.m.name}.")
    new = causes.run([t["ids"] for t in saved["texts"]], [t["text"] for t in saved["texts"]], saved["kind"], saved["source"],
                     saved["measure"], saved["method"], saved["fixed"], saved["wanted_sets"], saved["wanted_pairs"],
                     saved["pos"], saved["target"], **options)
    old = {r["piece"]: r["values"] for r in saved["parts"]}
    gaps = [abs(a - b) for r in new["parts"] if r["values"] and old.get(r["piece"])
            for a, b in zip(r["values"], old[r["piece"]]) if a is not None and b is not None]
    return new, {"compared": len(gaps), "largest": max(gaps) if gaps else None,
                 "same_code": saved["code"]["sha256"] == new["code"]["sha256"], "same_revision": saved["revision"] == new["revision"]}
