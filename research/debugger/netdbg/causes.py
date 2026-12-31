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
from .model import FILES, REVISION, Piece, _digest, parse_piece, scale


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
SEED = 2           # Domyślne ziarno mierzonych ciągów. Inne niż powyżej, bo na własnych ciągach średnia pasuje za dobrze.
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


def code_version(names=("batch.py", "causes.py", "model.py")):
    """Suma plików obliczeń i commit, jeśli jest dostępny. Końce wierszy Windows nie zmieniają sumy."""
    folder, h = Path(__file__).resolve().parent, sha256()
    for name in names:
        h.update((folder / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")

    def git(*args):
        try:
            r = subprocess.run(["git", *args], cwd=folder, capture_output=True, encoding="utf-8", errors="replace", timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None
    changed = git("status", "--porcelain", "--", ".")
    return {"sha256": h.hexdigest(), "commit": git("rev-parse", "HEAD"), "changed_files": None if changed is None else bool(changed)}


def identify(model, folder):
    """Zapamiętaj sumy plików, z których naprawdę powstał model. Bez nich mapa nie podaje rewizji."""
    model.files = {name: _digest(Path(folder) / name) for name in FILES}
    return model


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
        if target is not None and not 0 <= target < self.cfg.vocab or any(not 0 <= i < self.cfg.vocab for r in rows for i in r):
            raise ValueError("Numer tokenu spoza słownika.")
        # Ciągi i rozmowa zaczynają się znakiem sterującym. On sam nie jest powtórzonym słowem.
        start = 1 if kind == "ciagi" or (source or {}).get("chat") else 0
        job = _Work(self, [list(r) for r in rows], kind, measure, method, fixed, pos, target, start, progress, stopped)
        started = time.time()
        singles = [p for p in self.pieces if p not in fixed]
        few = min(TOP, len(singles))
        job.plan(len(singles) + len(sets) + (few * (few - 1) // 2 if pairs else 0))
        one = job.table([(p,) for p in singles], "każda część osobno")
        effect = {s[0]: v for s, v in one.items()}
        share = job.share
        parts = [self._part(p, effect.get(p), share, "stale wyłączona" if p in fixed else None) for p in self.pieces]
        parts.sort(key=lambda r: -abs(r["effect"]) if r["effect"] is not None else 1)
        own = job.table(sets, "własne zestawy")
        best = [parse_piece(r["piece"]) for r in parts[:TOP] if r["effect"] is not None]
        two = job.table(list(combinations(best, 2)), "pary") if pairs and not job.broken else {}
        shown = [[self.m.word(t) for t in w] if w else None for w in job.targets]
        files = getattr(self.m, "files", None)
        pairs_out = [self._set(s, two.get(s), effect) for s in two] if pairs else None
        sets_out = [self._set(s, own.get(s), effect) for s in sets]
        # Po przerwaniu każdy etap może dotyczyć innej liczby tekstów. Zapisujemy to wprost.
        reached = {name: {"done": sum(x["n"] > 0 for x in found), "all": total, "texts": max((x["n"] for x in found), default=0)}
                   for name, found, total in (("parts", [r for r in parts if parse_piece(r["piece"]) not in fixed], len(singles)),
                                              ("sets", [x["together"] for x in sets_out], len(sets)),
                                              ("pairs", [x["together"] for x in pairs_out or []], few * (few - 1) // 2 if pairs else 0))}
        notes = []
        if job.broken:
            names = {"parts": "części", "sets": "własne zestawy", "pairs": "pary"}
            notes.append("Przerwane. Zmierzone " + ", ".join(f"{names[k]}: {x['done']} z {x['all']} (teksty: {x['texts']} z {len(rows)})"
                                                          for k, x in reached.items() if x["all"]) + ". Reszta to „nie zmierzono”.")
        if fixed and measure == "odpowiedz" and len(rows) == 1 and not np.isnan(job.base[0]):
            notes.append(f"Szansa śledzonego słowa po stałym wyłączeniu: {percent(job.base[0])}. Skutki liczymy od niej. Wkład pochodzi z sieci bez zmian.")
        elif fixed:
            notes.append("Skutki liczymy od sieci ze stale wyłączonymi częściami. Wkład pochodzi z sieci bez zmian.")
        if kind == "ciagi" and method == "srednia" and (source or {}).get("seed") == FIT_SEED:
            notes.append("Średnia pochodzi z ciągów o tym samym ziarnie, więc skutki mogą być trochę zaniżone.")
        return {
            "format": "mapa przyczyn 2", "model": self.m.name, "revision": REVISION if files == FILES else None, "files": files,
            "code": code_version(), "kind": kind, "source": source or {},
            "texts": [{"text": texts[n] if texts else None, "ids": list(map(int, r))} for n, r in enumerate(rows)],
            "measure": measure, "measure_text": MEASURES[measure], "pos": pos, "target": target,
            "places": [{"positions": [int(i) for i in p] if p else None, "words": w} for p, w in zip(job.positions, shown)],
            "method": method, "method_text": METHODS[method], "mean": job.about, "fixed": [str(p) for p in fixed],
            "limits": {"big": BIG, "ratio": RATIO, "top": TOP}, "unit": "naty, wzrost błędu",
            "loss": numbers(job.clean_loss), "loss_fixed": numbers(job.base),
            "notes": notes, "reached": reached, "parts": parts, "pairs": pairs_out, "sets": sets_out,
            "wanted_sets": [[str(p) for p in s] for s in sets], "wanted_pairs": bool(pairs),
            "stopped": job.broken, "seconds": round(time.time() - started, 1)}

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
        if piece in share:   # Wkład z tych samych tekstów co skutek.
            rows = share[piece] if values is None else share[piece][~np.isnan(values)]
            if not np.isnan(rows).all():
                r["share_plain"], r["share"] = (float(v) for v in np.nanmean(rows, 0))
        if r["effect"] is None:
            r["reason"] = reason or "nie zmierzono"
        elif r["share"] is not None:
            e, s = abs(r["effect"]), abs(r["share"])
            r["mark"] = "duży wkład, mały skutek" if s >= BIG > e and s >= RATIO * e else \
                "mały wkład, duży skutek" if e >= BIG > s and e >= RATIO * s else None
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


def percent(loss):
    p = 100 * float(np.exp(-loss))
    return "poniżej 0,1%" if p < 0.1 else f"{p:.1f}%".replace(".", ",")


def spread(values):
    """Średnia, odchylenie i liczba tekstów. Bez pomiaru wszędzie None."""
    ok = None if values is None else values[~np.isnan(values)]
    if ok is None or not len(ok):
        return {"effect": None, "sd": None, "n": 0, "helps": None, "values": None}
    return {"effect": float(ok.mean()), "sd": float(ok.std(ddof=1)) if len(ok) > 1 else None, "n": len(ok),
            "helps": int((ok > 0).sum()), "values": numbers(values)}


class _Work:
    """Jedno liczenie: podział tekstów na bloki, miejsca pomiaru, postęp i przerwanie."""

    def __init__(self, causes, rows, kind, measure, method, fixed, pos, target, start, progress, stopped):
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
        self.measure, self.pos, self.target, self.start, self.kept = measure, pos, target, start, {}
        for n in range(len(rows)):   # Zły tekst ma zatrzymać mapę na początku, a nie po długim liczeniu.
            where = self._places(n)
            if measure != "odpowiedz":
                self.positions[n], self.targets[n] = where, [rows[n][i + 1] for i in where]

    def plan(self, count):
        self.total = count * len(self.blocks)

    def step(self, stage):
        self.done += 1
        self.progress(self.done, self.total, stage)

    def off(self, pieces, length):
        if self.method == "zero":
            return dict.fromkeys(pieces)
        means, self.about = self.c.means(self.kind, length)
        return {p: means[p] for p in pieces}

    def _places(self, n):
        """Miejsca pomiaru jednego tekstu."""
        ids = self.rows[n]
        if self.measure == "odpowiedz":
            if not -len(ids) <= self.pos < len(ids):
                raise ValueError(f"Tekst {n + 1} nie ma słowa nr {self.pos}.")
            return [self.pos % len(ids)]
        where = [i for i in range(len(ids) - 1) if self.measure == "nastepne" or ids[i] in ids[self.start:i]]
        if not where:
            why = "żadne słowo przed ostatnim się nie powtarza" if self.measure == "powtorka" else "tekst ma tylko jedno słowo"
            raise ValueError(f"W tekście {n + 1} nie ma czego mierzyć: {why}.")
        return where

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
                    self.positions[n] = self._places(n)
                    self.targets[n] = [int(logits(row, self.positions[n][0]).argmax()) if self.target is None else self.target]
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
                    if self.stopped():
                        raise Stopped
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


def verify(model, saved):
    """Sprawdź zapis przed powtórzeniem. Uszkodzony plik nie może po cichu policzyć czegoś innego."""
    if not isinstance(saved, dict) or saved.get("format") != "mapa przyczyn 2":
        raise ValueError("To nie jest zapis mapy przyczyn z tej wersji debuggera.")
    kinds = {"model": str, "texts": list, "kind": str, "source": dict, "measure": str, "method": str, "fixed": list, "wanted_sets": list,
             "wanted_pairs": bool, "pos": int, "target": (int, type(None)), "parts": list, "pairs": (list, type(None)), "sets": list, "code": dict}
    for key, kind in kinds.items():
        if key not in saved or not isinstance(saved[key], kind):
            raise ValueError(f"Zapis mapy jest niepełny albo uszkodzony. Pole: {key}.")
    if saved["model"] != model.name:
        raise ValueError(f"Mapa powstała na modelu {saved['model']}, a wczytany jest {model.name}.")
    for n, t in enumerate(saved["texts"]):
        ids = t.get("ids") if isinstance(t, dict) else None
        if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
            raise ValueError(f"Zapis mapy jest uszkodzony. Tekst {n + 1} nie ma tokenów.")
        if t.get("text") is not None and model.encode(t["text"], bool(saved["source"].get("chat"))) != ids:
            raise ValueError(f"W zapisie mapy tekst {n + 1} nie pasuje do swoich tokenów.")


def again(causes, saved, **options):
    """Powtórz zapisaną mapę i porównaj. Zwróć nową mapę i opis różnic."""
    verify(causes.m, saved)
    new = causes.run([t["ids"] for t in saved["texts"]], [t["text"] for t in saved["texts"]], saved["kind"], saved["source"],
                     saved["measure"], saved["method"], saved["fixed"], saved["wanted_sets"], saved["wanted_pairs"],
                     saved["pos"], saved["target"], **options)

    def values(r):
        try:
            return {**{x["piece"]: x["values"] for x in r["parts"]},
                    **{(kind, *x["pieces"]): x["together"]["values"] for kind in ("sets", "pairs") for x in r[kind] or []}}
        except (KeyError, TypeError):
            raise ValueError("Zapis mapy jest uszkodzony. Brakuje wyników części albo par.") from None
    old, now = values(saved), values(new)
    gaps = [abs(a - b) for k in old.keys() & now.keys() if old[k] and now[k] for a, b in zip(old[k], now[k]) if a is not None and b is not None]
    new["repetition"] = {"compared": len(gaps), "largest": max(gaps) if gaps else None, "only_one": len(old.keys() ^ now.keys()),
                         "same_code": saved["code"].get("sha256") == new["code"]["sha256"], "same_model": saved.get("files") == new["files"]}
    return new, new["repetition"]
