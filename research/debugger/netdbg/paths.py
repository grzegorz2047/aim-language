"""Drogi sygnału: którędy zmiana wybranych głowic warstwy s dociera do jednej głowicy r warstwy t (s < t).

Przebieg A jest bez zmian. W przebiegu B wyniki głowic źródłowych (uwaga @ V, przed O) są zastąpione przy wszystkich słowach, a wszystko
dalej aż do wejścia warstwy t policzone na nowo. Różnica stanów przed warstwą t rozkłada się na sumę składników: zmiana głowic źródłowych,
zmiana MLP warstwy s oraz zmiany głowic i MLP warstw pośrednich. Składniki łączymy w grupy. Widok to stan z A z dodanymi zmianami wybranych
grup. Głowica r bierze z niego tylko Q, ze skalą normy policzoną na nowo, a K i V bierze z A.

Stan przed warstwą s pochodzi ze zwykłego przebiegu FP32, dla każdego tekstu osobno, bez dopełnienia. Dalej liczymy w FP64.

    Paths(model).run(rows, sources, reader, method, groups=None, fit_rows=None, donors=None, constants=None, channels=(),
                     texts=None, progress=None, stopped=lambda: False)     słownik gotowy do JSON
    Paths(model).raw(rows, sources, reader, method, groups=None, fit_rows=None, donors=None, constants=None, channels=())
                                                                           surowe tablice, do porównania z innym programem
    rows        listy tokenów. Teksty krótsze niż 3 słowa odrzucamy z komunikatem.
    sources     głowice jednej warstwy, np. ["L15.H6", "L15.H7"]
    reader      głowica czytająca, np. "L17.H0"
    method      "zero", "srednia" (potrzebuje fit_rows), "dawca" (donors: po jednym tekście na każdy z rows, tej samej długości)
                albo "stala" (constants: {"L15.H6": wektor} albo tablica [źródła, liczby głowicy])
    groups      {"nazwa": ["L15.uwaga", "L16.H3", "L16.MLP"]}. L16.uwaga to wszystkie głowice warstwy 16, a L15.uwaga same źródła.
                None: osobno uwaga i osobno MLP każdej warstwy od s do t - 1.
    channels    zestawy głowic warstwy pośredniej, np. ["L16.H3", "L16.H3+L16.H5", "L16.uwaga"]

raw zwraca słownik. N to teksty, które zostały, T najdłuższy z nich, S źródła, G grupy, U = 2**G widoki, d szerokość stanu, n liczby głowicy.
Przy słowach dopełnienia jest NaN.
    index [N]                   numer tekstu w rows
    real [N, T]                 prawda tam, gdzie jest słowo
    replacement [N, S, T, n]    to, co wstawiono zamiast wyników źródeł
    start, before, after        [N, T, d]: stan przed warstwą s (wspólny) oraz stan przed warstwą t w A i w B
    parts                       {"L15.H6": [N, T, d], ...}: składniki
    groups, changes             nazwy grup i ich zmiany [N, G, T, d]
    views                       widoki [N, U, T, ...]. Widok nr u zawiera grupę nr g, gdy bit g liczby u jest równy 1: 0 to żadna, U - 1 wszystkie.
        q0, q [.., n]           Q przed RoPE i po RoPE
        scores, attention [.., T]   punkty przed softmax (dla dalszych słów -inf) i uwaga
        z [.., n], h [.., d]    wynik głowicy i jej zapis do stanu
    full                        to samo bez wymiaru U: Q, K i V ze stanu B
    channels                    {"L16.H3": {"v", "qk", "whole", "rest": [N, T, d], "views": jak wyżej, z wymiarem [N, 3, T, ...]}}
                                Trzy widoki to A z samą zmianą tych głowic: tylko przez V, tylko przez Q i K, cała.
    checks                      największe względne błędy dwóch kontroli: suma składników i dodawanie Q przy skali normy z A
"""

from hashlib import sha256
import time
from types import SimpleNamespace

import numpy as np

from .batch import multiply
from .causes import code_version, pad
from .model import FILES, REVISION, Piece, parse_piece, rotate, scale, silu, softmax
from .runner import Runner


FORMAT = "drogi sygnalu 1"
METHODS = {"zero": "wynik źródeł zamieniony na zero",
           "srednia": "wynik źródeł zamieniony na średnią z osobnych tekstów, osobno dla słowa 0, słowa 1 i dalszych",
           "dawca": "wynik źródeł wzięty z innego tekstu o tej samej liczbie słów",
           "stala": "wynik źródeł zamieniony na podany wektor"}
CODE = ("batch.py", "causes.py", "model.py", "paths.py", "rules.py", "runner.py")
FIRST = 2             # Mierzymy od tego słowa.
MAX_GROUPS = 6
LIMIT = 1e-9          # Dopuszczalny błąd kontroli, względem największej liczby.
SIZE = 16_000_000     # Tyle liczb FP64 stanu trzymamy naraz.


class Exact:
    """Wzory jednej warstwy w FP64, z wag zrzutowanych z FP32. Q, K i V można policzyć z różnych stanów [.., słowa, liczby]."""

    def __init__(self, model):
        self.m, self.cfg = model, model.cfg

    def weight(self, layer, name):
        return getattr(self.m.layers[layer], name).astype(np.float64)

    def project(self, layer, kind, x, heads, size=None):
        """Q, K albo V (kind: q, k, v) wskazanych głowic, przed RoPE: [.., głowice, słowa, liczby]. size zastępuje skalę normy."""
        y = x * (scale(x, self.cfg.eps) if size is None else size)[..., None] * self.weight(layer, "n1")
        w = self.weight(layer, kind).reshape(-1, self.cfg.head, self.cfg.width)
        w = w[list(heads) if kind == "q" else [self.m.group(h) for h in heads]]
        return multiply(y, w.reshape(-1, self.cfg.width)).reshape(*x.shape[:-1], len(heads), self.cfg.head).swapaxes(-2, -3)

    def turn(self, x):
        """RoPE dla kolejnych słów, liczone w FP64."""
        angle = np.arange(x.shape[-2])[:, None] * self.cfg.theta ** (-np.arange(0, self.cfg.head, 2) / self.cfg.head)
        angle = np.concatenate([angle, angle], -1)
        return rotate(x, np.cos(angle), np.sin(angle))

    def attend(self, q, k):
        """Punkty przed softmax i uwaga. q i k są po RoPE."""
        scores = q @ k.swapaxes(-1, -2) / np.sqrt(self.cfg.head)
        scores[..., ~np.tri(scores.shape[-1], dtype=bool)] = -np.inf
        return scores, softmax(scores)

    def write(self, layer, z, heads):
        """Zapis każdej z podanych głowic osobno: [.., głowice, słowa, szerokość]."""
        return z @ self.weight(layer, "o").reshape(self.cfg.width, self.cfg.heads, -1).transpose(1, 2, 0)[list(heads)]

    def join(self, layer, z):
        """Zapis wszystkich głowic razem."""
        return multiply(z.swapaxes(-2, -3).reshape(z.shape[0], z.shape[2], -1), self.weight(layer, "o"))

    def mlp(self, layer, x):
        y = x * scale(x, self.cfg.eps)[..., None] * self.weight(layer, "n2")
        return multiply(silu(multiply(y, self.weight(layer, "gate"))) * multiply(y, self.weight(layer, "up")), self.weight(layer, "down"))


class Paths:
    def __init__(self, model):
        self.m, self.cfg, self.runner, self.exact = model, model.cfg, Runner(model), Exact(model)

    def run(self, rows, sources, reader, method, groups=None, fit_rows=None, donors=None, constants=None, channels=(), texts=None,
            progress=None, stopped=lambda: False):
        """Miary dla każdego tekstu. Brak pomiaru to None, nigdy zero."""
        started, job = time.time(), self._prepare(rows, sources, reader, method, groups, fit_rows, donors, constants, channels)
        views = 2 ** len(job.groups) + len(job.parts) + 7 * len(job.channels)
        blocks, block = [], []
        for n in sorted(job.kept, key=lambda n: len(job.rows[n])):
            if block and (len(block) + 1) * len(job.rows[n]) * views * self.cfg.width > SIZE:
                blocks.append(block)
                block = []
            block.append(n)
        blocks.append(block)
        found, checks, broken = {}, {"sum": 0.0, "linear": 0.0}, False
        for k, which in enumerate(blocks):
            if broken := bool(stopped()):
                break
            r = self._block(job, which)
            found.update(zip(which, self._values(job, r)))
            checks = {key: float(np.maximum(v, r["checks"][key])) for key, v in checks.items()}   # NaN ma zostać.
            if progress:
                progress(k + 1, len(blocks), "drogi")
        notes = [f"Tekst {n + 1} odrzucony: {why}." for n, why in job.short.items()]
        good = all(v <= LIMIT for v in checks.values())
        if not good:
            notes.append("BŁĄD KONTROLI: składniki nie sumują się do różnicy przebiegów albo przyrosty Q się nie dodają. Nie ufaj wynikom.")
        if broken:
            notes.append(f"Przerwane. Zmierzone teksty: {len(found)} z {len(job.kept)}. Reszta to „nie zmierzono”.")
        files = getattr(self.m, "files", None)
        empty = dict.fromkeys(("words", "h", "q", "channels"))
        return {
            "format": FORMAT, "model": self.m.name, "revision": REVISION if files == FILES else None, "files": files, "code": code_version(CODE),
            "sources": [str(p) for p in job.sources], "reader": str(job.reader), "method": method, "method_text": METHODS[method],
            "groups": [{"name": name, "parts": [str(p) for p in parts]} for name, parts in job.groups.items()],
            "channels": {name: [str(Piece("H", l, h)) for h in heads] for name, (l, heads) in job.channels.items()},
            "tokens_sha256": digest(job.rows), "mean": job.about, "donors_sha256": digest(job.donors) if job.donors else None,
            "constants": {str(p): v.tolist() for p, v in zip(job.sources, job.constants)} if method == "stala" else None,
            "first_word": FIRST, "unit": "kwadrat długości, średnia po słowach od 2",
            "texts": [{"text": texts[n] if texts else None, "ids": r, "donor": job.donors[n] if job.donors else None,
                       "reason": job.short.get(n) or (None if n in found else "nie zmierzono"), **(found.get(n) or empty)} for n, r in enumerate(job.rows)],
            "checks": {**({key: number(v) for key, v in checks.items()} if found else dict.fromkeys(checks)), "limit": LIMIT, "ok": good if found else None},
            "notes": notes, "stopped": broken, "seconds": round(time.time() - started, 1)}

    def raw(self, rows, sources, reader, method, groups=None, fit_rows=None, donors=None, constants=None, channels=()):
        """Wszystkie tablice naraz. Układ opisuje początek pliku."""
        job = self._prepare(rows, sources, reader, method, groups, fit_rows, donors, constants, channels)
        r = self._block(job, job.kept)
        real, checks = r.pop("real"), r.pop("checks")

        def hide(x):
            if isinstance(x, dict):
                return {k: hide(v) for k, v in x.items()}
            return np.where(real.reshape(len(x), *[1] * (x.ndim - 3), -1, 1), x, np.nan)
        return {"index": np.array(job.kept), "real": real, "groups": list(job.groups), "checks": checks, **hide(r)}

    # Przygotowanie.
    def _prepare(self, rows, sources, reader, method, groups, fit_rows, donors, constants, channels):
        """Sprawdź wszystko przed liczeniem i policz średnie."""
        rows, donors, fit_rows = ([list(map(int, r)) for r in x] if x is not None else None for x in (rows, donors, fit_rows))
        sources = [self._piece(p) for p in sources]
        reader = self._piece(reader)
        if not sources or len(set(sources)) != len(sources) or len({p.layer for p in sources}) != 1:
            raise ValueError("Źródła to co najmniej jedna głowica, bez powtórzeń i wszystkie z jednej warstwy.")
        s, t = sources[0].layer, reader.layer
        if s >= t:
            raise ValueError(f"Głowica czytająca {reader} musi być w dalszej warstwie niż źródła (L{s}).")
        if method not in METHODS:
            raise ValueError(f"Zastępowanie: {', '.join(METHODS)}.")
        for name, key, value in (("srednia", "fit_rows", fit_rows), ("dawca", "donors", donors), ("stala", "constants", constants)):
            if (value is not None) != (name == method):
                raise ValueError(f"{key} podaje się wtedy i tylko wtedy, gdy zastępowanie to {name}.")
        if any(not 0 <= i < self.cfg.vocab for x in (rows, donors, fit_rows) for r in x or () for i in r):
            raise ValueError("Numer tokenu spoza słownika.")
        short = {n: f"ma słów: {len(r)}, a potrzeba co najmniej {FIRST + 1}" for n, r in enumerate(rows) if len(r) <= FIRST}
        kept = [n for n in range(len(rows)) if n not in short]
        if not kept:
            raise ValueError(f"Nie ma czego mierzyć. Każdy tekst musi mieć co najmniej {FIRST + 1} słowa.")
        if donors is not None and [len(r) for r in donors] != [len(r) for r in rows]:
            raise ValueError("Każdy tekst potrzebuje jednego dawcy o tej samej liczbie słów.")
        parts = [*sources, Piece("MLP", s)]
        for l in range(s + 1, t):
            parts += [*(Piece("H", l, h) for h in range(self.cfg.heads)), Piece("MLP", l)]
        job = SimpleNamespace(rows=rows, sources=sources, heads=[p.index for p in sources], reader=reader, method=method, donors=donors, parts=parts,
                              short=short, kept=kept, about=None, constants=None)
        job.groups = self._groups(groups, job)
        job.channels = {}
        for entry in channels:
            heads = self._expand([entry] if isinstance(entry, str) else entry, parts)
            name = entry if isinstance(entry, str) else "+".join(map(str, entry))
            layers = {p.layer for p in heads}
            if len(layers) != 1 or not s < min(layers) < t or any(p.kind != "H" for p in heads) or len(set(heads)) != len(heads) or name in job.channels:
                raise ValueError(f"Kanał {name!r} to jedna albo kilka różnych głowic jednej warstwy między L{s} i L{t}, podany jeden raz.")
            job.channels[name] = layers.pop(), [p.index for p in heads]
        if method == "stala":
            if isinstance(constants, dict):
                given = {self._piece(p): v for p, v in constants.items()}
                if set(given) != set(sources) or len(constants) != len(sources):
                    raise ValueError("Podaj po jednym wektorze dla każdej głowicy źródłowej.")
                constants = [given[p] for p in sources]
            job.constants = np.array(constants, np.float64)
            if job.constants.shape != (len(sources), self.cfg.head) or not np.isfinite(job.constants).all():
                raise ValueError(f"Każda głowica źródłowa potrzebuje jednego wektora: {self.cfg.head} skończonych liczb.")
        elif method == "srednia":
            self._mean(job, fit_rows)
        return job

    def _piece(self, p):
        p = parse_piece(p, self.cfg) if isinstance(p, str) else p
        if p.kind != "H":
            raise ValueError(f"Źródło i część czytająca to całe głowice, a nie {p}.")
        return p

    def _expand(self, names, parts):
        """Nazwy części zamień na składniki. L16.uwaga to wszystkie głowice warstwy, w warstwie źródeł same źródła."""
        out = []
        for name in (x.strip() for entry in names for x in str(entry).split("+")):
            if name.endswith(".uwaga"):
                layer = parse_piece(name.removesuffix(".uwaga"), self.cfg).layer
                new = [p for p in parts if p.kind == "H" and p.layer == layer]
            else:
                new = [p for p in (parse_piece(name, self.cfg),) if p in parts]
            if not new:
                raise ValueError(f"{name} nie jest składnikiem tej zmiany. Składniki: {', '.join(map(str, parts))}.")
            out += new
        return out

    def _groups(self, groups, job):
        if groups is None:
            groups = {f"L{l}.{x}": [f"L{l}.{x}"] for l in range(job.parts[0].layer, job.reader.layer) for x in ("uwaga", "MLP")}
        if not 1 <= len(groups) <= MAX_GROUPS:
            raise ValueError(f"Grup może być od 1 do {MAX_GROUPS}, a jest {len(groups)}. Połącz składniki we własne grupy.")
        groups = {name: self._expand([parts] if isinstance(parts, str) else parts, job.parts) for name, parts in groups.items()}
        used = [p for parts in groups.values() for p in parts]
        wrong = [str(p) for p in job.parts if used.count(p) != 1]
        if wrong or not all(groups.values()):
            raise ValueError(f"Każdy składnik musi być w dokładnie jednej grupie, a grupa nie może być pusta. Do poprawy: {', '.join(wrong) or 'pusta grupa'}.")
        return groups

    def _mean(self, job, rows):
        """Trzy średnie wyników źródeł: dla słowa 0, słowa 1 i wszystkich dalszych słów razem. [3, źródła, liczby]"""
        if {tuple(r) for r in rows} & {tuple(r) for r in job.rows}:
            raise ValueError("Średnia ma pochodzić z innych tekstów niż badane.")
        total, count = np.zeros((3, len(job.heads), self.cfg.head)), np.zeros(3, int)
        for r in rows:
            if not r:
                raise ValueError("Tekst do średniej jest pusty.")
            z = self._sources(job, r)[1]
            for k, part in enumerate((z[:, :1], z[:, 1:2], z[:, 2:])):
                total[k] += part.sum(1)
                count[k] += part.shape[1]
        if not count.all():
            raise ValueError("Teksty do średniej muszą mieć słowo 0, słowo 1 i co najmniej jedno dalsze.")
        job.means = total / count[:, None, None]
        job.about = {"texts": len(rows), "sha256": digest(rows), "words": count.tolist()}

    # Obliczenia.
    def _start(self, row, layer):
        """Stan przed warstwą ze zwykłego przebiegu FP32 jednego tekstu."""
        for l, _, t in self.runner.steps(row):
            if l == layer:
                return t.resid[layer].astype(np.float64)

    def _sources(self, job, row):
        """Stan przed warstwą źródeł i wyniki głowic źródłowych bez zmian: [źródła, słowa, liczby]. Jeden tekst, bez dopełnienia."""
        e, s = self.exact, job.sources[0].layer
        x = self._start(row, s)
        q, k, v = (e.project(s, kind, x, job.heads) for kind in "qkv")
        return x, e.attend(e.turn(q), e.turn(k))[1] @ v

    def _replacement(self, job, which, length):
        """To, co wstawiamy zamiast wyników źródeł: [teksty, źródła, słowa, liczby]."""
        out = np.zeros((len(which), len(job.heads), length, self.cfg.head))
        if job.method == "srednia":
            out[:] = job.means[np.minimum(np.arange(length), 2)].swapaxes(0, 1)
        elif job.method == "stala":
            out[:] = job.constants[:, None]
        elif job.method == "dawca":
            for row, n in enumerate(which):
                out[row, :, :len(job.donors[n])] = self._sources(job, job.donors[n])[1]
        return out

    def _look(self, job, x, k, v):
        """Głowica czytająca z Q ze stanów x [teksty, widoki, słowa, liczby] i z podanymi K i V [teksty, 1, słowa, liczby]."""
        e, l, r = self.exact, job.reader.layer, job.reader.index
        # Każdy widok w osobnym mnożeniu tego samego kształtu. W jednym dużym BLAS zaokrągla zależnie od numeru wiersza i zerowa zmiana nie daje zera.
        q0 = np.stack([e.project(l, "q", x[:, u], [r])[:, 0] for u in range(x.shape[1])], 1)
        q = e.turn(q0)
        scores, a = e.attend(q, k)
        z = a @ v
        return {"q0": q0, "q": q, "scores": scores, "attention": a, "z": z, "h": e.write(l, z[..., None, :, :], [r])[..., 0, :, :]}

    def _block(self, job, which):
        """Oba przebiegi, składniki i widoki dla kilku tekstów naraz."""
        e, s, t, everyone = self.exact, job.sources[0].layer, job.reader.layer, range(self.cfg.heads)
        real = pad([job.rows[n] for n in which])[1]
        new = self._replacement(job, which, real.shape[1])
        start, own = np.zeros((*real.shape, self.cfg.width)), np.zeros_like(new)
        for row, n in enumerate(which):   # Ta sama funkcja co dla dawcy, więc taki sam tekst daje dokładnie zero zmiany.
            T = len(job.rows[n])
            start[row, :T], own[row, :, :T] = self._sources(job, job.rows[n])
        parts, channels, a, b = {}, {}, start, start

        def heads(l, x):
            q, k, v = (e.project(l, kind, x, everyone) for kind in "qkv")
            w = e.attend(e.turn(q), e.turn(k))[1]
            return w, v, w @ v
        for l in range(s, t):
            wa, va, za = heads(l, a)
            if l == s:
                za[:, job.heads] = own
                zb = za.copy()
                zb[:, job.heads] = new
            else:
                wb, vb, zb = heads(l, b)
            changed = job.heads if l == s else everyone
            change = e.write(l, zb[:, changed] - za[:, changed], changed)
            parts.update({str(Piece("H", l, h)): change[:, i] for i, h in enumerate(changed)})
            for name, (layer, some) in job.channels.items():
                if layer == l:   # Jedna zmiana naraz: samo V albo sama uwaga, czyli Q i K.
                    whole = change[:, some].sum(1)
                    by_v = e.write(l, wa[:, some] @ (vb - va)[:, some], some).sum(1)
                    by_qk = e.write(l, (wb - wa)[:, some] @ va[:, some], some).sum(1)
                    channels[name] = {"v": by_v, "qk": by_qk, "whole": whole, "rest": whole - by_v - by_qk}
            a, b = a + e.join(l, za), b + e.join(l, zb)
            fa, fb = e.mlp(l, a), e.mlp(l, b)
            parts[str(Piece("MLP", l))] = fb - fa
            a, b = a + fa, b + fb
        changes = np.stack([sum(parts[str(p)] for p in group) for group in job.groups.values()], 1)
        G = changes.shape[1]
        masks = (np.arange(2 ** G)[:, None] >> np.arange(G) & 1).astype(float)

        def keys(x):
            k, v = (e.project(t, kind, x, [job.reader.index]) for kind in "kv")
            return e.turn(k), v
        ka, va = keys(a)
        views = self._look(job, a[:, None] + np.einsum("ug,ngtd->nutd", masks, changes), ka, va)
        full = {name: x[:, 0] for name, x in self._look(job, b[:, None], *keys(b)).items()}
        for c in channels.values():
            c["views"] = self._look(job, a[:, None] + np.stack([c["v"], c["qk"], c["whole"]], 1), ka, va)
        # Dwie kontrole. Druga trzyma skalę normy z A, więc Q jest wtedy liniowe w stanie.
        gap = np.abs(changes.sum(1) - (b - a)).max(-1)[real].max() / max(np.abs(a[real]).max(), np.abs(b[real]).max())
        linear, size = 0.0, scale(a, self.cfg.eps)[:, None]
        q0 = [e.project(t, "q", a[:, None] + np.einsum("ug,ngtd->nutd", m, changes), [job.reader.index], size)[..., 0, :, :]
              for m in (masks, np.eye(G), np.zeros((1, G)))]
        for every, one, none in (q0, [e.turn(x) for x in q0]):
            off = np.abs(every - none - np.einsum("ug,ngtd->nutd", masks, one - none)).max((1, 3))[real].max()
            linear = np.maximum(linear, off / np.abs(every).max((1, 3))[real].max())
        return {"real": real, "replacement": new, "start": start, "before": a, "after": b, "parts": parts, "changes": changes, "views": views,
                "full": full, "channels": channels, "checks": {"sum": float(gap), "linear": float(linear)}}

    def _values(self, job, r):
        """Miary z rozdziału 4 i 5 specyfikacji, po jednym słowniku na tekst."""
        measured = r["real"].copy()
        measured[:, :FIRST] = False
        count, G = measured.sum(1), len(job.groups)
        every, only = 2 ** G - 1, [1 << g for g in range(G)]
        without = [every - u for u in only]

        def dot(x, y):
            """Suma iloczynów po mierzonych słowach: [teksty, ..]. Dopełnienie i słowa 0, 1 wypadają."""
            return np.where(measured.reshape(len(count), *[1] * (x.ndim - 3), -1), (x * y).sum(-1), 0).sum(-1)

        def size(x):
            return dot(x, x) / count.reshape(-1, *[1] * (x.ndim - 3))

        def cos(x, y):
            length = np.sqrt(dot(x, x)) * np.sqrt(dot(y, y))
            return np.divide(dot(x, y), length, out=np.full(length.shape, np.nan), where=length > 0)
        out, V = {}, r["views"]
        for key in ("h", "q"):
            x = V[key]
            none, whole, alone = x[:, :1], x[:, every:], x[:, only] - x[:, :1]
            out[key] = {"D": size(whole - none)[:, 0], "S": size(alone), "N": size(whole - x[:, without])}
            if key == "h":
                out[key] |= {"pelna": size(r["full"]["h"] - none[:, 0]), "cos": cos(alone, whole - none)}
        ways = ("v", "qk", "whole")
        for name, c in r["channels"].items():
            alone = {key: c["views"][key] - V[key][:, :1] for key in ("h", "q")}
            out.setdefault("channels", {})[name] = {
                "size": {way: size(c[way]) for way in (*ways, "rest")}, "S": size(alone["h"]), "q_S": size(alone["q"]),
                "cos": cos(alone["h"], V["h"][:, every:] - V["h"][:, :1])}

        def one(n):
            table = {key: {k: number(v[n]) if v.ndim == 1 else dict(zip(job.groups, map(number, v[n]))) for k, v in out[key].items()} for key in ("h", "q")}
            return {"words": int(count[n]), **table, "channels": {
                name: {k: {way: number(x[n]) for way, x in v.items()} if k == "size" else dict(zip(ways, map(number, v[n]))) for k, v in c.items()}
                for name, c in out.get("channels", {}).items()}}
        return [one(n) for n in range(len(count))]


def number(v):
    """Liczba do JSON. Brak pomiaru i liczby spoza zakresu to None."""
    return float(v) if np.isfinite(v) else None


def digest(rows):
    """SHA-256 tokenów: długość i tokeny każdego tekstu jako liczby 64-bitowe, tak jak w mapie przyczyn."""
    return sha256(np.asarray([i for r in rows for i in (len(r), *r)], "<i8").tobytes()).hexdigest()
