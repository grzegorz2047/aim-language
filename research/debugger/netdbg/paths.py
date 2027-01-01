"""Drogi sygnału: którędy zmiana wybranych głowic warstwy s dociera do jednej głowicy r warstwy t (s < t).

Przebieg A jest bez zmian. W przebiegu B wyniki głowic źródłowych (uwaga @ V, przed O) są zastąpione przy wszystkich słowach, a wszystko
dalej aż do wejścia warstwy t policzone na nowo. Różnica stanów przed warstwą t rozkłada się na sumę składników: zmiana głowic źródłowych,
zmiana MLP warstwy s oraz zmiany głowic i MLP warstw pośrednich. Składniki łączymy w grupy. Widok to stan z A z dodanymi zmianami wybranych
grup. Głowica r bierze z niego tylko Q, ze skalą normy policzoną na nowo, a K i V bierze z A.

Stan przed warstwą s pochodzi ze zwykłego przebiegu FP32, dla każdego tekstu osobno, bez dopełnienia. Dalej liczymy w FP64. Tablice RoPE są te
same co w zwykłym przebiegu, czyli FP32.

    Paths(model).run(rows, sources, reader, method, groups=None, fit_rows=None, donors=None, constants=None, channels=(),
                     texts=None, progress=None, stopped=lambda: False, rodziny=None)     słownik gotowy do JSON
    Paths(model).raw(rows, sources, reader, method, groups=None, fit_rows=None, donors=None, constants=None, channels=())
                                                                           surowe tablice, do porównania z innym programem
    rows        listy tokenów. Teksty krótsze niż 3 słowa odrzucamy z komunikatem.
    sources     głowice jednej warstwy, np. ["L15.H6", "L15.H7"]
    reader      głowica czytająca, np. "L17.H0"
    method      "zero", "srednia" (potrzebuje fit_rows), "dawca" (donors: po jednym tekście na każdy z rows, tej samej długości)
                albo "stala" (constants: {"L15.H6": wektor} albo tablica [źródła, liczby głowicy])
    groups      {"nazwa": ["L15.uwaga", "L16.H3", "L16.MLP"]}. L16.uwaga to wszystkie głowice warstwy 16, a L15.uwaga same źródła.
                None: osobno uwaga i osobno MLP każdej warstwy od s do t - 1.
    channels    zestawy głowic warstwy pośredniej, np. ["L16.H3", "L16.H3+L16.H5", "L16.uwaga"]. L16.V1 to wszystkie głowice grupy V1.
    rodziny     nazwa rodziny każdego tekstu albo None. Program tylko ją przepisuje.

run zwraca słownik. Miary to średnie po słowach od 2 jednego tekstu. Brak pomiaru to None, nigdy zero.
    texts       dla każdego tekstu:
        n, words            liczba mierzonych słów (words to starsza nazwa tej samej liczby)
        rodzina             podana przez użytkownika albo None
        h_suma, h_kwadrat   suma zapisów h(żadna) i suma kwadratów ich długości
        h, q                miary na zapisie głowicy i na Q po RoPE. Niżej d, s, e to zmiany względem widoku „żadna” w widokach „wszystkie”,
                            „tylko M” i „wszystkie bez M”.
            D               średnie ||d||²
            S, N, E         dla każdej grupy średnie ||s||², ||d - e||² i ||e||²
            iloczyn_S, iloczyn_ME   dla każdej grupy średnie iloczyny s·d i s·e
            pelna, cos      tylko w h: zmiana, gdy Q, K i V są z B, oraz kierunek s względem d (None, gdy któraś zmiana jest zerem)
        channels            {"L16.H3": {"size": {"v", "qk", "whole", "rest"}, "S", "q_S", "cos": {"v", "qk", "whole"}}}: wielkości zmian w warstwie
                            pośredniej i skutek w głowicy r, gdy do A dodamy samą tę zmianę
        maski               osobny przebieg dla każdego podzbioru źródeł. None, gdy źródeł jest więcej niż trzy. Wszędzie dwie liczby:
                            "Q" (Q z przebiegu maski, K i V z A) i "pelna" (Q, K i V z przebiegu maski).
            masks           [{"mask": 3, "sources": ["L15.H6", "L15.H7"], "h": {"D": {"Q", "pelna"}}, "q": {"D": ..}}]. Bit i maski oznacza, że źródło nr i
                            jest zastąpione. Maska 0 to A, a D to zmiana względem niej.
            interactions    [{"sources": [..], "h": {"wektory": {"Q", "pelna"}, "energia": {"Q", "pelna"}}, "q": ..}] dla każdej pary i dla trójki.
                            wektory: średni kwadrat długości różnicy mieszanej wektorów, dla pary f(12) - f(1) - f(2) + f(0).
                            energia: ta sama różnica mieszana średnich ||h||² (albo ||q||²). Może mieć dowolny znak i nie mówi o interakcji wektorów.
    wiersze     te same miary jako płaska lista, jeden wiersz na tekst i grupę. Nazwy pól jak w exchange.py, miary na Q mają końcówkę _q.
        document_id         numer tekstu w rows, od 0, zapisany jako tekst
        mask, source_heads  zastąpione są wszystkie źródła, więc mask ma same jedynki
        intervention        zero, mean, donor albo constant
        components          części grupy: attn16 i ffn16, a gdy grupa ma tylko część głowic warstwy, ich nazwy, np. L16.H3
    checks      największe błędy kontroli, względem największej liczby: suma składników (sum), dodawanie Q przy skali normy z A (linear), Q w widoku ze
                wszystkimi grupami i w B (full), tożsamość ||d - s - e||² = S + N - 2 iloczyn_S + 2 iloczyn_ME (identity).
                None znaczy „nie dotyczy”: porównywane liczby są zerami.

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
    masks                       {"h": [N, 2**S, 2, T, d], "q": [N, 2**S, 2, T, n]}: głowica r dla każdego podzbioru źródeł. Bit i numeru maski to źródło
                                nr i. Wariant 0: tylko Q z przebiegu maski, wariant 1: pełna zmiana. Pusty słownik, gdy źródeł jest więcej niż trzy.
    checks                      jak w run, bez identity
Gdy tablice zajęłyby ponad 1 GB, raw odmawia przed liczeniem.
"""

from hashlib import sha256
from itertools import combinations
import re
import time
from types import SimpleNamespace

import numpy as np

from .batch import multiply
from .causes import code_version, pad
from .model import FILES, REVISION, Piece, parse_piece, rope, rotate, scale, silu, softmax
from .runner import Runner


FORMAT = "drogi sygnalu 1.1"
METHODS = {"zero": "wynik źródeł zamieniony na zero",
           "srednia": "wynik źródeł zamieniony na średnią z osobnych tekstów, osobno dla słowa 0, słowa 1 i dalszych. Każdy tekst waży tyle samo",
           "dawca": "wynik źródeł wzięty z innego tekstu o tej samej liczbie słów",
           "stala": "wynik źródeł zamieniony na podany wektor"}
INTERVENTIONS = {"zero": "zero", "srednia": "mean", "dawca": "donor", "stala": "constant"}   # Nazwy w wierszach.
CHECKS = {"sum": "suma składników", "linear": "dodawanie przyrostów Q", "full": "Q w widoku ze wszystkimi grupami i w pełnej zmianie",
          "identity": "tożsamość S, N i iloczynów"}
ENERGY = "Maski źródeł: interakcja energii (różnica mieszana kwadratów długości) nie oznacza interakcji wektorów. O wektorach mówi osobna liczba."
VARIANTS = ("Q", "pelna")
CODE = ("batch.py", "causes.py", "model.py", "paths.py", "rules.py", "runner.py")
FIRST = 2             # Mierzymy od tego słowa.
MAX_GROUPS = 6
MAX_MASKED = 3        # Dla tylu źródeł liczymy wszystkie podzbiory.
LIMIT = 1e-9          # Dopuszczalny błąd kontroli, względem największej liczby.
SIZE = 32_000_000     # Tyle liczb FP64 trzymamy naraz w run.
RAW = 10 ** 9         # Tyle bajtów może zająć raw.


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
        """RoPE dla kolejnych słów, z tablic FP32 zwykłego przebiegu."""
        return rotate(x, *(table.astype(np.float64) for table in rope(self.cfg, x.shape[-2])))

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
            progress=None, stopped=lambda: False, rodziny=None):
        """Miary dla każdego tekstu. Układ opisuje początek pliku."""
        started, rows = time.time(), list(rows)
        for name, given in (("Opisów tekstów", texts), ("Rodzin", rodziny)):
            if given is not None and len(given) != len(rows):
                raise ValueError(f"{name} jest {len(given)}, a tekstów {len(rows)}. Liczby muszą być równe.")
        if any(x is not None and not isinstance(x, str) for x in rodziny or ()):
            raise ValueError("Rodzina to nazwa, czyli tekst, albo None.")
        job = self._prepare(rows, sources, reader, method, groups, fit_rows, donors, constants, channels)
        blocks, block = [], []
        for n in sorted(job.kept, key=lambda n: len(job.rows[n])):
            if block and self._numbers(job, len(block) + 1, len(job.rows[n])) > SIZE:
                blocks.append(block)
                block = []
            block.append(n)
        blocks.append(block)
        found, checks, broken = {}, dict.fromkeys(CHECKS), False
        for k, which in enumerate(blocks):
            if broken := bool(stopped()):
                break
            r = self._block(job, which)
            values, identity = self._values(job, r)
            found.update(zip(which, values))
            checks = {key: worst([checks[key], v]) for key, v in {**r["checks"], "identity": identity}.items()}
            if progress:
                progress(k + 1, len(blocks), "drogi")
        notes = [f"Tekst {n + 1} odrzucony: {why}." for n, why in job.short.items()]
        if donors is not None:
            notes += [f"Uwaga: w tekście {n + 1} dawca jest tym samym tekstem, więc nic się nie zmienia." for n in job.kept if job.donors[n] == job.rows[n]]
        if len(job.sources) > MAX_MASKED:
            notes.append(f"Źródeł jest {len(job.sources)}, więc masek nie ma. Liczymy je najwyżej dla {MAX_MASKED}.")
        elif len(job.sources) > 1:
            notes.append(ENERGY)
        wrong = [CHECKS[key] for key, v in checks.items() if v is not None and not v <= LIMIT]
        if wrong:
            notes.append(f"BŁĄD KONTROLI: {', '.join(wrong)}. Nie ufaj wynikom.")
        if found and None in checks.values():
            notes.append(f"Kontrola nie dotyczy tych danych, bo porównuje same zera: {', '.join(CHECKS[key] for key, v in checks.items() if v is None)}.")
        if broken:
            notes.append(f"Przerwane. Zmierzone teksty: {len(found)} z {len(job.kept)}. Reszta to „nie zmierzono”.")
        files = getattr(self.m, "files", None)
        empty = dict.fromkeys(("n", "words", "h_suma", "h_kwadrat", "h", "q", "channels", "maski"))
        table = [{"text": texts[n] if texts else None, "rodzina": rodziny[n] if rodziny else None, "ids": r, "donor": job.donors[n] if job.donors else None,
                  "reason": job.short.get(n) or (None if n in found else "nie zmierzono"), **(found.get(n) or empty)} for n, r in enumerate(job.rows)]
        return {
            "format": FORMAT, "model": self.m.name, "revision": REVISION if files == FILES else None, "files": files, "code": code_version(CODE),
            "sources": [str(p) for p in job.sources], "reader": str(job.reader), "method": method, "method_text": METHODS[method],
            "groups": [{"name": name, "parts": [str(p) for p in parts]} for name, parts in job.groups.items()],
            "channels": {name: [str(Piece("H", l, h)) for h in heads] for name, (l, heads) in job.channels.items()},
            "tokens_sha256": digest(job.rows), "mean": job.about, "donors_sha256": digest(job.donors) if job.donors else None,
            "constants": {str(p): v.tolist() for p, v in zip(job.sources, job.constants)} if method == "stala" else None,
            "first_word": FIRST, "unit": "kwadrat długości, średnia po słowach od 2",
            "texts": table, "wiersze": self._flat(job, table), "checks": {**checks, "limit": LIMIT, "ok": not wrong if found else None},
            "notes": notes, "stopped": broken, "seconds": round(time.time() - started, 1)}

    def raw(self, rows, sources, reader, method, groups=None, fit_rows=None, donors=None, constants=None, channels=()):
        """Wszystkie tablice naraz. Układ opisuje początek pliku."""
        job = self._prepare(rows, sources, reader, method, groups, fit_rows, donors, constants, channels, RAW)
        r = self._block(job, job.kept)
        real, checks = r.pop("real"), r.pop("checks")

        def hide(x):
            if isinstance(x, dict):
                return {k: hide(v) for k, v in x.items()}
            np.copyto(x, np.nan, where=~real.reshape(len(x), *[1] * (x.ndim - 3), -1, 1))   # W miejscu, bez drugiej kopii.
            return x
        return {"index": np.array(job.kept), "real": real, "groups": list(job.groups), "checks": checks, **hide(r)}

    # Przygotowanie.
    def _prepare(self, rows, sources, reader, method, groups, fit_rows, donors, constants, channels, limit=None):
        """Sprawdź wszystko przed liczeniem i policz średnie. limit to najwięcej bajtów, gdy wszystkie teksty mają być w pamięci naraz."""
        rows, donors, fit_rows = ([list(map(int, r)) for r in x] if x is not None else None for x in (rows, donors, fit_rows))
        sources = [self._piece(p) for p in listed(sources)]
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
        if donors is not None:
            if len(donors) != len(rows):
                raise ValueError(f"Dawców jest {len(donors)}, a tekstów {len(rows)}. Każdy tekst potrzebuje jednego dawcy.")
            for n, (r, d) in enumerate(zip(rows, donors)):
                if len(r) != len(d):
                    raise ValueError(f"Tekst {n + 1} ma tokenów: {len(r)}, a jego dawca: {len(d)}. Te liczby muszą być równe.")
        parts = [*sources, Piece("MLP", s)]
        for l in range(s + 1, t):
            parts += [*(Piece("H", l, h) for h in range(self.cfg.heads)), Piece("MLP", l)]
        job = SimpleNamespace(rows=rows, sources=sources, heads=[p.index for p in sources], reader=reader, method=method, donors=donors, parts=parts,
                              short=short, kept=kept, about=None, constants=None)
        job.groups = self._groups(groups, job)
        job.channels = {}
        for entry in channels:
            heads = self._expand(listed(entry), parts, True)
            name = "+".join(map(str, listed(entry)))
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
            try:
                vectors = [np.asarray(v) for v in constants]
            except (ValueError, TypeError):   # Np. wiersze różnej długości albo sama liczba.
                vectors = []
            if [v.shape for v in vectors] != [(self.cfg.head,)] * len(sources) or any(v.dtype.kind not in "iuf" or not np.isfinite(v).all() for v in vectors):
                raise ValueError(f"Każda głowica źródłowa potrzebuje jednego wektora: {self.cfg.head} skończonych liczb.")
            job.constants = np.array(vectors, np.float64)
        if limit is not None and (need := 8 * self._numbers(job, len(kept), max(len(rows[n]) for n in kept))) > limit:
            raise ValueError(f"Wszystkie tablice naraz zajęłyby około {need / 1e9:.1f} GB, a granica to {limit / 1e9:.0f} GB. "
                             "Podaj mniej tekstów, krótsze teksty albo mniej grup.")
        if method == "srednia":
            self._mean(job, fit_rows)
        return job

    def _numbers(self, job, count, length):
        """Ile liczb FP64 zajmuje blok tekstów: tablice wyniku i największe tablice robocze."""
        c, S, G, C = self.cfg, len(job.sources), len(job.groups), len(job.channels)
        M = 2 ** S if S <= MAX_MASKED else 0
        look = 3 * c.head + 2 * length + c.width                            # Jeden widok głowicy czytającej.
        states = 3 + len(job.parts) + G + 7 * C + 2 ** G + M                # Stany o pełnej szerokości.
        work = 2 * c.heads * (4 * c.head + length) + (2 ** G + M) * (length + c.width)
        return count * length * (states * c.width + S * c.head + (2 ** G + 1 + 3 * C + 2 * M) * look + 2 * M * (c.width + c.head) + work)

    def _known(self, p):
        """Część podana nazwą albo jako Piece. Jedno i drugie przechodzi to samo sprawdzenie."""
        known = parse_piece(str(p) if isinstance(p, Piece) else p, self.cfg)
        if isinstance(p, Piece) and known != p:
            raise ValueError(f"Nie znam części {p!r}.")
        return known

    def _piece(self, p):
        p = self._known(p)
        if p.kind != "H":
            raise ValueError(f"Źródło i część czytająca to całe głowice, a nie {p}.")
        return p

    def _expand(self, names, parts, channel=False):
        """Nazwy części zamień na składniki. L16.uwaga to wszystkie głowice warstwy, w warstwie źródeł same źródła. W kanale L16.V1 to głowice grupy V1."""
        out = []
        for name in (x for entry in names for x in ([entry] if isinstance(entry, Piece) else [x.strip() for x in str(entry).split("+")])):
            if isinstance(name, str) and re.fullmatch(r"L\d+\.uwaga", name):
                layer = self._known(name.removesuffix(".uwaga")).layer
                new = [p for p in parts if p.kind == "H" and p.layer == layer]
            else:
                part = self._known(name)
                new = [p for p in parts if p == part or channel and part.kind == "V" and (p.kind, p.layer, self.m.group(p.index)) == ("H", part.layer, part.index)]
            if not new:
                raise ValueError(f"{name} nie jest składnikiem tej zmiany. Składniki: {', '.join(map(str, parts))}.")
            out += new
        return out

    def _groups(self, groups, job):
        if groups is None:
            groups = {f"L{l}.{x}": [f"L{l}.{x}"] for l in range(job.parts[0].layer, job.reader.layer) for x in ("uwaga", "MLP")}
        if not 1 <= len(groups) <= MAX_GROUPS:
            raise ValueError(f"Grup może być od 1 do {MAX_GROUPS}, a jest {len(groups)}. Połącz składniki we własne grupy.")
        groups = {name: self._expand(listed(parts), job.parts) for name, parts in groups.items()}
        used = [p for parts in groups.values() for p in parts]
        wrong = [str(p) for p in job.parts if used.count(p) != 1]
        if wrong or not all(groups.values()):
            raise ValueError(f"Każdy składnik musi być w dokładnie jednej grupie, a grupa nie może być pusta. Do poprawy: {', '.join(wrong) or 'pusta grupa'}.")
        return groups

    def _mean(self, job, rows):
        """Trzy średnie wyników źródeł: dla słowa 0, słowa 1 i dalszych słów. Najpierw średnia w tekście, potem po tekstach. [3, źródła, liczby]"""
        if {tuple(r) for r in rows} & {tuple(r) for r in job.rows}:
            raise ValueError("Średnia ma pochodzić z innych tekstów niż badane.")
        total, count, words = np.zeros((3, len(job.heads), self.cfg.head)), np.zeros(3, int), np.zeros(3, int)
        for r in rows:
            if not r:
                raise ValueError("Tekst do średniej jest pusty.")
            z = self._sources(job, r)[1]
            for k, part in enumerate((z[:, :1], z[:, 1:2], z[:, 2:])):
                if part.shape[1]:   # Tekst bez dalszych słów nie wchodzi do trzeciej średniej.
                    total[k] += part.mean(1)
                    count[k] += 1
                    words[k] += part.shape[1]
        if not count.all():
            raise ValueError("Teksty do średniej muszą mieć słowo 0, słowo 1 i co najmniej jedno dalsze.")
        job.means = total / count[:, None, None]
        job.about = {"texts": len(rows), "sha256": digest(rows), "words": words.tolist()}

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
        """Jak _count. Za duża liczba to błąd: kwadrat w normie dałby nieskończoność, a potem skalę 0, czyli zwykłe zera bez śladu."""
        try:
            with np.errstate(over="raise"):
                return self._count(job, which)
        except FloatingPointError:
            raise ValueError("Liczby w obliczeniach są za duże. Sprawdź wagi modelu i podane wektory.") from None

    def _count(self, job, which):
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

        def after(l, x, z):
            x = x + e.join(l, z)
            return x + e.mlp(l, x)
        for l in range(s, t):
            wa, va, za = heads(l, a)
            if l == s:
                za[:, job.heads] = own
                zb = za.copy()
                zb[:, job.heads] = new
                clean = za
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
        has = (np.arange(2 ** G)[:, None] >> np.arange(G) & 1).astype(bool)
        states = np.repeat(a[:, None], 2 ** G, 1)
        for p in job.parts:   # Zawsze w tej samej kolejności: źródła, MLP warstwy s, głowice i MLP dalszych warstw.
            g = next(g for g, group in enumerate(job.groups.values()) if p in group)
            states[:, has[:, g]] += parts[str(p)][:, None]

        def keys(x):
            k, v = (e.project(t, kind, x, [job.reader.index]) for kind in "kv")
            return e.turn(k), v
        ka, va = keys(a)
        views = self._look(job, states, ka, va)
        full = {name: x[:, 0] for name, x in self._look(job, b[:, None], *keys(b)).items()}
        for c in channels.values():
            c["views"] = self._look(job, a[:, None] + np.stack([c["v"], c["qk"], c["whole"]], 1), ka, va)
        masks, S = {}, len(job.sources)
        if S <= MAX_MASKED:   # Osobny przebieg dla każdego podzbioru źródeł. Maska 0 to A, a ostatnia to B.
            runs = []
            for m in range(2 ** S):
                x, z = start, clean.copy()
                for i, h in enumerate(job.heads):
                    if m >> i & 1:
                        z[:, h] = new[:, i]
                for l in range(s, t):
                    x = after(l, x, z if l == s else heads(l, x)[2])
                runs.append(x)
            kv = [np.concatenate(x, 1) for x in zip(*map(keys, runs))]
            runs = np.stack(runs, 1)
            pair = [self._look(job, runs, *x) for x in ((ka, va), kv)]
            masks = {key: np.stack([x[key] for x in pair], 2) for key in ("h", "q")}
        for x in (a, b, *(r[key] for r in (views, full, masks, *(c["views"] for c in channels.values())) if r for key in ("h", "q"))):
            bad = ~np.isfinite(x).all(-1) & real.reshape(len(x), *[1] * (x.ndim - 3), -1)
            if bad.any():
                raise ValueError(f"Tekst {which[np.argwhere(bad)[0][0]] + 1}: w obliczeniach jest NaN albo nieskończoność. Sprawdź wagi modelu i podane wektory.")

        def most(x):
            return np.abs(np.moveaxis(x, -2, 1)[real]).max()

        def error(got, want):
            """Największa różnica względem największej liczby. Same zera: None, czyli nie dotyczy."""
            size = max(most(got), most(want))
            return float(most(got - want) / size) if size else None
        # Druga kontrola trzyma skalę normy z A, więc Q jest wtedy liniowe w stanie.
        q0 = e.project(t, "q", states, [job.reader.index], scale(a, self.cfg.eps)[:, None])[..., 0, :, :]
        linear = [error(x, x[:, :1] + np.einsum("ug,ngtd->nutd", has.astype(float), x[:, [1 << g for g in range(G)]] - x[:, :1])) for x in (q0, e.turn(q0))]
        size = max(most(a), most(b))
        gap = float(most(changes.sum(1) - (b - a)) / size) if size else None
        return {"real": real, "replacement": new, "start": start, "before": a, "after": b, "parts": parts, "changes": changes, "views": views,
                "full": full, "channels": channels, "masks": masks,
                "checks": {"sum": gap, "linear": worst(linear), "full": error(views["q"][:, -1], full["q"])}}

    def _values(self, job, r):
        """Miary ze specyfikacji, po jednym słowniku na tekst, i największy błąd tożsamości."""
        measured = r["real"].copy()
        measured[:, :FIRST] = False
        count, G = measured.sum(1), len(job.groups)
        every, only = 2 ** G - 1, [1 << g for g in range(G)]
        without = [every - u for u in only]

        def dot(x, y):
            """Suma iloczynów po mierzonych słowach: [teksty, ..]. Dopełnienie i słowa 0, 1 wypadają."""
            return np.where(measured.reshape(len(count), *[1] * (x.ndim - 3), -1), (x * y).sum(-1), 0).sum(-1)

        def mean(x, y):
            return dot(x, y) / count.reshape(-1, *[1] * (x.ndim - 3))

        def size(x):
            return mean(x, x)

        def cos(x, y):
            length = np.sqrt(dot(x, x)) * np.sqrt(dot(y, y))
            return np.divide(dot(x, y), length, out=np.full(length.shape, np.nan), where=length > 0)

        def mixed(x):
            """Różnica mieszana każdego podzbioru źródeł. Oś 1 to maski."""
            x = x.copy()
            for i in range(len(job.sources)):
                with_i = [m for m in range(x.shape[1]) if m >> i & 1]
                x[:, with_i] -= x[:, [m - (1 << i) for m in with_i]]
            return x
        out, masks, V, identity = {}, {}, r["views"], []
        for key in ("h", "q"):
            x = V[key]
            none, whole, alone, rest = x[:, :1], x[:, every:], x[:, only] - x[:, :1], x[:, without] - x[:, :1]
            out[key] = o = {"D": size(whole - none)[:, 0], "S": size(alone), "N": size(whole - x[:, without]), "E": size(rest),
                            "iloczyn_S": mean(alone, whole - none), "iloczyn_ME": mean(alone, rest)}
            direct, terms = size(whole - none - alone - rest), (o["S"], o["N"], -2 * o["iloczyn_S"], 2 * o["iloczyn_ME"])
            # Zmiany to różnice liczb wielkości x, więc ich kwadraty mają zaokrąglenia proporcjonalne także do niej.
            biggest = direct + sum(map(np.abs, terms))
            scales = np.sqrt(biggest) * np.sqrt(biggest + size(x).max(1, keepdims=True))
            if scales.any():
                identity.append(float((np.abs(direct - sum(terms))[scales > 0] / scales[scales > 0]).max()))
            if r["masks"]:
                y = r["masks"][key]
                masks[key] = {"D": size(y - y[:, :1]), "wektory": size(mixed(y)), "energia": mixed(size(y))}
            if key == "h":
                out[key] |= {"pelna": size(r["full"]["h"] - none[:, 0]), "cos": cos(alone, whole - none)}
        ways = ("v", "qk", "whole")
        for name, c in r["channels"].items():
            alone = {key: c["views"][key] - V[key][:, :1] for key in ("h", "q")}
            out.setdefault("channels", {})[name] = {
                "size": {way: size(c[way]) for way in (*ways, "rest")}, "S": size(alone["h"]), "q_S": size(alone["q"]),
                "cos": cos(alone["h"], V["h"][:, every:] - V["h"][:, :1])}

        base = V["h"][:, 0]
        total, square = np.where(measured[..., None], base, 0).sum(1), dot(base, base)
        names = [str(p) for p in job.sources]

        def chosen(m):
            return [p for i, p in enumerate(names) if m >> i & 1]

        def both(n, m, *wanted):
            return {key: {k: dict(zip(VARIANTS, map(number, masks[key][k][n, m]))) for k in wanted} for key in ("h", "q")}
        # Interakcje: najpierw pary, potem trójka.
        several = [sum(1 << i for i in x) for k in range(2, len(names) + 1) for x in combinations(range(len(names)), k)]

        def one(n):
            table = {key: {k: number(v[n]) if v.ndim == 1 else dict(zip(job.groups, map(number, v[n]))) for k, v in out[key].items()} for key in ("h", "q")}
            return {"n": int(count[n]), "words": int(count[n]), "h_suma": [number(v) for v in total[n]], "h_kwadrat": number(square[n]), **table, "channels": {
                name: {k: {way: number(x[n]) for way, x in v.items()} if k == "size" else dict(zip(ways, map(number, v[n]))) for k, v in c.items()}
                for name, c in out.get("channels", {}).items()},
                "maski": {"masks": [{"mask": m, "sources": chosen(m), **both(n, m, "D")} for m in range(2 ** len(names))],
                          "interactions": [{"sources": chosen(m), **both(n, m, "wektory", "energia")} for m in several]} if masks else None}
        return [one(n) for n in range(len(count))], worst(identity)

    def _flat(self, job, table):
        """Jeden wiersz na tekst i grupę, w nazwach z exchange.py."""
        def components(parts):
            out = []
            for l in range(job.parts[0].layer, job.reader.layer):
                mine, every = ([p for p in x if p.kind == "H" and p.layer == l] for x in (parts, job.parts))
                out += [f"attn{l}"] if len(mine) == len(every) else map(str, mine)
                out += [f"ffn{l}"] * (Piece("MLP", l) in parts)
            return out
        key = {"source_layer": job.sources[0].layer, "source_heads": job.heads, "mask": 2 ** len(job.heads) - 1, "intervention": INTERVENTIONS[job.method],
               "target": str(job.reader), "view": "Q_only", "normalization": "recomputed"}

        def value(x, name, group):
            x = x and x[name]
            return x[group] if isinstance(x, dict) else x
        return [{"document_id": str(n), "rodzina": x["rodzina"], **key, "components": components(parts), **{k: x[k] for k in ("n", "h_suma", "h_kwadrat")},
                 **{k: value(x["h"], k, group) for k in ("D", "pelna", "S", "N", "E", "iloczyn_S", "iloczyn_ME", "cos")},
                 **{f"{k}_q": value(x["q"], k, group) for k in ("D", "S", "N", "E", "iloczyn_S", "iloczyn_ME")}}
                for n, x in enumerate(table) for group, parts in job.groups.items()]


def listed(x):
    """Jedna nazwa albo część też jest listą."""
    return [x] if isinstance(x, (str, Piece)) else list(x)


def worst(errors):
    """Największy błąd. None, czyli „nie dotyczy”, pomijamy."""
    return max((v for v in errors if v is not None), default=None)


def number(v):
    """Liczba do JSON. NaN powstaje tu tylko z braku kierunku, a dane z NaN odrzuca _block."""
    if np.isinf(v):
        raise ValueError("Wynik nie mieści się w zakresie liczb FP64.")
    return None if np.isnan(v) else float(v)


def digest(rows):
    """SHA-256 tokenów: długość i tokeny każdego tekstu jako liczby 64-bitowe, tak jak w mapie przyczyn."""
    return sha256(np.asarray([i for r in rows for i in (len(r), *r)], "<i8").tobytes()).hexdigest()
