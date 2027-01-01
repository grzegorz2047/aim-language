"""Porównanie A/B: gdzie dwa przebiegi się rozchodzą i która część za to odpowiada.

Strona to zdanie, zmiany i wagi. Obie strony liczy ta sama funkcja (_Walk.go), więc dla A = B każda różnica jest dokładnie zerem.

Różnicę mierzymy na dwa sposoby:
    odległość odpowiedzi    suma (p_A - p_B) * (ln p_A - ln p_B) po wszystkich słowach, w natach. Zero tylko dla takich samych
                            szans. Zamiana stron jej nie zmienia.
    zmiana szansy słowa     ln p_B - ln p_A dla śledzonego słowa. Zamiana stron odwraca znak.

Przyczyny szukamy z dwóch stron, za każdym razem dla jednej części:
    w B część z A           o ile maleje odległość od A
    w A część z B           o ile maleje odległość od B
Wartość ujemna znaczy, że po zamianie jest dalej niż było. Gdy części dodają się niezależnie, a różnica jest mała, obie listy się
zgadzają. Rozbieżność list mówi więc, że znaczenie części zależy od reszty sieci.
"""

import time

import numpy as np

from . import weights
from .causes import MAX_TEXTS, Stopped, code_version, spread
from .runner import Runner, Trace, parse_edit
from .model import scale


FORMAT = "porownanie ab 1"
LIMIT = 0.1   # Od takiej części wielkości stanu różnicę nazywamy znaczącą. To umowa, na stronie można ją zmienić.
PLACES = {"koniec": "odpowiedź po ostatnim słowie", "wszystkie": "odpowiedź po każdym słowie"}
CODE = ("ab.py", "causes.py", "model.py", "rules.py", "runner.py", "weights.py")


class Side:
    """Jedna strona porównania. texts może być None, gdy znamy same tokeny."""

    def __init__(self, model, rows, texts=None, edits=(), about=None, chat=False):
        self.model, self.rows, self.texts, self.chat = model, [list(map(int, r)) for r in rows], texts, chat
        self.edits = [parse_edit(e, model.cfg) if isinstance(e, str) else e for e in edits]
        self.about = about or {"kind": "bez zmian"}


class _Walk(Runner):
    """Przebieg z podmianą wyników wybranych części na wyniki z drugiego przebiegu."""

    def check(self, ids, edits, chat):
        """Czy zmiany pasują do długości zdania."""
        for e in edits:
            if e.pos is not None and e.pos >= len(ids) or e.source is not None and e.source >= len(ids):
                raise ValueError(f"W zmianie {e.text!r} jest numer słowa spoza zdania (0–{len(ids) - 1}).")
            if e.donor is not None and len(other := self.m.encode(e.donor, chat)) != len(ids):
                raise ValueError(f"Zdanie do wstawienia ma {len(other)} tokenów, a bieżące {len(ids)}. Wstawianie wymaga tej samej liczby.")

    def sources(self, edits, chat):
        """Przebiegi zdań, z których zmiany typu L3.H1<-zdanie i L0.H0->L1.Q0<-zdanie biorą wynik."""
        return {text: self.go(self.m.encode(text, chat)) for text in {e.donor for e in edits if e.donor is not None}}

    def go(self, ids, edits=(), others=None, parts=(), donor=None, host=None, start=0):
        """Cały przebieg. Wyniki części z listy parts pochodzą z przebiegu donor. Warstwy przed start bierzemy z host."""
        T, parts, others = len(ids), set(parts), others or {}
        t = Trace(ids, edits)
        t.others = others
        if start:
            for name in Trace.LISTS:
                setattr(t, name, list(getattr(host, name)[:start]))
            x = host.resid[start]
        else:
            x = donor.resid[0] if "emb" in parts else self.m.emb[np.asarray(ids)]
        for l in range(start, self.cfg.layers):
            here = [e for e in edits if e.piece.layer == l]
            t.resid.append(x)
            t.s1.append(scale(x, self.cfg.eps))
            q, a, v, z = self._attend(l, x)
            q, a, z = self._edit_attention(t, l, x, q, a, v, z, here, others)
            heads = [h for h in range(self.cfg.heads) if f"L{l}.H{h}" in parts]
            if heads:
                z = z.copy()
                z[heads] = donor.z[l][heads]
            t.attn.append(a); t.q.append(q); t.v.append(v); t.z.append(z)
            x = x + z.transpose(1, 0, 2).reshape(T, -1) @ self.m.layers[l].o.T
            t.mid.append(x)
            t.s2.append(scale(x, self.cfg.eps))
            g, act = self.mlp(l, x)
            act = donor.act[l] if f"L{l}.MLP" in parts else self._edit_mlp(t, l, x, act, here, others)
            t.gate.append(g); t.act.append(act)
            x = x + act @ self.m.layers[l].down.T
            if f"L{l}.stan" in parts:
                x = self._edit_state(l, x, [e for e in donor.edits if e.piece.layer == l], donor.others)
            else:
                x = self._edit_state(l, x, here, others)
        t.resid.append(x)
        for e in donor.edits if "out" in parts else edits:
            if e.mode == "cut" and e.piece.kind == "out":
                x = x - self._hidden(t, e, (donor if "out" in parts else t).others)
        t.end = x
        return t


def log_chances(logits):
    x = logits.astype(np.float64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def distance(a, b):
    """Odległość odpowiedzi w każdym miejscu, w natach."""
    return ((np.exp(a) - np.exp(b)) * (a - b)).sum(-1)


def relative(a, b):
    """Długość różnicy dzielona przez średnią długość obu stanów, dla każdego słowa. Zero tylko przy identycznych liczbach."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    size = (np.linalg.norm(a, axis=-1) + np.linalg.norm(b, axis=-1)) / 2
    return np.linalg.norm(b - a, axis=-1) / np.where(size == 0, 1, size)


def first(rows, limit=0.0):
    """Pierwsze miejsce z różnicą: najpierw etap, potem słowo. Próg 0 oznacza jakąkolwiek różnicę."""
    for n, row in enumerate(rows):
        for word, v in enumerate(row):
            if v > 0 and v >= limit:
                return {"stage": n, "word": word, "size": v}
    return None


def lasting(other):
    """Dla każdego słowa: od której warstwy odpowiedzi różnią się już do samego końca. None, gdy na końcu są takie same."""
    out = []
    for column in np.asarray(other, bool).T:
        same = np.flatnonzero(~column)
        out.append(None if not column[-1] else int(same[-1]) + 1 if len(same) else 0)
    return out


def stages(cfg):
    """Nazwy kolejnych miejsc porównania, zgodne z wierszami tabeli różnic."""
    return ["start", *(f"L{l} {s}" for l in range(cfg.layers) for s in ("uwaga", "MLP")), "odpowiedź"]


def _stop(checks):
    if checks():
        raise Stopped


class Pair:
    """Para przebiegów jednego zdania."""

    def __init__(self, a, b, n, differ, where, target):
        self.sides, self.differ = (a, b), differ   # differ: części o różnych wagach.
        self.walks = [_Walk(s.model) for s in self.sides]
        self.ids = [s.rows[n] for s in self.sides]
        self.runs = [w.go(i, s.edits, w.sources(s.edits, s.chat)) for w, s, i in zip(self.walks, self.sides, self.ids)]
        T = len(self.ids[0])
        self.places = np.arange(T) if where == "wszystkie" else np.array([T - 1])
        self.logs = [self.answer(w, t) for w, t in zip(self.walks, self.runs)]
        self.targets = self._targets(where, target)

    def answer(self, walk, t):
        if not all(np.isfinite(x).all() for x in (*t.resid, *t.mid, t.end)):
            raise ValueError("Zmiana daje liczby poza zakresem FP32, więc nie ma czego porównać. Użyj mniejszej wartości.")
        return log_chances(walk.answer_logits(t.end[self.places]))

    def _targets(self, where, target):
        """Śledzone słowa. Domyślny wybór nie zależy od kolejności stron."""
        if target is not None:
            return [target] * len(self.places)
        if where == "wszystkie" and self.ids[0] == self.ids[1]:
            return [*self.ids[0][1:], None]   # Prawdziwe następne słowa.
        a, b = (np.exp(x) for x in self.logs)
        return [int((abs(p - q) if (p != q).any() else p).argmax()) for p, q in zip(a, b)]

    def chance(self, logs):
        """Średni logarytm szansy śledzonych słów."""
        found = [row[t] for row, t in zip(logs, self.targets) if t is not None]
        return float(np.mean(found)) if found else np.nan

    def look(self):
        """Gdzie strony się rozchodzą. Same przebiegi, bez podmian."""
        (wa, wb), (a, b) = self.walks, self.runs
        rows = [relative(a.resid[0], b.resid[0])]
        for l in range(wa.cfg.layers):
            rows += [relative(a.mid[l], b.mid[l]), relative(a.resid[l + 1], b.resid[l + 1])]
        tops, chances = [], []
        for w, t in zip(self.walks, self.runs):   # Odczyt ze stanów pośrednich to rachunek, a nie to, co sieć mówi.
            tops.append([w.answer_logits(x).argmax(-1) for x in t.resid[1:-1]])
            last = w.answer_logits(t.end)
            tops[-1].append(last.argmax(-1))
            chances.append(np.exp(log_chances(last).max(-1)))
            t.shown = last - last.mean(-1, keepdims=True, dtype=np.float64)
        rows.append(relative(a.shown, b.shown))
        del a.shown, b.shown
        other = np.array(tops[0]) != np.array(tops[1])
        since = lasting(other)
        word = self.sides[0].model.word
        return {"rel": [[float(f"{v:.6g}") for v in r] for r in rows],
                "words": [[word(i) for i in ids] for ids in self.ids],
                "answers": [[[word(i) for i in r] for r in t] for t in tops], "top": [[round(float(p), 6) for p in c] for c in chances],
                "other": other.astype(int).tolist(),
                "since": since,   # Warstwa, od której odpowiedzi różnią się już do końca. None: na końcu są takie same.
                "word": next((i for i, s in enumerate(since) if s is not None), None)}

    def gap(self):
        return float(distance(*self.logs).mean())

    def same(self, part):
        """Czy podmiana tej części niczego nie zmieni, bo w obu przebiegach jest identyczna."""
        a, b = self.runs
        if self.differ:
            return part not in self.differ
        if part == "emb":
            return np.array_equal(a.resid[0], b.resid[0])
        if part == "out" or part.endswith(".stan"):
            return False
        layer, kind = part[1:].split(".")
        l = int(layer)
        return np.array_equal(a.act[l], b.act[l]) if kind == "MLP" else np.array_equal(a.z[l][int(kind[1:])], b.z[l][int(kind[1:])])

    def swap(self, host, parts):
        """Strona host (0 = A, 1 = B) z częściami z drugiej strony. Zwróć zapis i logarytmy szans."""
        side, run, donor = self.sides[host], self.runs[host], self.runs[1 - host]
        # Warstwy przed pierwszą podmianą są już policzone.
        start = min(0 if p == "emb" else side.model.cfg.layers if p in ("out", "norma") else int(p[1:].split(".")[0]) for p in parts)
        if self.differ:
            walk = _Walk(weights.swapped(side.model, self.sides[1 - host].model, parts))
            t = walk.go(self.ids[host], side.edits, walk.sources(side.edits, side.chat), host=run, start=start)
        else:
            walk = self.walks[host]
            t = walk.go(self.ids[host], side.edits, run.others, parts, donor, run, start)
        return t, self.answer(walk, t)


def parts_of(a, b, kind):
    cfg = a.model.cfg
    if kind == "wagi":
        return weights.names(cfg)
    found = ["emb"]
    for l in range(cfg.layers):
        found += [f"L{l}.H{h}" for h in range(cfg.heads)] + [f"L{l}.MLP"]
        if any(e.piece.layer == l and (e.piece.kind == "R" or e.piece.kind == "L" and e.mode == "patch") for s in (a, b) for e in s.edits):
            found.append(f"L{l}.stan")   # Zmiana wpisana wprost do stanu. Nie jest wynikiem żadnej głowicy ani MLP.
    if any(e.piece.kind == "out" for s in (a, b) for e in s.edits):
        found.append("out")
    return found


def compare(a, b, where="koniec", target=None, causes=True, limit=LIMIT, progress=None, stopped=lambda: False):
    """Porównaj strony a i b (Side). Zwróć opis gotowy do zapisania w JSON."""
    if where not in PLACES:
        raise ValueError(f"Miejsce pomiaru: {', '.join(PLACES)}.")
    if len(a.rows) != len(b.rows) or not 1 <= len(a.rows) <= MAX_TEXTS:
        raise ValueError(f"Obie strony potrzebują tyle samo zdań, od 1 do {MAX_TEXTS}. A ma {len(a.rows)}, a B {len(b.rows)}.")
    for n, (x, y) in enumerate(zip(a.rows, b.rows)):
        if len(x) != len(y):
            raise ValueError(f"Zdanie {n + 1}: w A jest {len(x)} tokenów, a w B {len(y)}. Porównanie słowo po słowie wymaga tej samej liczby.")
        if not x or any(not 0 <= i < a.model.cfg.vocab for i in (*x, *y)):
            raise ValueError("Numer tokenu spoza słownika.")
    if target is not None and (where != "koniec" or type(target) is not int or not 0 <= target < a.model.cfg.vocab):
        raise ValueError("Własne śledzone słowo działa tylko przy odpowiedzi po ostatnim słowie.")
    if a.model.cfg != b.model.cfg:
        raise ValueError("Strony mają modele o różnych kształtach.")
    for s in (a, b):   # Zanim zaczniemy liczyć, bo późny błąd zabrałby gotowe zdania.
        for n, row in enumerate(s.rows):
            try:
                _Walk(s.model).check(row, s.edits, s.chat)
            except ValueError as err:
                raise ValueError(f"Zdanie {n + 1}: {err}") from None
    known = weights.names(a.model.cfg)
    differ = [p for p in known if a.model is not b.model and not weights.same(a.model, b.model, p)]
    if differ and (a.rows != b.rows or [e.text for e in a.edits] != [e.text for e in b.edits]):
        raise ValueError("Strony różnią się wagami, a do tego zdaniem albo zmianami. Wybierz jedno, bo inaczej nie widać, co jest przyczyną.")
    kind = "wagi" if differ else "wyniki"
    started, N = time.time(), len(a.rows)
    names = parts_of(a, b, kind) if causes else []
    tell, done = progress or (lambda *x: None), 0
    total = N * (1 + 2 * len(names))
    dist, change = np.full(N, np.nan), np.full(N, np.nan)
    lists = [{p: np.full((N, 2), np.nan) for p in names} for _ in range(2)]   # [w B część z A, w A część z B]
    looks, targets, exact, whole, broken = [None] * N, [None] * N, [None] * N, [], False
    different, tracked = set(), set()
    try:
        for n in range(N):
            _stop(stopped)
            pair = Pair(a, b, n, differ, where, target)
            looks[n], dist[n] = pair.look(), pair.gap()
            chances = [pair.chance(x) for x in pair.logs]
            change[n] = chances[1] - chances[0]
            targets[n] = [None if t is None else a.model.word(t) for t in pair.targets]
            done += 1
            tell(done, total, "przebiegi A i B")
            todo = [p for p in names if not pair.same(p)]
            different |= set(todo)
            done += 2 * (len(names) - len(todo))
            for p in names:
                if p not in todo:   # Identyczna w A i B, więc podmiana nie zmienia ani jednego bitu.
                    lists[0][p][n] = lists[1][p][n] = 0
            for host in (1, 0) if todo else ():
                aim, stay = pair.logs[1 - host], chances[host]
                for p in todo:
                    _stop(stopped)
                    logs = pair.swap(host, [p])[1]
                    moved = pair.chance(logs)
                    lists[1 - host][p][n] = dist[n] - float(distance(aim, logs).mean()), stay - moved if host else moved - stay
                    done += 1
                    tell(done, total, "w B część z A" if host else "w A część z B")
            if names:   # Kontrola: wszystkie części naraz muszą dać dokładnie drugą stronę.
                exact[n] = all(np.array_equal(pair.swap(h, names)[0].end, pair.runs[1 - h].end) for h in (1, 0))
            whole.append(n)
            tracked.add(tuple(pair.targets))
    except Stopped:
        broken = True
        if whole:
            rest = [n for n in range(N) if n not in whole]
            for values in lists:
                for v in values.values():
                    v[rest] = np.nan
            dist[rest] = change[rest] = np.nan
            looks = [None if n in rest else x for n, x in enumerate(looks)]
    one_word = N == 1 or where == "wszystkie" and a.rows == b.rows or where == "koniec" and len(tracked) <= 1
    mean = float(np.nanmean(dist)) if not np.isnan(dist).all() else None

    def table(values):
        rows = []
        for p, v in values.items():
            gone, moved = spread(v[:, 0]), spread(v[:, 1] if one_word else None)
            row = {"part": p, "gone": gone, "share": None, "chance": moved}
            if p not in different and gone["effect"] is not None:
                row.update(gone=spread(None), chance=spread(None), reason="taka sama w A i B")
            elif gone["effect"] is None:
                row["reason"] = "nie zmierzono"
            else:
                over = float(np.mean(dist[~np.isnan(v[:, 0])]))
                row["share"] = gone["effect"] / over if over else None
            rows.append(row)
        return sorted(rows, key=lambda r: (r["gone"]["effect"] is None, -(r["gone"]["effect"] or 0)))
    notes = []
    if broken:
        notes.append(f"Przerwane. Pełne zdania: {len(whole)} z {N}." + (" Lista przyczyn pochodzi tylko z nich." if whole and names else
                     " Części bez pomiaru mają napis „nie zmierzono”." if names else ""))
    if mean == 0 and not any(first(x["rel"]) for x in looks if x):
        notes.append("A i B są identyczne. Każda porównana liczba ma różnicę dokładnie zero.")
    if kind == "wagi":
        notes.append("Część to tutaj wagi, a nie wynik z drugiego przebiegu. Wagi K i V są wspólne dla kilku głowic, więc najmniejsza część "
                     "to cała uwaga warstwy albo blok MLP, razem z normalizacją przed nimi. „emb” to tabela słów na wejściu i na wyjściu.")
    if not one_word:
        notes.append("Śledzone słowo nie jest wszędzie takie samo, więc zmiany jego szansy nie uśredniamy.")
    if any(x is False for x in exact):
        notes.append("BŁĄD KONTROLI: przywrócenie wszystkich części nie dało dokładnie drugiej strony. Nie ufaj liście przyczyn.")
    return {
        "format": FORMAT, "model": a.model.name, "code": code_version(CODE), "kind": kind, "where": where, "where_text": PLACES[where],
        "target": target, "limit": limit, "stages": stages(a.model.cfg), "causes": bool(causes),
        "sides": [{"model": s.model.name, "texts": s.texts, "rows": s.rows, "chat": s.chat, "edits": [e.text for e in s.edits], "weights": s.about,
                   "files": getattr(s.model, "files", None)} for s in (a, b)],
        "changed_weights": differ, "sentences": [None if x is None else {**x, "distance": float(dist[n]), "targets": targets[n],
                                                 "change": None if np.isnan(change[n]) else float(change[n]), "exact": exact[n]} for n, x in enumerate(looks)],
        "distance": spread(dist), "change": spread(change if one_word else None),
        "restore": table(lists[0]), "insert": table(lists[1]), "exact": None if not names or None in exact else all(exact),
        "notes": notes, "stopped": broken, "whole": len(whole), "seconds": round(time.time() - started, 1)}


def build(model, spec, other=None):
    """Zapis wag strony -> (model, opis). spec: None, {"round": "int4", "parts": [...]} albo {"other": True}."""
    if not spec:
        return model, {"kind": "bez zmian"}
    if spec.get("other"):
        if other is None:
            raise ValueError("Drugi model wskazuje się przy starcie: --model-b KATALOG.")
        return other, {"kind": "drugi katalog", "other": True}
    if spec.get("round") not in weights.BITS:
        raise ValueError(f"Zaokrąglenie: {', '.join(weights.BITS)}.")
    bits, parts = weights.BITS[spec["round"]], weights.parse_parts(spec.get("parts"), model.cfg)
    return weights.round_model(model, bits, parts), {"kind": "zaokrąglone", "round": spec["round"], "group": weights.GROUP, "parts": parts,
                                                     "rule": weights.RULE.format(limit=2 ** (bits - 1) - 1)}


def again(model, saved, other=None, **options):
    """Powtórz zapisane porównanie. Zwróć nowe i opis różnic."""
    bad = ValueError("To nie jest pełny zapis porównania A/B z tej wersji debuggera.")
    if not isinstance(saved, dict) or saved.get("format") != FORMAT:
        raise bad
    try:
        sides, cache = [], {}
        for s in saved["sides"]:
            if s["texts"] is not None and [model.encode(t, s["chat"]) for t in s["texts"]] != s["rows"]:
                raise ValueError("W zapisie zdania nie pasują do swoich tokenów.")
            spec, key = s["weights"] if s["weights"]["kind"] != "bez zmian" else None, repr(s["weights"])
            if key not in cache:   # Strony z tymi samymi wagami dostają ten sam model.
                cache[key] = build(model, spec, other)
            m, about = cache[key]
            if s["model"] != m.name:
                raise ValueError(f"Porównanie powstało na modelu {s['model']}, a wczytany jest {m.name}.")
            sides.append(Side(m, s["rows"], s["texts"], s["edits"], about, s["chat"]))
        new = compare(*sides, saved["where"], saved["target"], saved["causes"], saved["limit"], **options)

        def values(r):
            return {**{(k, x["part"], m): x[m]["values"] for k in ("restore", "insert") for x in r[k] for m in ("gone", "chance")},
                    **{("rel", n): [v for row in x["rel"] for v in row] for n, x in enumerate(r["sentences"]) if x},
                    "distance": r["distance"]["values"], "change": r["change"]["values"]}
        old, now = values(saved), values(new)
        gaps = [abs(x - y) for k in old.keys() & now.keys() if old[k] and now[k] for x, y in zip(old[k], now[k]) if x is not None and y is not None]
        new["repetition"] = {
            "compared": len(gaps), "largest": max(gaps) if gaps else None,
            "only_one": len(old.keys() ^ now.keys()) + sum(len(old[k] or ()) != len(now[k] or ()) for k in old.keys() & now.keys()),
            "same_answers": [x and x["answers"] for x in saved["sentences"]] == [x and x["answers"] for x in new["sentences"]],
            "same_code": saved["code"].get("sha256") == new["code"]["sha256"],
            "same_model": [s.get("files") for s in saved["sides"]] == [s["files"] for s in new["sides"]] if all(s["files"] for s in new["sides"]) else None}
    except (KeyError, TypeError, AttributeError, IndexError):
        raise bad from None
    return new, new["repetition"]
