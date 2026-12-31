"""Wspólne polecenia strony i wiersza poleceń. Każda metoda zwraca dane gotowe do JSON."""

import base64
from collections import OrderedDict
import threading
import time

import numpy as np

from . import rules
from .aimview import AimView
from . import ab
from .causes import MAX_TEXTS, SEED, Causes, repeated
from .findings import KINDS, Findings
from .model import parse_piece, softmax
from .runner import Runner, parse_edit
from .static import Static
from .trail import Trail


MAX_WORDS = 160
MIN_DROP = 0.1  # Wkład uznajemy za potwierdzony, gdy szansa słowa zmieni się o co najmniej 1/10 swojej wartości.
EXAMPLES = [
    "The capital of France is",
    "Lena has a blue bike. Marek has a red bike. The bike that Lena has is",
    "The cat sat on the mat. The cat sat on the",
    "The opposite of hot is",
    "One, two, three, four,",
]


class Session:
    def __init__(self, model, findings=None, examples=None):
        self.m, self.cfg = model, model.cfg
        self.runner, self.static = Runner(model), Static(model)
        self.aim_view = AimView(self.runner)
        self.found = findings or Findings()
        self.examples = examples or EXAMPLES
        self._runs, self._lock = OrderedDict(), threading.RLock()
        self.causes, self._job = Causes(model), {"state": "idle"}
        self.other, self._built = None, (None, None)   # Drugi model do porównania A/B i ostatnie zaokrąglenie.

    # Przebiegi.
    def _ids(self, text=None, ids=None, chat=False):
        ids = [int(i) for i in ids] if ids is not None else self.m.encode(text or "", chat)
        if not 1 <= len(ids) <= MAX_WORDS:
            raise ValueError(f"Zdanie może mieć od 1 do {MAX_WORDS} tokenów, a ma {len(ids)}.")
        if any(not 0 <= i < self.cfg.vocab for i in ids):
            raise ValueError("Numer tokenu spoza słownika.")
        return ids

    def _trace(self, ids, edits=(), chat=False):
        key = (tuple(ids), tuple(edits), chat)
        with self._lock:
            if key in self._runs:
                self._runs.move_to_end(key)
                return self._runs[key]
            base = self._trace(ids) if edits else None
            start = time.perf_counter()
            t = self.runner.run(ids, edits, base=base, chat=chat)
            t.ms = 1000 * (time.perf_counter() - start)
            self._runs[key] = t
            while len(self._runs) > 12:
                self._runs.popitem(last=False)
            return t

    def _top(self, logits, count=8):
        p = softmax(logits)
        best = np.argsort(-p)[:count]
        return [{"id": int(i), "word": self.m.word(i), "p": float(p[i]), "logit": float(logits[i])} for i in best]

    def info(self):
        c = self.cfg
        return {"model": self.m.name, "other": self.other is not None, "layers": c.layers, "heads": c.heads, "groups": c.groups, "head": c.head,
                "width": c.width, "neurons": c.neurons, "vocab": c.vocab, "examples": self.examples,
                "rules": rules.RULES, "findings": self.findings(), "max_words": MAX_WORDS, "min_drop": MIN_DROP}

    def run(self, text=None, ids=None, chat=False, edits=()):
        """Przejście przez sieć. Dla każdej warstwy i słowa podaj, co sieć odpowiedziałaby w tym miejscu."""
        ids, edits = self._ids(text, ids, chat), [e.strip() for e in edits if e.strip()]
        t = self._trace(ids, edits, chat)
        with self._lock:
            if not hasattr(t, "lens"):
                t.lens = []
                for x in t.resid:
                    p = softmax(self.runner.answer_logits(x))
                    best = p.argmax(-1)
                    t.lens.append([[self.m.word(i), round(float(p[n, i]), 4)] for n, i in enumerate(best)])
        return {"ids": t.ids, "words": [self.m.word(i) for i in t.ids], "edits": edits, "lens": t.lens,
                "answer": self._top(t.logits[-1]), "ms": round(t.ms, 1), "mb": round(t.bytes() / 1e6, 1)}

    def stop(self, stops, text=None, ids=None, chat=False, edits=(), max_new=0, after=None):
        ids = self._ids(text, ids, chat)
        if not stops:
            raise ValueError("Dodaj najpierw zatrzymanie, np. L10.H1[:0]>0.5.")
        r = self.runner.run_until(ids, stops, edits, min(int(max_new), 32), tuple(after) if after else None, chat)
        t = r.pop("trace")
        return {**r, "words_text": [self.m.word(i) for i in r["ids"]], "layers_done": len(t.act)}

    # Podgląd w jednym miejscu.
    def watch(self, ids, layer, stage, pos, edits=(), chat=False):
        t, c = self._trace(self._ids(ids=ids), edits, chat), self.cfg
        if not (0 <= pos < len(t) and -1 <= layer < c.layers and stage in ("uwaga", "mlp")):
            raise ValueError("Takiego miejsca nie ma w tym przebiegu.")
        x = t.resid[0] if layer < 0 else t.mid[layer] if stage == "uwaga" else t.resid[layer + 1]
        last = layer == c.layers - 1 and stage == "mlp"
        state = x[pos]
        big = np.argsort(-np.abs(state))[:8]
        result = {"answers": self._top(t.logits[pos] if last else self.runner.answer_logits(x[pos:pos + 1])[0], 5),
                  "state": {"length": float(np.linalg.norm(state)),
                            "biggest": [{"dim": int(i), "value": float(state[i])} for i in big]}}
        if layer >= 0:
            result["attention"] = [[round(float(v), 4) for v in t.attn[layer][h, pos, :pos + 1]] for h in range(c.heads)]
            if stage == "mlp":
                act = t.act[layer][pos]
                size = np.abs(act) * np.linalg.norm(self.m.layers[layer].down, axis=0)
                result["neurons"] = [{"piece": f"L{layer}.N{n}", "act": float(act[n]), "size": float(size[n])}
                                     for n in np.argsort(-size)[:8]]
        return result

    def here(self, piece, ids, pos, edits=(), chat=False):
        """Co dana część robi na tym zdaniu."""
        piece, t = parse_piece(piece, self.cfg), self._trace(self._ids(ids=ids), edits, chat)
        if piece.kind not in ("H", "N", "MLP"):
            return {"piece": str(piece)}
        out = self.runner.output(t, piece)
        table = self.static.outputs()
        result = {"piece": str(piece), "pos": pos, "size": [float(v) for v in np.linalg.norm(out, axis=1)],
                  "writes": self.static.words(out[pos], table, 6)}
        if piece.kind == "H":
            result["attention"] = [[round(float(v), 4) for v in row] for row in t.attn[piece.layer][piece.index]]
            result["rules"] = [{"rule": r, "overlap": s, "text": rules.RULES[r]}
                               for r, s in rules.compare(t.attn[piece.layer][piece.index], t.ids)]
        elif piece.kind == "N":
            result["act"] = [float(v) for v in t.act[piece.layer][:, piece.index]]
        return result

    # Ślad i jego sprawdzenie.
    def _target(self, t, pos, target):
        if target is None:
            return int(t.logits[pos].argmax())
        return self.m.find_word(target) if isinstance(target, str) else int(target)

    def trail(self, ids, pos=-1, target=None, contrast=None, path=(), count=24):
        t = self._trace(self._ids(ids=ids))
        pos %= len(t)
        target = self._target(t, pos, target)
        if isinstance(contrast, str) and contrast != "mean":
            contrast = self.m.find_word(contrast)
        node = Trail(self.runner, t, target, pos, contrast).expand([(p, int(q)) for p, q in path])
        parts = node["parts"]
        shown = parts[:count]
        rest = parts[count:]
        node["parts"] = shown
        node["rest"] = {"count": len(rest), "value": float(sum(p["value"] for p in rest))}
        if "sources" in node:
            node["sources"].sort(key=lambda s: -abs(s["value"]))
            node["sources"] = node["sources"][:8]
        p = softmax(t.logits[pos])
        return {**node, "pos": pos, "target": {"id": target, "word": self.m.word(target), "p": float(p[target]),
                                               "logit": float(t.logits[pos, target])},
                "contrast": contrast if contrast in (None, "mean") else self.m.word(contrast), "path": list(path)}

    def why(self, ids, piece, pos, source, count=8):
        r = Trail(self.runner, self._trace(self._ids(ids=ids)), 0).why_attention(piece, pos, source)
        for side in ("key", "query"):
            r[side]["parts"] = r[side]["parts"][:count]
        return r

    def verify(self, ids, checks, pos=-1, target=None):
        """Wyłącz po kolei wskazane części i zmierz odpowiedź. checks: [{"edit", "value"}]."""
        ids = self._ids(ids=ids)
        t = self._trace(ids)
        pos %= len(t)
        target = self._target(t, pos, target)
        p0, best0 = softmax(t.logits[pos]), int(t.logits[pos].argmax())
        out = []
        for check in checks[:32]:
            logits = self.runner.run(ids, [check["edit"]], base=t).logits[pos]
            p, best = softmax(logits), int(logits.argmax())
            before, after, value = float(p0[target]), float(p[target]), float(check.get("value", 1))
            big = abs(after - before) >= MIN_DROP * before
            expected = (after < before) == (value > 0)
            out.append({"edit": check["edit"], "p": after, "before": before, "dlogit": float(logits[target] - t.logits[pos, target]),
                        "answer": self.m.word(best), "changed": best != best0,
                        "verdict": "potwierdzone" if big and expected else "przeciwnie" if big else "bez wpływu"})
        return out

    def compare(self, ids, edits, pos=-1, target=None, chat=False):
        """Czysty przebieg i przebieg po zmianach, obok siebie."""
        ids = self._ids(ids=ids)
        a, b = self._trace(ids), self._trace(ids, [e.strip() for e in edits], chat)
        pos %= len(a)
        target = self._target(a, pos, target)
        pa, pb = softmax(a.logits[pos].astype(np.float64)), softmax(b.logits[pos].astype(np.float64))

        def by_layer(t):
            states = np.stack([x[pos] for x in t.resid])
            return [float(v) for v in softmax(self.runner.answer_logits(states))[:, target]]
        same = bool(np.array_equal(a.logits, b.logits))
        return {"word": self.m.word(target), "before": self._top(a.logits[pos], 5), "after": self._top(b.logits[pos], 5),
                "p_before": float(pa[target]), "p_after": float(pb[target]),
                "logit_before": float(a.logits[pos, target]), "logit_after": float(b.logits[pos, target]),
                "changed": int(pa.argmax()) != int(pb.argmax()), "identical": same,
                "max_change": float(np.abs(a.logits - b.logits).max()),
                "distance": float(np.sum(pa * (np.log(pa + 1e-300) - np.log(pb + 1e-300)))),
                "layers_before": by_layer(a), "layers_after": by_layer(b), "ms": round(b.ms, 1),
                "from_layer": min([self.cfg.layers, *(e.piece.layer for e in (parse_edit(x, self.cfg) for x in edits)
                                                     if e.piece.layer >= 0)])}

    # Mapa przyczyn.
    def map_input(self, texts=(), sequences=0, seed=SEED, chat=False, target=None, fixed=(), sets=(), **options):
        """Teksty z formularza albo wiersza poleceń zamień na wejście mapy."""
        if sequences:
            if texts:
                raise ValueError("Podaj zdania albo liczbę ciągów, nie jedno i drugie.")
            if not 1 <= int(sequences) <= MAX_TEXTS or int(seed) < 0:
                raise ValueError(f"Liczba ciągów musi być od 1 do {MAX_TEXTS}, a ziarno nieujemne.")
            rows, texts, kind = repeated(self.m, int(seed), int(sequences)).tolist(), None, "ciagi"
            source = {"sequences": len(rows), "seed": int(seed)}
        else:
            texts = [t for t in texts if t.strip()]
            if not texts:
                raise ValueError("Wpisz co najmniej jedno zdanie.")
            rows, kind, source = [self._ids(t, chat=chat) for t in texts], "zdania", {"chat": bool(chat)}
        return {"rows": rows, "texts": texts, "kind": kind, "source": source, "fixed": fixed, "sets": sets,
                "target": self.m.find_word(target) if isinstance(target, str) else target, **options}

    def map_start(self, texts=(), sequences=0, seed=SEED, chat=False, measure=None, method="zero", fixed=(), sets=(), pairs=True):
        """Zacznij liczyć w tle. Postęp podaje map_status, a przerywa map_stop."""
        args = self.map_input(texts, sequences, seed, chat, None, fixed, sets, measure=measure or None, method=method, pairs=pairs)
        return self._background("mapa", lambda **o: self.causes.run(**args, **o))

    def _background(self, kind, count):
        """Licz w tle. Naraz tylko jedno zadanie: mapa albo porównanie A/B."""
        with self._lock:
            if self._job["state"] == "running":
                raise ValueError(f"{'Mapa' if self._job['kind'] == 'mapa' else 'Porównanie A/B'} już się liczy. Przerwij albo poczekaj.")
            job = self._job = {"kind": kind, "state": "running", "done": 0, "total": 0, "stage": "przebieg bez zmian", "started": time.time(),
                               "stop": threading.Event()}

        def progress(done, total, stage):
            job.update(done=done, total=total, stage=stage)

        def work():
            try:
                job["result"] = count(progress=progress, stopped=job["stop"].is_set)
                job["state"] = "stopped" if job["result"]["stopped"] else "done"
            except ValueError as err:
                job.update(state="error", error=str(err))
            except Exception as err:  # Wątek nie może zniknąć po cichu.
                job.update(state="error", error=f"Błąd debuggera: {type(err).__name__}: {err}")
        threading.Thread(target=work, daemon=True).start()
        return self.map_status()

    def map_status(self):
        job = self._job
        r = {k: job[k] for k in ("kind", "state", "done", "total", "stage", "error") if k in job}
        if job["state"] == "running":
            r["seconds"] = round(time.time() - job["started"], 1)
        elif "result" in job:
            r["result"] = job["result"]
        return r

    def map_stop(self):
        if "stop" in self._job:
            self._job["stop"].set()
        return self.map_status()

    # Porównanie A/B.
    def ab_side(self, side):
        """{"texts": [...], "edits": [...], "weights": None albo {"round": "int4", "parts": [...]}, "chat": bool} -> strona."""
        texts = [t for t in side.get("texts") or [] if t.strip()]
        if not texts:
            raise ValueError("Wpisz co najmniej jedno zdanie.")
        chat, spec = bool(side.get("chat")), side.get("weights")
        key = repr((spec.get("round"), spec.get("other"), sorted(spec.get("parts") or []))) if spec else None
        if key != self._built[0] or not spec:   # Ostatnią wersję wag trzymamy, bo zaokrąglanie trwa kilka sekund.
            built = ab.build(self.m, spec, self.other)
            if spec:
                self._built = key, built
        model, about = self._built[1] if spec else built
        return ab.Side(model, [self._ids(t, chat=chat) for t in texts], texts, [e.strip() for e in side.get("edits") or [] if e.strip()], about, chat)

    def ab_input(self, a, b, where="koniec", target=None, causes=True):
        a, b = self.ab_side(a), self.ab_side(b)
        return {"a": a, "b": b, "where": where, "causes": causes, "target": self.m.find_word(target) if target else None}

    def ab_start(self, **args):
        args = self.ab_input(**args)
        return self._background("ab", lambda **o: ab.compare(**args, **o))

    # Same wagi.
    def weights(self, piece):
        piece = parse_piece(piece, self.cfg)
        return {**self.static.view(piece), "findings": self.found.about(piece, self.cfg)}

    def heads(self):
        return self.static.overview()

    def findings(self):
        return {"rows": self.found.rows, "rejected": self.found.rejected, "source": self.found.source, "kinds": KINDS}

    def load_findings(self, text, name="findings.json"):
        self.found = Findings.parse(text, self.cfg, str(name)[:100])
        return self.findings()

    # Kod AIM.
    def aim(self, piece, ids, mode="exact", rule=None):
        t = self._trace(self._ids(ids=ids))
        if mode == "exact":
            r = self.aim_view.exact(piece, t)
            return {**{k: v for k, v in r.items() if k != "data"}, "size": len(r["data"])}
        r = self.aim_view.sketch(piece, t, rule)
        r["blobs"] = {k: base64.b64encode(v).decode() for k, v in r["blobs"].items()}
        edit = f"{r['piece']}~{r['rule']}"
        r["test"] = {**self.verify(ids, [{"edit": edit}])[0], "limit": MIN_DROP}
        return r
