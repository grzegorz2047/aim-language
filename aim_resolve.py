"""Pełne decide z ograniczonymi brakami. Obaj wykonawcy zwracają wszystkich zwycięzców."""
import json
from math import prod
from pathlib import Path

import numpy as np

from aim_records import Record, tokens
from decisions import compile_decision


MAX_PAIRS = 65536
MAX_BYTES = 32 * 1024**2
BACKENDS = ("both", "onnx", "safetensors")


def has_unknowns(source):
    """Pytajnik w komentarzu lub napisie nie zmienia rodzaju rekordu."""
    for token, _ in tokens(source):
        if token == "}":
            break
        if token == "?":
            return True
    return False


class ResolveRecord(Record):
    """Ta sama składnia co Record, z dodatkowym opisem dziedziny skalara."""

    def __init__(self, source, base_dir="."):
        self._limits = {}
        super().__init__(source, base_dir)
        if not self.decision:
            self.error("Pola z ? wymagają pełnego decide.")
        self.domains = {name: self._limits[f.offset] for name, f in self.fields.items()
                        if f.offset in self._limits}

    def field_type(self, depth=0):
        shape, element, size = super().field_type(depth)
        if self.accept("?"):
            if depth or shape:
                self.error("Znak ? dotyczy tylko pojedynczego u8 lub u16le.")
            self.expect("in")
            end = 1 << (size * 8)
            low = self.bounded_literal("Początek dziedziny", 0, end-1)
            self.expect(".")
            self.expect(".")
            stop = self.bounded_literal("Koniec dziedziny", 1, end)
            if low >= stop:
                self.error("Pusta dziedzina. Górna granica jest wyłączna.")
            self._limits[self.width] = [low, stop]
        return shape, element, size


def domain_guard(p, config, domains):
    """Sprawdź koszt przed budową grafu. Dodaj do obu formatów kontrolę znanych wartości."""
    if config["source"] != "range":
        p.error("resolve wymaga pełnego zakresu 0..K. Lista i top zachowują else unknown bez pól ?.")
    count = prod(stop-low for low, stop in domains.values())
    pairs = count * config["count"]
    if pairs > MAX_PAIRS:
        display = str(pairs) if pairs.bit_length() <= 128 else f"ponad 2^{pairs.bit_length()-1}"
        p.error(f"Koszt {display} par uzupełnienie–kandydat przekracza limit {MAX_PAIRS}. "
                "Zawęź dziedziny pól ? lub zmniejsz zakres kandydatów.")
    # Wiersze, współrzędne, remisy, kopie robocze i wyniki. Limit wykonawcy
    # dla samego planu i jego buforów tymczasowych obowiązuje niezależnie.
    size = count * (p.width + 4 * (len(domains) + config["count"]) + 48)
    if size > MAX_BYTES:
        p.error(f"Bufory resolve wymagają {size} B, limit {MAX_BYTES} B. "
                "Skróć rekord lub zawęź dziedziny pól ?.")
    ready = p.true
    for name, (low, stop) in domains.items():
        field = p.fields[name]
        ref = p.node("field", field.offset)
        if field.size == 2:
            high = p.node("field", field.offset+1)
            ref = p.node("+", ref, p.node("*", high, p.const(256)))
        if low:
            ready = p.both(ready, p.node(">=", ref, p.const(low)))
        if stop < 1 << (field.size * 8):
            ready = p.both(ready, p.node("<", ref, p.const(stop)))
    return ready


def compile_resolve(source, base_dir=".", *, targets=()):
    """Kompiluj oba formaty. Obok zwykłych wyjść decide dodaj port ties."""
    parser = ResolveRecord(source, base_dir)
    if any(path.resolve() == dest.resolve() or
           (dest.exists() and path.exists() and dest.samefile(path))
           for path in parser.dependencies for dest in targets):
        raise ValueError("Wynik zastąpiłby zależność programu.")
    return compile_decision(parser, domains=parser.domains)


def _encode(buf, name, value, offset, shape, width, domain):
    if shape:
        if not isinstance(value, (list, tuple)) or len(value) != shape[0]:
            raise ValueError(f"Pole {name} wymaga tablicy o długości {shape[0]}.")
        for i, item in enumerate(value):
            offset = _encode(buf, f"{name}[{i}]", item, offset, shape[1:], width, domain)
        return offset
    low, stop = domain
    if type(value) is not int or not low <= value < stop:
        raise ValueError(f"Pole {name} wymaga liczby całkowitej {low}…{stop-1}.")
    buf[offset:offset+width] = value.to_bytes(width, "little")
    return offset+width


def _expand(fields, domains, width, values):
    """Iloczyn dziedzin bez tworzenia w Pythonie listy dziesiątków tysięcy słowników."""
    if not isinstance(values, dict):
        raise ValueError("Podaj obiekt JSON z wartościami pól rekordu.")
    for name in values:
        if name not in fields:
            raise ValueError(f"Nieznane pole {name!r}.")
    buf = bytearray(width)
    missing = {}
    for name, f in fields.items():
        value = values.get(name)
        if value is None:
            if name not in domains:
                raise ValueError(f"Brak wymaganego pola {name}.")
            missing[name] = range(*domains[name])
        else:
            size = 1 if f.element == "u8" else 2
            _encode(buf, name, value, f.offset, f.shape, size,
                    domains.get(name, (0, 1 << (8 * size))))
    n = prod(map(len, missing.values()))
    rows = np.broadcast_to(np.frombuffer(buf, np.uint8), (n, width)).copy()
    index, stride = np.arange(n, dtype=np.int32), n
    for name, domain in missing.items():
        stride //= len(domain)
        v = domain.start + (index // stride) % len(domain)
        f = fields[name]
        rows[:, f.offset] = v % 256
        if f.size == 2:
            rows[:, f.offset+1] = v // 256
    return missing, rows


def _selection(common, costs):
    choices = np.flatnonzero(common[:-1]).tolist()
    return dict(choice=choices[0] if choices else None, choices=choices,
                cost_min=int(costs.min()) if costs.size else None,
                cost_max=int(costs.max()) if costs.size else None)


def _decide(missing, accepted, labels, costs):
    # Ostatnia kolumna to osobny wynik „nie ma rozwiązania”. Odrzucone
    # przez require rekordy są neutralne dla przecięcia, nigdy dla kosztu.
    usable = accepted & ~labels[:, -1]
    labels[~accepted] = True
    common = labels.all(axis=0)
    report = dict(field=None, threshold=None, intervals=[], question=None,
                  **_selection(common, costs[usable]))
    if common.any():
        return dict(report, status="INFEASIBLE" if common[-1] else "SURE")

    best, before = None, 1
    for name, domain in missing.items():
        d = len(domain)
        valid = accepted.reshape(before, d, -1)
        rows = labels.reshape(before, d, -1, labels.shape[-1])
        before *= d
        counts = valid.sum(axis=(0, 2))
        used = np.flatnonzero(counts)
        if len(used) <= 1:
            continue
        per_value = rows.all(axis=(0, 2))[used]
        # Obie połowy muszą działać dla dowolnych wartości wszystkich
        # pozostałych pól. W razie remisu wydłużamy pierwszy przedział.
        prefix = np.logical_and.accumulate(per_value, axis=0)
        suffix = np.logical_and.accumulate(per_value[::-1], axis=0)[::-1]
        cuts = np.flatnonzero(prefix[:-1].any(axis=1) & suffix[1:].any(axis=1))
        if cuts.size:
            cut = int(cuts[-1])
            right = int(used[cut+1])
            take = np.arange(d) < right
            left = np.broadcast_to(take[None, :, None], valid.shape).reshape(-1)
            parts = []
            for lo, hi, options, mask in (
                    (used[0], used[cut], prefix[cut], left),
                    (right, used[-1], suffix[cut+1], ~left)):
                parts.append(dict(low=domain[int(lo)], high=domain[int(hi)],
                                  **_selection(options, costs[usable & mask])))
            return dict(report, status="SPLIT", field=name, intervals=parts, threshold=domain[right])

        # Najpierw pola wpływające na wybór przy ustalonych pozostałych
        # danych. Gdy require wiąże pola (np. x == y), pytanie może być
        # informacyjne pośrednio. Wartość wykluczona zawsze nic nie wnosi.
        direct = not rows.all(axis=1).any(axis=-1).all()
        linked = (valid[:, used] != valid[:, used[0]:used[0]+1]).any()
        key = (0 if direct else 1 if linked else 2, int(counts.max()))
        if best is None or key < best[0]:
            best = (key, name)
    name = best[1]
    return dict(report, status="ASK", field=name,
                question=f"Jaka jest wartość pola „{name}”?", largest_group=best[0][1])


class Resolver:
    """Kompilacja i otwarcie sesji raz na program. Każdy resolve zaczyna od nowych danych."""

    def __init__(self, source, base_dir=".", *, backend="both"):
        from aim_extensions import Artifact

        if backend not in BACKENDS:
            raise ValueError("Wybierz backend both, onnx lub safetensors.")
        parser = ResolveRecord(source, base_dir)
        self.fields, self.domains = parser.fields, parser.domains
        safe, onnx = compile_decision(parser, domains=self.domains, safe_only=backend == "safetensors")
        self.programs = [Artifact(raw, "." + fmt) for fmt, raw in
                         (("safetensors", safe), ("onnx", onnx)) if backend in ("both", fmt)]
        self.limit = min(p.limit for p in self.programs)
        self.width = parser.width
        self.count = self.programs[0].spec["count"]

    def _run(self, rows):
        size = len(rows)
        answers = np.empty((size, 3), np.int64)
        status = np.empty(size, np.int64)
        ties = np.empty((size, self.count), np.uint8)
        for start in range(0, size, self.limit):
            section = slice(start, start + self.limit)
            result = self.programs[0].run(rows[section])
            for model in self.programs[1:]:
                other = model.run(rows[section])
                if len(result) != len(other) or any(
                        a.dtype != b.dtype or not np.array_equal(a, b) for a, b in zip(result, other)):
                    raise ValueError(f"Rozbieżność ONNX i SafeTensors w partii od wiersza {start}.")
            answers[section], status[section], ties[section] = result
            if (result[1] > 1).any():
                i = int(np.flatnonzero(result[1] > 1)[0]) + start
                values = self._values(rows[i], self.domains)
                raise ValueError(f"Błąd arytmetyczny decide, status {int(status[i])}, "
                                 f"uzupełnienie {i}: {values}.")
        return answers, status, ties

    def _values(self, row, names):
        result = {}
        for name in names:
            f = self.fields[name]
            result[name] = int.from_bytes(row[f.offset:f.offset+f.size], "little")
        return result

    def resolve(self, values, *, variants=False):
        missing, rows = _expand(self.fields, self.domains, self.width, values)
        answers, status, ties = self._run(rows)
        accepted = status == 0
        count = int(accepted.sum())
        if not count:
            raise ValueError("Sprzeczne dane. Warunek require odrzucił wszystkie uzupełnienia.")
        labels = np.column_stack((ties, answers[:, 0] == 3)).astype(bool)
        report = _decide(missing, accepted, labels, answers[:, 2])
        report.update(unknown=list(missing), accepted=count, excluded=len(rows)-count,
                      pairs=len(rows)*self.count)
        if variants:
            if count * (64 + sum(16 + len(n.encode()) for n in missing)) > MAX_BYTES:
                raise ValueError("Tabela wariantów jest zbyt duża. Uzupełnij część pól lub pomiń --variants.")
            report["variants"] = [
                dict(values=self._values(rows[i], missing), choices=np.flatnonzero(ties[i]).tolist(),
                     cost=int(answers[i, 2]) if answers[i, 0] == 2 else None)
                for i in np.flatnonzero(accepted)
            ]
        return report


def resolve(source: str, values: dict, base_dir=".", *, backend="both", variants=False) -> dict:
    return Resolver(source, base_dir, backend=backend).resolve(values, variants=variants)


def register(subparsers):
    parser = subparsers.add_parser("resolve", help="Rozstrzygnij brakujące pola pełnego decide")
    parser.add_argument("source", type=Path)
    parser.add_argument("--values", required=True, metavar="JSON", help="Obiekt JSON lub @ścieżka.json")
    parser.add_argument("--backend", choices=BACKENDS, default="both")
    parser.add_argument("--variants", action="store_true", help="Pokaż każde dozwolone uzupełnienie")
    parser.add_argument("--json", action="store_true", help="Zwróć raport JSON")


def _unique(items):
    result = {}
    for name, value in items:
        if name in result:
            raise ValueError(f"Powtórzone pole {name!r} w JSON.")
        result[name] = value
    return result


def _description(item):
    if not item["choices"]:
        return "brak rozwiązania"
    return (f"wybór {item['choice']}, wspólne optimum {item['choices']}, "
            f"wartość celu {item['cost_min']}…{item['cost_max']}")


def command(args) -> int:
    text = args.values
    if text.startswith("@"):
        text = Path(text[1:]).read_text("utf-8-sig")
    try:
        values = json.loads(text, object_pairs_hook=_unique)
    except (RecursionError, json.JSONDecodeError) as error:
        raise ValueError("Podaj poprawny obiekt JSON przez --values lub @plik.json.") from error
    source = args.source.read_text("utf-8-sig")
    report = resolve(source, values, args.source.parent, backend=args.backend, variants=args.variants)
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
        return 0
    print(report["status"])
    if report["status"] == "ASK":
        print(report["question"])
    elif report["status"] == "SPLIT":
        for part in report["intervals"]:
            print(f"{report['field']} {part['low']}…{part['high']} — {_description(part)}")
    else:
        print(_description(report))
    print(f"Dopuszczone uzupełnienia {report['accepted']}, odrzucone {report['excluded']}.")
    for item in report.get("variants", []):
        print(json.dumps(item, ensure_ascii=False))
    return 0
