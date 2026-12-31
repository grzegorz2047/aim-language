"""AIM 7.0. Ograniczony dekoder słów, jawny plan reguł i wykonawca NumPy."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from aim_lang.core.contracts import load_tensors as load, save_tensors as save

from aim_lang.frames.program import metadata
from aim_lang.core.syntax import TOKEN, Tokens


HIDDEN = 12
PARAMS = ("writer.embedding", "writer.context", "writer.step", "writer.output", "writer.bias")


@dataclass(frozen=True)
class Grammar:
    name: str
    fields: tuple  # (nazwa, typ, szerokość)
    limit: int
    seed: str | None
    rules: tuple
    template: tuple

    @property
    def width(self):
        return sum(size for _, _, size in self.fields)

    @property
    def choices(self):
        return tuple(options for op, *options in self.rules if op == "choose")

    @property
    def words(self):
        # 0 rozpoczyna zdanie i dopełnia tabelę nieaktywnych przejść.
        return ("", *dict.fromkeys(word for options in self.choices for word in options))

    @property
    def vocab_id(self):
        return sha256(json.dumps(self.choices, ensure_ascii=False).encode()).hexdigest()

    def offsets(self):
        start = 0
        for name, kind, size in self.fields:
            yield name, kind, start, size
            start += size

    def tables(self):
        words = self.words
        options = self.choices
        ids = np.zeros((len(options), max(map(len, options))), np.int64)
        extra = np.zeros_like(ids)
        minimum = sum(len(text.encode()) for op, *args in self.rules if op == "literal" for text in args)
        for i, group in enumerate(options):
            lengths = [len(w.encode()) for w in group]
            minimum += min(lengths)
            ids[i, :len(group)] = [words.index(w) for w in group]
            extra[i, :len(group)] = np.array(lengths) - min(lengths)
        return ids, extra, minimum

    def canonical(self):
        # Plik zewnętrzny jest potrzebny tylko do kompilacji, nigdy do wykonania.
        fields = [f"{n}: digits[{w}]" if k == "digits" else f"{n}: {k}" for n, k, w in self.fields]
        policy = "seed " + self.seed if self.seed else "greedy"
        lines = [f"generate {self.name}({', '.join(fields)}) using uniform max_bytes {self.limit} {policy}"]
        for title, block in (("immutable grammar", self.rules), ("else template", self.template)):
            if not block:
                continue
            lines.append(title + " {")
            for op, *args in block:
                body = args[0] if op == "copy" else ", ".join(json.dumps(a, ensure_ascii=False) for a in args)
                lines.append(f"  {op}({body})")
            lines.append("  end\n}")
        return "\n".join(lines)

    def meta(self):
        text = self.canonical()
        return {"aim.kind": "generate", "aim.format": "7", "aim.width": str(self.width),
                "aim.output": str(self.limit), "aim.grammar": text,
                "aim.grammar_sha256": sha256(text.encode()).hexdigest()}


class Parser(Tokens):
    def phrase(self):
        try:
            text = json.loads(self.token)
            if not isinstance(text, str) or not text.isprintable() or not 1 <= len(text.encode()) <= 256:
                raise ValueError
        except ValueError:
            self.error("Podaj niepusty tekst bez znaków sterujących, do 256 bajtów UTF-8.")
        self.advance()
        return text

    def block(self, template):
        self.expect("{")
        rows = []
        while not self.accept("end"):
            if len(rows) == 32:
                self.error("Blok dopuszcza do 32 instrukcji.")
            op = self.token
            if op not in ("copy", "literal", "choose") or template and op == "choose":
                self.error("Oczekiwano copy, literal, choose (tylko w regule) lub end.")
            self.advance()
            self.expect("(")
            args = [self.identifier() if op == "copy" else self.phrase()]
            while op == "choose" and self.accept(","):
                args.append(self.phrase())
            if len(args) > 8 or len(set(args)) != len(args):
                self.error("choose dopuszcza do 8 różnych wariantów.")
            self.expect(")")
            self.accept(";")
            rows.append((op, *args))
        self.accept(";")
        self.expect("}")
        if not rows:
            self.error("Nie wolno zakończyć pustej wiadomości.")
        return tuple(rows)

    def parse(self):
        self.expect("generate")
        name = self.identifier()
        self.expect("(")
        fields = []
        while self.token != ")":
            if fields:
                self.expect(",")
            field = self.identifier()
            if any(field == n for n, _, _ in fields):
                self.error(f"Powtórzone pole {field!r}.")
            self.expect(":")
            kind = self.token
            if self.accept("digits"):
                self.expect("[")
                size = self.bounded_literal("Liczba cyfr", 1, 32)
                self.expect("]")
            elif self.accept("u16"):
                size = 2
            elif self.accept("u8"):
                size = 1
            else:
                self.error("Wybierz digits[n], u16 lub u8 dla ziarna.")
            fields.append((field, kind, size))
        self.expect(")")
        self.expect("using")
        weights = None if self.accept("uniform") else self.path()
        self.expect("max_bytes")
        limit = self.bounded_literal("Limit bajtów", 1, 256)
        seed = None
        if self.accept("seed"):
            seed = self.identifier()
        else:
            self.expect("greedy")
        seed_fields = [n for n, k, _ in fields if k == "u8"]
        if seed_fields != ([] if seed is None else [seed]):
            self.error("Ziarno wymaga dokładnie jednego wskazanego pola u8. Dla greedy pomiń u8.")
        self.expect("immutable")
        self.expect("grammar")
        rules = self.block(False)
        template = ()
        if self.accept("else"):
            self.expect("template")
            template = self.block(True)
        if self.token:
            self.error("Zbędny tekst po generatorze.")
        grammar = Grammar(name, tuple(fields), limit, seed, rules, template)
        if not fields or len(fields) > 16 or grammar.width > 64:
            self.error("Podaj od 1 do 16 pól, razem do 64 bajtów.")
        if not 1 <= len(grammar.choices) <= 16:
            self.error("Reguła wymaga od 1 do 16 instrukcji choose.")
        mandatory = [n for n, k, _ in fields if k != "u8"]
        for block in (rules, template):
            copied = [row[1] for row in block if row[0] == "copy"]
            if block and sorted(copied) != sorted(mandatory):
                self.error("Każde pole poza ziarnem trzeba skopiować dokładnie raz.")
        return grammar, weights


def parse_generation(source):
    tokens = ((m.group(), m.start()) for m in TOKEN.finditer(source)
              if not m.group().isspace() and not m.group().startswith("#"))
    return Parser(source, tokens).parse()


def shapes(g):
    v = len(g.words)
    return dict(zip(PARAMS, ((v, HIDDEN), (4, HIDDEN), (len(g.choices), HIDDEN),
                             (HIDDEN, v), (v,)), strict=True))


def check_weights(g, weights, *, strict=True):
    expected = shapes(g)
    if weights.keys() != expected.keys() or any(
            weights[k].dtype != np.int64 or weights[k].shape != shape for k, shape in expected.items()):
        raise ValueError("Niewłaściwe nazwy, typ lub wymiary wag generatora.")
    ok = all(w.min() >= -127 and w.max() <= 127 for w in weights.values())
    if not ok and strict:
        raise ValueError("Wagi generatora muszą należeć do zakresu −127…127.")
    return ok


def read_weights(g, data):
    if metadata(data, ".safetensors").get("aim.vocabulary") != g.vocab_id:
        raise ValueError("Wagi wytrenowano dla innego słownika choose.")
    weights = load(data)
    check_weights(g, weights)
    return weights


def assemble(g, weights):
    from .onnx_graph import export

    check_weights(g, weights)
    meta = g.meta()
    return save(weights, metadata=meta), export(g, weights, meta)


def generation_dependencies(source, root):
    _, filename = parse_generation(source)
    return () if filename is None else (Path(root) / filename,)


def compile_generation(source: str, base_dir: Path):
    g, filename = parse_generation(source)
    if filename is None:
        weights = {k: np.zeros(shape, np.int64) for k, shape in shapes(g).items()}
    else:
        weights = read_weights(g, (Path(base_dir) / filename).read_bytes())
    return assemble(g, weights)


def decode_generation(safe):
    meta = metadata(safe, ".safetensors")
    g, _ = parse_generation(meta.get("aim.grammar", ""))
    if g.meta() != meta:
        raise ValueError("Niezgodne reguły lub metadane generatora.")
    weights = load(safe)
    check_weights(g, weights, strict=False)
    return g, weights


def _fields(g, row):
    values, minutes = {}, None
    for name, kind, start, size in g.offsets():
        raw = bytes(row[start:start + size])
        if kind == "digits":
            if not raw.isdigit():
                return None, None
            values[name] = raw
        elif kind == "u16":
            number = int.from_bytes(raw, "little")
            values[name] = str(number).encode()
            if minutes is None:
                minutes = number
    return values, minutes or 0


def bucket(minutes):
    return int(minutes > 0) + int(minutes > 60) + int(minutes > 240)


def render(block, fields, words):
    selected = iter(words)
    chunks = []
    for op, *args in block:
        if op == "choose":
            chunks.append(next(selected).encode())
        elif op == "copy":
            chunks.append(fields[args[0]])
        else:
            chunks.append(args[0].encode())
    return b"".join(chunks)


def sample(scores, allowed, state, random):
    masked = np.where(allowed, scores, -(1 << 32))
    if not random:
        return masked.argmax(axis=1), state
    # Losowanie jednej całej frazy. Jedno przejście generatora LCG na decyzję.
    state = (state * 25173 + 13849) % 65536
    mass = np.where(allowed, np.clip(masked - masked.max(axis=1, keepdims=True) + 4096, 128, 4096), 0)
    cumulative = np.cumsum(mass, axis=1)
    target = state * cumulative[:, -1] // 65536
    return (cumulative > target[:, None]).argmax(axis=1), state


def execute(g, weights, rows, *, trace=None):
    if (not isinstance(rows, np.ndarray) or rows.dtype != np.uint8
            or rows.ndim != 2 or rows.shape[1] != g.width):
        raise ValueError(f"Oczekiwano macierzy uint8[B,{g.width}].")
    model_ok = check_weights(g, weights, strict=False)
    n = len(rows)
    out = np.zeros((n, g.limit), np.uint8)
    length = np.zeros(n, np.int64)
    status = np.zeros(n, np.int64)
    path = np.zeros(n, np.int64)
    if not n:
        return out, length, status, path
    if trace is not None and n != 1:
        raise ValueError("Śledź jeden rekord naraz.")
    fields = [_fields(g, row) for row in rows]
    valid = np.array([values is not None for values, _ in fields])
    ids, costs, lower = g.tables()
    remaining = np.array([g.limit - lower - sum(map(len, (values or {}).values()))
                          for values, _ in fields], np.int64)
    use_model = valid & (remaining >= 0) & model_ok
    words = g.words
    selected = np.zeros((n, len(ids)), np.int64)
    if trace is not None:
        trace.append(dict(valid=bool(valid[0]), weights_valid=bool(model_ok),
                          minimum=g.limit-int(remaining[0]) if valid[0] else None, limit=g.limit))
    if use_model.any():
        embedding, context, step, projection, bias = (weights[k] for k in PARAMS)
        prev = np.zeros(n, np.int64)
        state = np.zeros(n, np.int64)
        for _, kind, start, _ in g.offsets():
            if kind == "u8":
                state = rows[:, start].astype(np.int64)
        topics = np.array([bucket(minutes or 0) for _, minutes in fields])
        for i, options in enumerate(ids):
            hidden = np.maximum(0, embedding[prev] + context[topics] + step[i])
            scores = (hidden @ projection + bias)[:, options]
            allowed = (options > 0) & (costs[i] <= remaining[:, None])
            picked, state = sample(scores, allowed, state, g.seed is not None)
            prev = selected[:, i] = options[picked]
            if trace is not None:
                trace.append({"step": i, "extra_budget": int(remaining[0]),
                              "options": [{"text": words[v], "score": int(scores[0, j]),
                                           "extra": int(costs[i, j]), "allowed": bool(allowed[0, j])}
                                          for j, v in enumerate(options) if v],
                              "selected": words[prev[0]]})
            remaining -= costs[i, picked]
    for i, (values, _) in enumerate(fields):
        if not valid[i]:
            status[i] = 1
            continue
        if use_model[i]:
            raw = render(g.rules, values, (words[v] for v in selected[i]))
            path[i] = 1
        else:
            raw = render(g.template, values, ())
            if not raw or len(raw) > g.limit:
                status[i] = 2 if model_ok else 3
                continue
            path[i] = 2
        out[i, :len(raw)] = np.frombuffer(raw, np.uint8)
        length[i] = len(raw)
    return out, length, status, path


def prepare_generation(safe: bytes):
    g, weights = decode_generation(safe)
    return lambda rows: execute(g, weights, rows)


def run_generation(safe: bytes, rows: np.ndarray):
    return execute(*decode_generation(safe), rows)


def writer_cli(argv: list[str]) -> int:
    from .lab import main
    return main(argv)
