"""Named records and bounded computations lowered to the AIM frame IR (v2)."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path, PureWindowsPath

import numpy as np

from .measures import parse_decimal, validate_measure
from aim_lang.core.contracts import KEY, encode
from aim_lang.frames.compiler import Parser, _load_layers
from aim_lang.frames.ir import BOOL, Plan, byte, prepare_frames
from aim_lang.core.syntax import ArrayType, ModulePosition, TOKEN, Tokens

FIELD_BYTES = {"u8": 1, "u16le": 2, "i16le": 2, "u24le": 3}


@dataclass(frozen=True)
class Field:
    offset: int
    size: int
    element: str
    shape: tuple


@dataclass(frozen=True)
class Measured:
    """Odniesienie do pola ze skalą, zanim porównanie albo raw wybierze liczbę."""
    name: str
    ref: int
    position: int


@dataclass(frozen=True)
class DecimalLiteral:
    text: str
    position: int


def tokens(source):
    if len(source) > 1024 * 1024:
        raise ValueError("Źródło rekordu przekracza 1 MiB.")
    for m in TOKEN.finditer(source):
        if not m.group().isspace() and not m.group().startswith("#"):
            yield m.group(), m.start()


def local_path(cursor, base, spec, pos, root, suffix):
    """Keep record imports inside the project, even through nested aliases."""
    if (not spec.endswith(suffix) or PureWindowsPath(spec).anchor or "\\" in spec
            or ":" in spec or ".." in Path(spec).parts):
        cursor.error(f"Import wymaga pliku {suffix} w projekcie. Użyj separatora /.", pos)
    path = (base / spec).resolve()
    if not path.is_relative_to(root):
        cursor.error(f"Import wymaga pliku {suffix} w projekcie.", pos)
    return path


class ModuleLoader:
    """Parse declarations once. Each module has its own function and alias tables."""

    def __init__(self, base_dir, dependencies):
        self.root = Path(base_dir).resolve()
        self.dependencies = dependencies
        self.loaded = {}
        self.remaining = 1 << 20

    def load(self, cursor, base, spec, pos, chain=()):
        path = local_path(cursor, base, spec, pos, self.root, ".aim")
        if path in chain:
            cursor.error("Cykl importów. " + " → ".join(p.name for p in (*chain, path)), pos)
        if path in self.loaded:
            return self.loaded[path]
        if len(chain) >= 16 or len(chain) + len(self.loaded) >= 64:
            cursor.error("Limit importów to 16 poziomów i 64 moduły.", pos)
        if not path.is_file():
            cursor.error(f"Nie znaleziono modułu {spec!r}.", pos)
        try:
            with path.open("rb") as stream:
                data = stream.read(self.remaining + 1)
            source = data.decode("utf-8-sig")
        except (OSError, UnicodeError) as error:
            cursor.error(f"Nie można odczytać modułu {spec!r}. {error}", pos)
        self.remaining -= len(data)
        if self.remaining < 0:
            cursor.error("Moduły rekordu przekraczają łącznie 1 MiB.", pos)
        p = Tokens(source, ((t, ModulePosition(path, source, i)) for t, i in tokens(source)))
        aliases, functions = {}, {}
        while p.accept("import"):
            start = p.pos
            name = p.path()
            p.expect("as")
            alias = p.model_name()
            if alias in aliases:
                p.error(f"Powtórzony alias {alias}.", start)
            aliases[alias] = self.load(p, path.parent, name, start, (*chain, path))
            p.accept(";")
        while p.token:
            if not p.accept("immutable"):
                p.error("Moduł rekordu może zawierać tylko importy .aim i definicje immutable fn.")
            f = p.function()
            if not f.result or f.name in functions or f.name in aliases:
                p.error("Wymagana unikalna funkcja z typem wyniku.", f.position)
            functions[f.name] = f
        if not functions:
            cursor.error(f"Brak funkcji immutable fn w module {spec!r}.", pos)
        self.dependencies.add(path)
        self.loaded[path] = functions, aliases
        return self.loaded[path]


class Record(Parser):
    """Expand immutable function calls and constant iterators without evaluating Python."""

    def __init__(self, source, base_dir, *, check_only=False):
        Tokens.__init__(self, source, tokens(source))
        self.functions, self.fields, self.sizes, self.tensors = {}, {}, {}, {}
        self.measures = {}
        self.bound_fields = {}
        self.dependencies = set()
        self.iterators = {}
        self.stack = []
        self.remaining = 65536
        self.hidden = set()
        # Importy są deklaracjami. Ani parser, ani silnik nie uruchamiają nauczyciela.
        self.teacher = None
        imports = []
        self.modules = {}
        loader = ModuleLoader(base_dir, self.dependencies)
        while self.accept("import"):
            pos = self.pos
            path = self.path()
            if path.startswith("model:"):
                if path != "model:qwen3.5-2b" or self.teacher:
                    self.error('Podaj jeden lokalny model nauczyciela, import "model:qwen3.5-2b".', pos)
                self.teacher = "qwen/qwen3.5-2b"
            elif path.endswith(".aim"):
                self.expect("as")
                alias = self.model_name()
                if alias in self.modules:
                    self.error(f"Powtórzony alias {alias}.", pos)
                self.modules[alias] = loader.load(self, loader.root, path, pos)
            else:
                local_path(self, loader.root, path, pos, loader.root, ".safetensors")
                self.expect("as")
                imports.append((self.model_name(), path, pos))
                if len(imports) > 16:
                    self.error("Dozwolone jest do 16 modeli.", pos)
            self.accept(";")
        self.expect("record")
        typename = self.identifier()
        self.expect("{")
        self.width = 0
        while not self.accept("}"):
            name = self.identifier()
            if name in self.fields:
                self.error(f"Powtórzone pole {name}.")
            self.expect(":")
            self.element_range = None
            shape, element, size = self.field_type()
            self.fields[name] = Field(self.width, size, element, shape)
            if self.element_range is not None:
                self.measures[name] = self.element_range
            # W istniejących deklaracjach bez przecinków scale może być nazwą
            # następnego pola. Tylko scale z następującą liczbą jest adnotacją.
            if self.token == "in" or (self.token == "scale" and self.peek() != ":"):
                self.measures[name] = self.measure(name, self.fields[name])
            self.width += size
            if self.width > 4096:
                self.error("Rekord przekracza 4096 bajtów.")
            self.accept(",") or self.accept(";")
        if not self.width:
            self.error("Pusty rekord.")
        self.accept(";")
        self.scaled = any("scale" in m for m in self.measures.values())
        self.action = None
        if self.accept("action"):
            if self.measures:
                self.error("Zakresy pól i skale wymagają zwykłego frame bez action.")
            self.action = self.action_declaration()
        entries = []
        local_models = {}
        trainings = {}
        self.adapters = {}
        while imports or self.token in ("model", "train", "immutable", "fn", "adapter"):
            if not imports and self.scaled and self.peek(2 if self.token == "immutable" else 1) == "raw":
                self.error("W rekordzie ze skalą raw(p.pole) oznacza odczyt liczby surowej. "
                           "Wybierz inną nazwę deklaracji.")
            if not imports and self.accept("adapter"):
                if self.token in self.modules:
                    self.error("Alias modułu jest już zajęty.")
                from .probe import adapter
                adapter(self, base_dir)
            elif not imports and self.accept("immutable"):
                fn = self.function()
                if (not fn.result or fn.name in self.adapters or fn.name in self.functions
                        or fn.name in self.sizes or fn.name in self.modules):
                    self.error("Wymagana unikalna funkcja z typem wyniku.", fn.position)
                self.functions[fn.name] = fn
            elif not imports and self.token == "train":
                t_name, config = self.training()
                if t_name in trainings:
                    self.error(f"Powtórzony blok train dla modelu {t_name!r}.", config.position)
                if t_name not in local_models:
                    self.error("Trening wymaga lokalnej deklaracji modelu.", config.position)
                data_path = local_path(self, loader.root, config.data, config.position, loader.root, ".csv")
                self.dependencies.add(data_path)
                if config.validate:
                    val_path = local_path(self, loader.root, config.validate, config.position, loader.root, ".csv")
                    self.dependencies.add(val_path)
                trainings[t_name] = config
            elif imports or self.token == "model":
                name, spec, pos = imports.pop(0) if imports else self.model()
                if self.scaled and name == "raw":
                    self.error("Nazwa raw jest zajęta przez odczyt pola ze skalą.", pos)
                if (name in self.adapters or name in self.modules
                        or name in self.sizes or name in self.functions or len(entries) >= 16):
                    self.error("Podaj osobny model i unikalną nazwę (do 16 modeli).", pos)
                if isinstance(spec, tuple):
                    self.sizes[name] = spec
                    local_models[name] = (spec, pos, len(entries))
                    entries.append(dict(name=name, index=len(entries), policy="immutable", schema=None))
                else:
                    path = (Path(base_dir) / spec).resolve()
                    self.dependencies.add(path)
                    layers, schema = _load_layers(path)
                    self.sizes[name] = (layers[0][0].shape[1], *(w.shape[0] for w, _ in layers))
                    for i, (w, bias) in enumerate(layers):
                        prefix = f"model.{len(entries)}.layers.{i}."
                        self.tensors[prefix+"weight"] = np.ascontiguousarray(w)
                        self.tensors[prefix+"bias"] = np.ascontiguousarray(bias)
                    entries.append(dict(name=name, index=len(entries), policy="immutable",
                                        schema=schema.describe() if schema else None))
            else:
                self.error("Funkcja rekordu wymaga immutable fn.")
        for name, (shape, pos, idx) in local_models.items():
            if name not in trainings:
                self.error(f"Brakuje bloku train dla modelu {name!r}.", pos)
            config = trainings[name]
            from aim_lang.core.training import fit, load_datasets
            data_path = loader.root / config.data
            val_path = loader.root / config.validate if config.validate else None
            try:
                if check_only:
                    _, _, schema = load_datasets(data_path, shape, val_path, classes=config.classes,
                                                 text_ngrams=config.text_ngrams)
                else:
                    trained = fit(data_path, shape, epochs=config.epochs, learning_rate=config.learning_rate,
                                  seed=config.seed, validation=val_path, classes=config.classes,
                                  weights=config.weights, text_ngrams=config.text_ngrams)
                    schema = trained.contract
                    for i, (w, bias) in enumerate(trained.layers):
                        prefix = f"model.{idx}.layers.{i}."
                        self.tensors[prefix+"weight"] = np.ascontiguousarray(w)
                        self.tensors[prefix+"bias"] = np.ascontiguousarray(bias)
                entries[idx]["schema"] = schema.describe() if schema else None
            except (OSError, ValueError) as error:
                self.error(f"Trening {name!r}: {error}", config.position)
        if entries:
            self.tensors[KEY] = encode(version=2, models=entries)
        self.models = {e["name"]: {k: v for k, v in e.items() if k != "name"} for e in entries}
        self.decision = self.accept("decide")
        if self.teacher and (self.decision or self.action):
            self.error("Nauczyciel wymaga zwykłej ramki bez action i decide.")
        if self.decision and self.measures:
            self.error("Zakresy pól i skale wymagają zwykłego frame. Nie łącz ich z decide ani ?.")
        if not self.decision:
            self.expect("frame")
        self.row = self.identifier()
        if (self.row in self.adapters or self.row in self.sizes or self.row in self.functions
                or self.row in self.modules):
            self.error("Nazwa rekordu jest już zajęta.")
        self.expect(":")
        self.expect(typename)
        if self.decision:
            if self.action:
                self.error("Deklaracja action wymaga frame.")
            if self.width > 4095:
                self.error("Potrzebny jeden bajt na propozycję.")
            self.reset(self.width + 1, 5)
        else:
            self.expect("output")
            self.reset(self.width, self.bounded_literal("Limit odpowiedzi", 1, 256))
            # Każda deklaracja tworzy strażnika, również dla nieczytanego pola.
            # Kod i kontrola zakresu korzystają z tego samego dekodera LE.
            for name, spec in self.measures.items():
                f = self.fields[name]
                size = FIELD_BYTES[f.element]
                for offset in range(f.offset, f.offset + f.size, size):
                    ref = self.scalar(offset, size, f.element)
                    self.bound_fields[offset] = self.node("bound", ref, spec["low"], spec["high"])
            if self.action and self.plan.output != 1:
                self.error("Dla action zadeklaruj output 1.")

    def number_text(self, decimal):
        prefix = "-" if self.accept("-") else ""
        if not self.token.isdecimal():
            self.error("Oczekiwano liczby z kropką, np. 2.0." if decimal else "Podaj liczbę całkowitą.")
        start = self.pos
        whole = self.token
        self.advance()
        if not decimal:
            return prefix + whole
        if self.token != "." or self.pos != start + len(whole):
            self.error("W polu ze skalą podaj dokładną liczbę z kropką, np. 2.0.", start)
        self.advance()
        if not self.token.isdecimal() or self.pos != start + len(whole) + 1:
            self.error("Po kropce podaj część ułamkową, np. 2.0.", start)
        fraction = self.token
        self.advance()
        return prefix + whole + "." + fraction

    def unit_symbol(self):
        if not self.token.startswith('"'):
            self.error('Umieść jednostkę w cudzysłowach, np. "kg".')
        try:
            symbol = json.loads(self.token)
        except ValueError:
            self.error("Niepoprawny zapis jednostki.")
        self.advance()
        return symbol

    def scaled_number(self, text, scale, pos):
        try:
            return parse_decimal(text, scale)
        except ValueError as exc:
            self.error(str(exc), pos)

    def measure(self, name, field):
        pos = self.pos
        if field.shape:
            self.error("Zakres i skalę można podać tylko dla pola skalarnego.")
        spec = {}
        scaled = self.accept("scale")
        scale = 1
        if scaled:
            scale = self.bounded_literal("Skala", 1, 1000000)
            self.expect("unit")
            unit = self.unit_symbol()
            units = {unit: scale}
            while self.token == "also" and self.peek() != ":":
                self.advance()
                alias = self.unit_symbol()
                if alias in units:
                    self.error(f"Powtórzona jednostka {alias!r} pola {name}.")
                if len(units) >= 32:
                    self.error("Pole może mieć do 31 dodatkowych jednostek.")
                units[alias] = self.bounded_literal("Przelicznik", 1, 1000000)
            spec.update(scale=scale, unit=unit, units=units)
        self.expect("in")
        start = self.pos
        spec["low"] = self.scaled_number(self.number_text(scaled), scale, start)
        self.expect(".")
        self.expect(".")
        self.expect("=")
        start = self.pos
        spec["high"] = self.scaled_number(self.number_text(scaled), scale, start)
        low, high = (-32768, 32767) if field.element == "i16le" else (0, (1 << (8*field.size)) - 1)
        try:
            validate_measure(name, spec, low, high)
        except ValueError as exc:
            self.error(str(exc), pos)
        return spec

    def action_declaration(self):
        name = self.identifier()
        self.expect("(")
        params = {}
        while True:
            field = self.identifier()
            spec = self.fields.get(field)
            if field in params or not spec or spec.shape or len(params) >= 32:
                self.error("Parametry action to 1–32 różne pola skalarne rekordu.")
            self.expect(":")
            if spec.element == "i16le":
                self.error("Parametry action wymagają pola bez znaku.")
            maximum = (1 << (8 * spec.size)) - 1
            low = self.bounded_literal("Dolna granica", 0, maximum)
            self.expect(".")
            self.expect(".")
            self.expect("=")
            high = self.bounded_literal("Górna granica", low, maximum)
            params[field] = [low, high]
            if not self.accept(","):
                break
        self.expect(")")
        reads = self.accept("reads")
        if not reads:
            self.expect("changes")
        self.accept(";")
        action = dict(name=name, params=params)
        if reads:
            action["effect"] = "reads"
        return action

    def display(self, active):
        if self.action:
            self.error("W ramce action użyj ask lub propose zamiast print.")
        return super().display(active)

    def action_statement(self):
        params = self.action["params"]
        if self.accept("ask"):
            field = self.identifier()
            if field not in params:
                self.error("ask wymaga parametru action.")
            return [(self.const(2 + list(params).index(field)), self.true)]
        if not self.accept("propose"):
            self.error("W ramce action użyj ask lub propose.")
        self.expect(self.action["name"])
        self.expect("(")
        guards = []
        for i, (name, (low, high)) in enumerate(params.items()):
            if i:
                self.expect(",")
            self.expect(self.row)
            self.expect(".")
            self.expect(name)
            f = self.fields[name]
            value = self.little_endian(f.offset, f.size)
            guards.append(self.both(self.node(">=", value, self.const(low)),
                                    self.node("<=", value, self.const(high))))
        self.expect(")")
        code = self.const(1)
        for i in reversed(range(len(guards))):
            code = self.select(guards[i], code, self.const(i+2))
        return [(code, self.true)]

    def reset(self, width, output):
        self.plan = Plan(width, output, self.sizes, "f64", version=3 if self.measures else 2)
        self.learned = set()
        self.true = self.node("true")
        self.false = self.node("false")
        self.failure = self.false
        self.locals = {}
        self.proposal = None
        self.proposal_fields = {}

    def node(self, op, *args):
        ref = super().node(op, *args)
        if op not in ("const", "field", "vector", "true", "false", "bound"):
            deps = args[:1] if op in ("digit", "at", "ngrams") else args[1:] if op == "call" else args
            if op == "call" or any(i in self.learned for i in deps):
                self.learned.add(ref)
        return ref

    def field_type(self, depth=0):
        if self.accept("["):
            if depth >= 4:
                self.error("Dopuszczalne są cztery wymiary tablicy.")
            shape, element, size = self.field_type(depth+1)
            self.expect(";")
            count = self.bounded_literal("Wymiar", 1, 4096)
            self.expect("]")
            return (count, *shape), element, size * count
        if self.token not in FIELD_BYTES:
            self.error("Oczekiwano u8, u16le, i16le lub u24le.")
        element = self.token
        self.advance()
        if depth and self.token == "in":
            scalar = Field(self.width, FIELD_BYTES[element], element, ())
            self.element_range = self.measure("element", scalar)
        return (), element, FIELD_BYTES[element]

    def index(self, limit):
        if self.token in self.iterators:
            n = self.iterators[self.token]
            if n > limit:
                self.error("Indeks poza zakresem pola.")
            self.advance()
            return n
        return self.bounded_literal("Indeks", 0, limit)

    def proposal_field(self, name, field):
        variable, source, count = self.proposal
        access = f"{self.row}.{name}[{variable}]"
        if variable not in self.locals:
            self.error(f"W require kandydat {variable} z propose nie jest jeszcze dostępny. "
                       f"Przenieś odczyt {access} do check lub celu maximize/minimize.")
        if len(field.shape) != 1 or self.peek() != "]" or self.peek(2) == "[":
            self.error(f"Indeks z propose musi sam wskazywać element jednowymiarowej tablicy, np. {access}. "
                       "Dla innych odczytów użyj stałej lub stałego iteratora.")
        length, = field.shape
        if source != "range":
            # A shortlist limits the number of proposals, not the IDs in it.
            j = "j"
            while (j == self.row or j in self.locals or j in self.iterators or j in self.functions
                   or j in self.modules or j in self.adapters or j in self.sizes):
                j += "_"
            stop = min(length, 256)
            hint = (f"Użyj stałego iteratora w sum i warunku if, np. "
                    f"sum({j} in 0..{stop}, if {variable} == {j} {{ {self.row}.{name}[{j}] }} else {{ 0 }}).")
            if field.element == "u24le" and stop > 128:
                hint = "Użyj if ze stałymi indeksami. Dla u24le sum ze stałym iteratorem obejmuje do 128 składników."
            origin = "top" if source == "top" else "listy"
            self.error(f"{access} wymaga propose {variable} from 0..K. Liczba propozycji z {origin} "
                       f"nie ogranicza ich wartości. Dodaj do check warunek {variable} < {length}. {hint}")
        if count > length:
            self.error(f"Indeks poza zakresem pola {access}. Zakres propose {variable} from 0..{count} obejmuje indeksy "
                       f"0…{count-1}, a pole dopuszcza 0…{length-1}. Zmniejsz zakres do 0..{length}.")
        self.advance()
        self.expect("]")
        if name not in self.proposal_fields:
            # Only a full range supplies the proof 0 <= candidate < count.
            # A balanced tree keeps the element interval and has depth <= 8.
            candidate = self.locals[variable]
            stride = FIELD_BYTES[field.element]

            def choose(lo, hi):
                if hi == lo + 1:
                    return self.scalar(field.offset + lo * stride, stride, field.element)
                mid = (lo + hi) // 2
                condition = self.node("<", candidate, self.const(mid))
                return self.node("select", condition, choose(lo, mid), choose(mid, hi))

            self.proposal_fields[name] = choose(0, count)
        return self.proposal_fields[name]

    def field(self):
        pos = self.pos
        self.expect(self.row)
        self.expect(".")
        name = self.identifier()
        if name not in self.fields or name in self.hidden:
            self.error(f"Pole {name} nie jest dostępne w tym wyrażeniu.")
        f = self.fields[name]
        offset, size, shape = f.offset, f.size, f.shape
        while shape and self.accept("["):
            n, *shape = shape
            if self.proposal and self.token == self.proposal[0] and self.token not in self.iterators:
                return self.proposal_field(name, f)
            i = self.index(n)
            if self.accept(":"):
                if shape or f.element != "u8":
                    self.error("Wycinek wymaga jednowymiarowej tablicy bajtów.")
                end = self.index(n)
                self.expect("]")
                return self.node("vector", offset+i, offset+end)
            self.expect("]")
            if i == n:
                self.error("Indeks poza zakresem pola.")
            size //= n
            offset += i * size
        if shape:
            if f.element != "u8":
                self.error(f"Podaj indeks każdego wymiaru pola {f.element}.")
            return self.node("vector", offset, offset + size)
        if offset in self.bound_fields:
            ref = self.bound_fields[offset]
            return Measured(name, ref, pos) if "scale" in self.measures[name] else ref
        return self.scalar(offset, size, f.element)

    def scalar(self, offset, size, element):
        if element == "i16le":
            # Keep products unsigned, then apply the sign bit. The IR also
            # infers the exact interval [-32768, 32767] for both branches.
            hi = self.node("field", offset + 1)
            part = self.node("*", self.node("%", hi, self.const(128)), self.const(256))
            lower = self.node("+", self.node("field", offset), part)
            return self.select(self.node(">=", hi, self.const(128)),
                               self.node("-", lower, self.const(32768)), lower)
        return self.little_endian(offset, size)

    def little_endian(self, offset, size):
        x = self.node("field", offset)
        for i in range(1, size):
            part = self.node("*", self.node("field", offset + i), self.const(1 << (8*i)))
            x = self.node("+", x, part)
        return x

    def group(self, start, end):
        body = []
        level = 1
        while self.token:
            token = self.token
            level += int(token == start) - int(token == end)
            if not level:
                body.append(("", self.pos))
                self.advance()
                return body
            body.append((token, self.pos))
            self.advance()
        self.error(f"Brak {end}.")

    @contextmanager
    def scope(self, body, names, iterators):
        self.remaining -= len(body)
        if self.remaining < 0:
            self.error("Po rozwinięciu przekroczono limit 65536 tokenów.")
        saved = self.token, self.pos, self.tokens, self.pending, self.locals, self.iterators
        Tokens.__init__(self, self.source, body)
        self.locals, self.iterators = names, iterators
        try:
            yield
            if self.token:
                self.error("Nadmiarowy kod w rozwinięciu.")
        finally:
            self.token, self.pos, self.tokens, self.pending, self.locals, self.iterators = saved

    def loop(self):
        name = self.local()
        if name in self.iterators or name in self.functions:
            self.error("Nazwa indeksu jest już zajęta.")
        self.expect("in")
        first = self.bounded_literal("Początek", 0, 4095)
        self.expect(".")
        self.expect(".")
        stop = self.bounded_literal("Koniec", first+1, 4096)
        if stop - first > 256:
            self.error("Pętla może wykonać do 256 kroków.")
        return name, range(first, stop)

    def matches(self, ref, wanted):
        t = self.plan.type(ref)
        if wanted == "text":
            self.error("Funkcje immutable w record wymagają liczby, bool lub wektora bajtów. "
                       "Typ text jest dostępny w programie sekwencyjnym.")
        if isinstance(wanted, ArrayType):
            return wanted.element == (0, 255) and t.kind == "vector" and wanted.size == t.width
        if wanted == "bool":
            return t == BOOL
        return t.kind == "int" and wanted[0] <= t.low <= t.high <= wanted[1]

    @contextmanager
    def function_scope(self, f, params, module):
        # Arguments are evaluated in the caller. A helper can only access
        # functions and imports declared in its own file.
        saved = self.functions, self.modules, self.row, self.sizes, self.adapters
        if module is not None:
            self.functions, self.modules = module
            self.row, self.sizes, self.adapters = None, {}, {}
        self.stack.append(f)
        try:
            with self.scope(f.body, params, {}):
                yield
        finally:
            self.stack.pop()
            self.functions, self.modules, self.row, self.sizes, self.adapters = saved

    def invoke(self, active, depth, module=None):
        functions, modules = module if module is not None else (self.functions, self.modules)
        if self.token not in functions:
            self.error(f"Brak funkcji {self.token!r} w module.")
        f = functions[self.token]
        if any(f is parent for parent in self.stack) or len(self.stack) >= 16:
            self.error("Rekurencja lub przekroczono 16 poziomów wywołań.")
        self.advance()
        self.expect("(")
        params = {}
        for name, kind in f.params:
            if params:
                self.expect(",")
            if (name in functions or name in modules or
                    module is None and (name == self.row or name in self.sizes or name in self.adapters)):
                self.error(f"Parametr {name} przesłania deklarację.")
            value = self.expression(active, depth+1)
            if value in self.learned:
                self.error("Model nie może ustalać argumentów funkcji immutable.")
            if not self.matches(value, kind):
                self.error(f"Niepoprawny typ argumentu {name} funkcji {f.name}.")
            params[name] = value
        self.expect(")")
        with self.function_scope(f, params, module):
            while self.accept("let"):
                self.declare(active)
                self.accept(";")
            self.expect("return")
            ref = self.expression(active, depth+1)
            self.accept(";")
            if not self.matches(ref, f.result):
                self.error(f"Wynik funkcji {f.name} poza typem.")
        return ref

    def local(self):
        if (self.token in self.adapters or self.token in self.functions or self.token in self.iterators
                or self.token in self.modules):
            self.error("Zajęta nazwa.")
        return super().local()

    def call(self, active, depth):
        if self.decision or self.stack:
            self.error("W regule i funkcji immutable model jest niedostępny.")
        if self.peek(2) == self.row and self.peek(3) == ")":
            self.error("Podaj konkretne pola rekordu.")
        return super().call(active, depth)

    def declare(self, active):
        operation = self.peek(2)
        if self.peek() == "=" and ((operation == "probe" and self.peek(3) in self.adapters)
                                or (operation == "agree" and self.peek(3) == "("
                                    and "agree" not in self.sizes and "agree" not in self.functions)):
            if self.stack or self.decision:
                self.error("Podpowiedzi są dostępne tylko w ramce.")
            from .probe import probe, agree
            name = self.local()
            self.expect("=")
            self.expect(operation)
            result = (probe if operation == "probe" else agree)(self, active)
            if operation == "probe":
                # Keep provenance separate from shared constants and raw features,
                # even if a zero-weight model always returns the same label.
                result = {k:self.node("select", self.true, ref, ref) for k,ref in result.items()}
                self.learned.update(result.values())
            self.locals[name] = result
            return
        return super().declare(active)

    def plain(self, value):
        if isinstance(value, Measured):
            field = f"{self.row}.{value.name}"
            measure = self.measures[value.name]
            self.error(f"Pole {field} ma skalę {measure['scale']} i jednostkę {measure['unit']}. "
                       f"Możesz je porównać, np. {field} <= 2.0. "
                       f"raw({field}) zwraca liczbę bez jednostki i informacji o skali. "
                       "Przed dodawaniem lub odejmowaniem sprawdź, czy oba pola mają tę samą "
                       "skalę i jednostkę.", value.position)
        if isinstance(value, DecimalLiteral):
            self.error("Literał dziesiętny wymaga porównania z polem ze skalą.", value.position)
        return value

    def expression(self, active, depth=0, minimum=1):
        # Węzeł przechodzący poza wyrażenie (let, print, argument, ...) nie może
        # po cichu zgubić skali, nawet gdy inny odczyt tego pola użył raw().
        return self.plain(super().expression(active, depth, minimum))

    def boolean(self, ref):
        super().boolean(self.plain(ref))

    def operands(self, op, left, right):
        if op in ("==", "!=", "<", ">", "<=", ">="):
            if isinstance(left, Measured) and isinstance(right, Measured):
                a, b = self.measures[left.name], self.measures[right.name]
                if (a["scale"], a["unit"]) != (b["scale"], b["unit"]):
                    self.error("Porównywane pola wymagają tej samej jednostki głównej i skali.",
                               right.position)
                return left.ref, right.ref
            for measured, literal in ((left, right), (right, left)):
                if isinstance(measured, Measured) and isinstance(literal, DecimalLiteral):
                    scale = self.measures[measured.name]["scale"]
                    value = self.scaled_number(literal.text, scale, literal.position)
                    ref = self.const(value)
                    return (measured.ref, ref) if left is measured else (ref, measured.ref)
        return self.plain(left), self.plain(right)

    def atom(self, active, depth):
        if self.token in self.modules:
            module = self.modules[self.token]
            self.advance()
            self.expect(".")
            return self.invoke(active, depth, module)
        if self.accept("if"):
            condition = self.expression(active, depth+1)
            self.boolean(condition)
            self.expect("{")
            yes = self.expression(self.both(active, condition), depth+1)
            self.expect("}")
            self.expect("else")
            self.expect("{")
            no = self.expression(self.both(active, self.negate(condition)), depth+1)
            self.expect("}")
            kind = self.plan.type(yes).kind
            if kind not in ("int", "bool") or self.plan.type(no).kind != kind:
                self.error("Obie gałęzie if muszą zwracać liczby całkowite albo obie bool.")
            # Keep both branches visible to the type and provenance checks,
            # including for a constant condition.
            return self.node("select", condition, yes, no)
        if (self.token.isdecimal() and self.peek() == "." or
                self.token == "-" and self.peek().isdecimal() and self.peek(2) == "."):
            if self.stack:
                self.error("Literał dziesiętny wymaga porównania z polem ze skalą w ramce.")
            pos = self.pos
            return DecimalLiteral(self.number_text(True), pos)
        if (self.token == "raw" and self.peek() == "(" and
                "raw" not in self.functions and "raw" not in self.sizes):
            self.advance()
            self.expect("(")
            if self.stack:
                field = self.peek(2) if self.token == self.row and self.peek() == "." else "pole"
                self.error(f"Funkcja immutable nie ma dostępu do rekordu. Przekaż raw({self.row}.{field}) "
                           f"jako argument funkcji {self.stack[-1].name} przy wywołaniu w frame. "
                           "Funkcja dostanie liczbę bez jednostki i informacji o skali.")
            if self.token != self.row:
                self.error(f"Podaj bezpośrednio pole ze skalą, np. raw({self.row}.pole).")
            value = self.field()
            self.expect(")")
            if not isinstance(value, Measured):
                self.error("raw wymaga pola ze skalą.")
            return value.ref
        result = self.locals.get(self.token)
        if isinstance(result, dict):
            self.advance()
            self.expect(".")
            field = self.identifier()
            if field not in result:
                self.error(f"Nieznane pole wyniku {field!r}.")
            return result[field]
        if self.token == "abs" and self.peek() == "(" and "abs" not in self.functions and "abs" not in self.sizes:
            self.advance()
            self.expect("(")
            value = self.expression(active, depth+1)
            self.expect(")")
            return self.node("abs", value)
        if self.token == "bit" and self.peek() == "(":
            if "bit" in self.functions or "bit" in self.sizes:
                self.error("Wywołanie bit(…) oznacza wbudowany odczyt bitu. Zmień nazwę własnej funkcji lub modelu bit.")
            self.advance()
            self.expect("(")
            value = self.expression(active, depth+1)
            self.expect(",")
            i = self.index(30)
            self.expect(")")
            return self.node("%", self.node("/", value, self.const(1 << i)), self.const(2))
        if self.token == self.row:
            if self.stack:
                self.error("Przekaż pole rekordu do funkcji jako argument.")
            return self.field()
        if self.token in self.functions:
            return self.invoke(active, depth)
        if self.token in self.iterators:
            value = self.iterators[self.token]
            self.advance()
            return self.const(value)
        if self.token == "sum" and self.peek() == "(" and self.peek(3) == "in":
            self.advance()
            self.expect("(")
            name, indices = self.loop()
            self.expect(",")
            expr = self.group("(", ")")
            total = self.const(0)
            for i in indices:
                with self.scope(expr, self.locals, {**self.iterators, name: i}):
                    total = self.node("+", total, self.expression(active, depth+1))
            return total
        if self.token in self.locals and self.peek() == "[" and self.peek(2) in self.iterators:
            x = self.locals[self.token]
            self.advance()
            self.expect("[")
            vector = self.plan.type(x)
            index = self.index(vector.width-1)
            self.expect("]")
            if self.plan.ops[x][0] == "vector":
                return self.node("field", vector.low + index)
            return self.node("at", x, index)
        if self.token in ("len", "min", "max") and self.peek(2) == self.row and self.peek(3) == ")":
            self.error("Wybierz konkretne pole.")
        return super().atom(active, depth)

    def reduction(self, active, depth):
        if self.token not in ("min", "max"):
            return super().reduction(active, depth)
        op = self.token
        self.advance()
        self.expect("(")
        a = self.expression(active, depth+1)
        if self.accept(")"):
            if self.plan.type(a).kind != "vector":
                self.error(f"{op} wymaga wektora lub dwóch liczb całkowitych.")
            return self.node(op, a)
        self.expect(",")
        b = self.expression(active, depth+1)
        self.expect(")")
        return self.node("select", self.node("<" if op == "min" else ">", a, b), a, b)

    def extra_statement(self, active, depth):
        if self.action:
            return self.action_statement()
        if self.accept("emit"):
            x = self.expression(active)
            if not byte(self.plan.type(x)):
                self.error("emit wymaga pojedynczego bajtu 0…255.")
            return [(x, self.true)]
        if not self.accept("for"):
            self.error(f"Nieznana instrukcja rekordu {self.token!r}.")
        name, indices = self.loop()
        opening = self.pos
        self.expect("{")
        body = self.group("{", "}")
        body[-1:] = [("}", body[-1][1]), ("", body[-1][1])]
        body.insert(0, ("{", opening))
        slots = []
        for i in indices:
            with self.scope(body, self.locals, {**self.iterators, name: i}):
                slots.extend(self.block(active, depth+1))
            if len(slots) > self.plan.output:
                self.error("Przekroczono limit output w pętli.")
        return slots

    def layout(self):
        return {name: vars(field) for name, field in self.fields.items()}


def compile_record(source, base_dir="."):
    from aim_lang.frames.onnx_graph import export
    from aim_lang.core.contracts import save_tensors as save

    parser = Record(source, base_dir)
    if parser.decision:
        from .decisions import compile_decision
        return compile_decision(parser)
    plan = parser.parse()
    info = plan.manifest(parser.models)
    plan.encode(parser.tensors)
    meta = {"aim.format": "6", "aim.kind": "record", "aim.frames": json.dumps(info, separators=(",", ":")),
            "aim.layout": json.dumps(parser.layout(), separators=(",", ":"))}
    if parser.teacher:
        meta["aim.teacher"] = parser.teacher
    if parser.measures:
        meta["aim.format"] = "18"
        meta["aim.measures"] = json.dumps(parser.measures, separators=(",", ":"))
    if parser.action:
        # A legacy record reader would present the proposal tag as an ordinary output.
        meta["aim.format"] = "15"
        meta["aim.action"] = json.dumps(parser.action, separators=(",", ":"))
    return save(parser.tensors, metadata=meta), export(plan, parser.tensors, info, meta)


def run_record(safe, batch):
    from safetensors.numpy import load
    return prepare_frames(load(safe))(batch)
