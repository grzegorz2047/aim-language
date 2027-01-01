"""Tokeny i sygnatury funkcji AIM, wraz z pozycjami w pliku źródłowym."""

import json
import re
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

from .integers import bounds
from .network import CompileError, Test


TOKEN = re.compile(
    r'\s+|#[^\n]*|"(?:[^"\\\n]|\\[^\n])*"|==|!=|<=|>=|->|&&|\|\||[^\W\d]\w*|\d+|.'
)
KEYWORDS = {"let", "true", "false", "if", "else", "for", "in", "input", "print"}
Type = str | tuple[int, int]  # "bool", "text" lub zakres liczby całkowitej


TEXT_FILTERS = ("remove_spaces", "digits_only", "normalize_spaces")


@dataclass(frozen=True)
class Text:
    """Literał, opis przejścia po input lub wyniki warunkowych return."""

    data: bytes | None = None
    transform: str = "identity"
    choices: tuple[tuple[Test | None, "Text"], ...] = ()
    leaves: int = 1

    @property
    def uses_input(self):
        if self.choices:
            return any(value.uses_input for _, value in self.choices)
        return self.data is None

    def filtered(self, name):
        if self.choices:
            return replace(self, choices=tuple(
                (test, value.filtered(name)) for test, value in self.choices
            ))
        if self.data is not None:
            if name == "remove_spaces":
                return Text(self.data.replace(b" ", b""))
            if name == "digits_only":
                return Text(bytes(b for b in self.data if 48 <= b <= 57))
            if name == "normalize_spaces":
                return Text(b" ".join(self.data.split()))
            raise ValueError(name)

        # Cyfry przechodzą przez wszystkie filtry. Po normalizacji jedyny
        # odstęp to spacja. Odwrotna kolejność zachowuje np. podział po LF.
        prev = self.transform
        if "digits_only" in (prev, name):
            return Text(transform="digits_only")
        if prev == "remove_whitespace" or name == prev:
            return self
        if name == "remove_spaces" and prev in ("normalize_spaces", "normalize_without_spaces"):
            return Text(transform="remove_whitespace")
        if name == "normalize_spaces" and prev in ("remove_spaces", "normalize_without_spaces"):
            return Text(transform="normalize_without_spaces")
        return Text(transform=name)


# Tylko zamknięty zbiór szablonów kompilatora, bez wstawiania danych z programu.
_NORMALIZE = """
    let started = false
    let pending = false
    for b in input {
        {space_case} (b >= 9 && b <= 13) {
            pending = started
        } else {
            if pending { print " " }
            pending = false
            print b
            started = true
        }
    }
"""


def text_loop(transform):
    """Zbuduj prywatną pętlę w AIM z osobnym zakresem dla zmiennych roboczych."""
    bodies = {
        "identity": "for b in input { print b }",
        "remove_spaces": 'for b in input { if b != " " { print b } }',
        "digits_only": 'for b in input { if b >= "0" && b <= "9" { print b } }',
        "remove_whitespace": 'for b in input { if b != " " && (b < 9 || b > 13) { print b } }',
        "normalize_spaces": _NORMALIZE.replace("{space_case}", 'if b == " " ||'),
        "normalize_without_spaces": _NORMALIZE.replace("{space_case}", 'if b == " " {} else if'),
    }
    source = "fn stream() {" + bodies[transform] + "}"
    functions, *_ = _split_file(source, Path("std:text"))
    return replace(functions["stream"], name="<std:text>", reads_input=True)


@dataclass(frozen=True)
class ArrayType:
    element: Type
    size: int


@dataclass(frozen=True)
class ModulePosition:
    # Token nie traci pliku po rozwinięciu wywołania w innym module.
    path: Path
    source: str
    offset: int


Position = int | ModulePosition


def source_message(source, pos, message):
    prefix = ""
    if isinstance(pos, ModulePosition):
        prefix = f"{pos.path}:"
        source, pos = pos.source, pos.offset
    line = source.count("\n", 0, pos) + 1
    col = pos - source.rfind("\n", 0, pos)
    return f"{prefix}{line}:{col}  {message}"


def source_error(source, pos, message):
    return CompileError(source_message(source, pos, message))


@dataclass(frozen=True)
class Training:
    position: Position
    data: str
    epochs: int
    learning_rate: float
    seed: int = 42
    validate: str | None = None
    classes: tuple[str, ...] | None = None
    weights: str = "f32"
    text_ngrams: int | None = None


@dataclass(frozen=True)
class Function:
    name: str
    position: Position
    params: tuple[tuple[str, Type | ArrayType], ...]
    result: Type | None
    body: list[tuple[str, Position]]
    immutable: bool = False
    reads_input: bool = False
    text_filter: bool = False


class Tokens:
    def __init__(self, source, tokens, *, warn=None):
        self.source = source
        self.tokens = iter(tokens)
        self.pending = deque()
        self._warn = warn
        self.advance()

    def advance(self):
        self.token, self.pos = (self.pending.popleft() if self.pending
                                else next(self.tokens, ("", len(self.source))))

    def peek(self, distance=1):
        while len(self.pending) < distance:
            self.pending.append(next(self.tokens, ("", len(self.source))))
        return self.pending[distance-1][0]

    def error(self, message, pos=None):
        raise source_error(self.source, self.pos if pos is None else pos, message)

    def warn(self, message, pos=None):
        if self._warn is not None:
            self._warn(self.pos if pos is None else pos, message)

    def ascii_digits(self, token=None, pos=None, *, emit_warning=True):
        raw = self.token if token is None else token
        if raw.isascii():
            return raw
        normalized = "".join(str(int(char)) for char in raw)
        if emit_warning:
            self.warn(
                f"Literał {raw!r} zawiera cyfry spoza ASCII (odczytano jako {normalized}). "
                "Użyj cyfr 0–9.",
                self.pos if pos is None else pos,
            )
        return normalized

    def accept(self, expected):
        if self.token != expected:
            return False
        self.advance()
        return True

    def expect(self, expected):
        if not self.accept(expected):
            self.error(f"Oczekiwano {expected!r}, znaleziono {self.token!r}.")

    def identifier(self):
        name = self.token
        if not name.isidentifier() or name in KEYWORDS:
            self.error(f"Niepoprawna nazwa {name!r}.")
        self.advance()
        return name

    def declared_type(self):
        if self.accept("bool"):
            return "bool"
        if not re.fullmatch(r"[ui][1-9][0-9]?", self.token):
            self.error("Oczekiwano typu bool, u1…u64 lub i2…i64.")
        signed = self.token[0] == "i"
        width = int(self.token[1:])
        if width > 64 or (signed and width < 2):
            self.error("Typ liczbowy musi należeć do zakresu u1…u64 lub i2…i64.")
        self.advance()
        return bounds(width, signed)

    def function_type(self):
        if self.token == "string":
            self.error("Typ tekstowy w AIM to text. Użyj np. s: text.")
        return "text" if self.accept("text") else self.declared_type()

    def array_type(self):
        element = self.declared_type()
        self.expect(";")
        size = self.bounded_literal("Długość tablicy", 1, 256)
        self.expect("]")
        return ArrayType(element, size)

    def model_name(self):
        name = self.identifier()
        if name in ("fn", "main", "return", "wrap", "len", "while"):
            self.error(f"Zastrzeżona nazwa modelu {name!r}.")
        return name

    def ensemble(self):
        self.expect("ensemble")
        pos = self.pos
        name = self.model_name()
        self.expect("=")
        self.expect("[")
        members = []
        seen = set()
        while self.token != "]":
            if members:
                self.expect(",")
            if self.token in seen:
                self.error(f"Powtórzony model {self.token!r} w zespole.")
            seen.add(self.token)
            members.append(self.identifier())
        self.expect("]")
        if len(members) < 2:
            self.error("Zespół wymaga co najmniej dwóch różnych modeli.", pos)
        self.accept(";")
        return name, members, pos

    def path(self):
        if not self.token.startswith('"'):
            self.error('Podaj ścieżkę do pliku w podwójnych cudzysłowach.')
        try:
            path = json.loads(self.token)
            path.encode("utf-8")
        except ValueError:
            self.error("Niepoprawna ścieżka do pliku.")
        if not path or any(ord(char) < 32 for char in path):
            self.error("Niepoprawna ścieżka do pliku. Użyj / do rozdzielania katalogów.")
        self.advance()
        return path

    def bounded_literal(self, label, low, high):
        raw, pos = self.token, self.pos
        if not raw.isdecimal():
            self.error(f"{label} wymaga stałej całkowitej z zakresu {low}…{high}.")
        normalized = self.ascii_digits(raw, pos, emit_warning=False)
        digits = normalized.lstrip("0") or "0"
        if len(digits) > len(str(high)) or not low <= int(digits) <= high:
            self.error(f"{label} wymaga stałej całkowitej z zakresu {low}…{high}.")
        if not raw.isascii():
            self.ascii_digits(raw, pos, emit_warning=True)
        self.advance()
        return int(digits)

    def model(self):
        self.expect("model")
        name = self.model_name()
        if self.accept("{"):
            pos = self.pos
            self.expect("input")
            sizes = [self.bounded_literal("input", 1, 256)]
            self.accept(";")
            while self.accept("hidden"):
                if len(sizes) == 8:
                    self.error("Model może mieć najwyżej 7 warstw ukrytych.")
                sizes.append(self.bounded_literal("hidden", 1, 256))
                self.expect("relu")
                self.accept(";")
            self.expect("output")
            sizes.append(self.bounded_literal("output", 2, 256))
            self.accept(";")
            self.expect("}")
            self.accept(";")
            return name, tuple(sizes), pos
        self.expect("from")
        pos = self.pos
        path = self.path()
        self.accept(";")
        return name, path, pos

    def training(self):
        pos = self.pos
        self.expect("train")
        name = self.model_name()
        self.expect("from")
        path = self.path()
        self.expect("{")
        options = {}
        while self.token != "}":
            key = self.token
            if key in options:
                self.error(f"Powtórzony parametr treningu {key!r}.")
            if self.accept("epochs"):
                options[key] = self.bounded_literal(key, 1, 100000)
            elif self.accept("seed"):
                options[key] = self.bounded_literal(key, 0, 2**32 - 1)
            elif self.accept("learning_rate"):
                start = self.pos
                raw_int = self.token
                if not raw_int.isdecimal():
                    self.error("Podaj learning_rate jako liczbę, np. 0.1.")
                norm_int = self.ascii_digits(raw_int, start, emit_warning=False)
                self.advance()
                if self.accept("."):
                    if not self.token.isdecimal():
                        self.error("Po kropce podaj cyfry.")
                    raw_frac = self.token
                    norm_frac = self.ascii_digits(raw_frac, self.pos, emit_warning=False)
                    raw = f"{raw_int}.{raw_frac}"
                    normalized = f"{norm_int}.{norm_frac}"
                    self.advance()
                else:
                    raw, normalized = raw_int, norm_int
                rate = float(normalized)
                if not 0 < rate <= 1:
                    self.error("learning_rate musi być większe od 0 i nie większe niż 1.", start)
                if not raw.isascii():
                    self.warn(
                        f"Literał {raw!r} zawiera cyfry spoza ASCII (odczytano jako {normalized}). "
                        "Użyj cyfr 0–9.",
                        start,
                    )
                options[key] = rate
            elif self.accept("validate"):
                options[key] = self.path()
            elif self.accept("classes"):
                self.expect("[")
                names = []
                while self.token != "]":
                    if names:
                        self.expect(",")
                    if len(names) == 256 or not self.token.startswith('"'):
                        self.error('W classes podaj do 256 nazw w podwójnych cudzysłowach.')
                    try:
                        names.append(json.loads(self.token))
                    except ValueError:
                        self.error("Niepoprawny napis w classes.")
                    self.advance()
                self.expect("]")
                options[key] = tuple(names)
            elif self.accept("weights"):
                if self.token not in ("f32", "int8"):
                    self.error("W weights podaj f32 albo int8.")
                options[key] = self.token
                self.advance()
            elif self.accept("text_ngrams"):
                options[key] = self.bounded_literal(key, 8, 256)
            else:
                self.error("Oczekiwano epochs, learning_rate, seed, validate, classes, weights, text_ngrams lub końca train.")
            self.accept(";")
        self.expect("}")
        self.accept(";")
        for key in ("epochs", "learning_rate"):
            if key not in options:
                self.error(f"Brakuje {key} w bloku train.", pos)
        return name, Training(pos, path, **options)

    def function(self):
        self.expect("fn")
        position = self.pos
        name = self.identifier()
        if name in ("wrap", "return", "fn"):
            self.error(f"Zastrzeżona nazwa funkcji {name!r}.", position)
        self.expect("(")
        params = {}
        if self.token != ")":
            while True:
                if self.token == ")":
                    self.error("Usuń nadmiarowy przecinek przed ')' w liście parametrów.")
                if self.token in params:
                    self.error(f"Powtórzony parametr {self.token!r}.")
                parameter = self.identifier()
                if not self.accept(":"):
                    self.error(f"Parametr {parameter!r} wymaga dwukropka i typu, np. {parameter}: u8.")
                params[parameter] = self.array_type() if self.accept("[") else self.function_type()
                if not self.accept(","):
                    break
        if not self.accept(")"):
            self.error("Oczekiwano ',' między parametrami lub ')' na końcu listy.")
        result = self.function_type() if self.accept("->") else None
        if name == "main" and (params or result is not None):
            self.error("Punkt wejścia musi mieć postać fn main() bez typu wyniku.", position)
        if name == "len" and len(params) == 1 and isinstance(next(iter(params.values())), ArrayType):
            self.error("len(tablica) jest wbudowane. Wybierz inną nazwę funkcji.", position)
        self.expect("{")
        body = []
        level = 1
        while self.token:
            if self.token == "{":
                level += 1
            elif self.token == "}":
                level -= 1
                if not level:
                    # Własny koniec strumienia zachowuje lokalizację błędu w ciele.
                    body.append(("", self.pos))
                    self.advance()
                    self.accept(";")
                    return Function(name, position, tuple(params.items()), result, body)
            body.append((self.token, self.pos))
            self.advance()
        self.error(f"Brak zamknięcia ciała funkcji {name!r}.")


def _looks_like_function(cursor):
    """Rozpoznaj nagłówek fn, zachowując zgodność ze zmienną fn sprzed 0.3."""
    following = cursor.peek()
    if (cursor.token != "fn" or not following.isidentifier()
            or following in KEYWORDS or cursor.peek(2) != "("):
        return False
    i = 3
    parens = 1
    while i <= 1024:
        tok = cursor.peek(i)
        if not tok or tok in ("{", "}"):
            return False
        if tok == ":" and parens == 1:
            return True
        if tok == "(":
            parens += 1
        elif tok == ")":
            parens -= 1
            if parens == 0:
                return cursor.peek(i + 1) in ("{", "->")
        i += 1
    return False


def _split_file(source, module=None, warn=None, policies=None):
    def position(offset):
        return offset if module is None else ModulePosition(module, source, offset)

    def lex():
        for match in TOKEN.finditer(source):
            token = match.group()
            if not token.isspace() and not token.startswith("#"):
                yield token, position(match.start())
        yield "", position(len(source))

    cursor = Tokens(source, lex(), warn=warn)
    imports = []
    functions = {}
    models = {}
    ensembles = {}
    training = {}
    script = []
    depth = 0
    while cursor.token:
        policy = None
        if (cursor.token in ("adaptive", "immutable") and cursor.peek() == "model"
                and cursor.peek(2).isidentifier() and cursor.peek(3) in ("{", "from")):
            policy = cursor.token
            cursor.advance()
        elif (cursor.token == "immutable" and cursor.peek() == "fn"
              and cursor.peek(2).isidentifier() and cursor.peek(3) == "("):
            policy = cursor.token
            cursor.advance()
        # W starszych programach fn może być nazwą zmiennej lub bajtu.
        following = cursor.peek()
        named = following.isidentifier() and following not in KEYWORDS
        from_path = (cursor.token in ("model", "train") and named and cursor.peek(2) == "from"
                     and cursor.peek(3).startswith('"'))
        is_model = (cursor.token == "model" and named and (from_path or cursor.peek(2) == "{"))
        is_ensemble = (cursor.token == "ensemble" and named and cursor.peek(2) == "="
                       and cursor.peek(3) == "[")
        if cursor.token == "import" and following.startswith('"'):
            if depth:
                cursor.error("Import umieść na najwyższym poziomie.")
            pos = cursor.pos
            cursor.advance()
            imports.append((cursor.path(), pos))
            cursor.accept(";")
            if script:
                script.append(("<fn>", pos))
        elif cursor.token == "train" and from_path:
            if depth:
                cursor.error("Trening zadeklaruj na najwyższym poziomie.")
            name, plan = cursor.training()
            if name in training:
                cursor.error(f"Powtórzony trening modelu {name!r}.", plan.position)
            training[name] = plan
            if script:
                script.append(("<fn>", plan.position))
        elif is_model or is_ensemble:
            if depth:
                cursor.error("Model lub zespół zadeklaruj na najwyższym poziomie.")
            name, spec, pos = cursor.model() if is_model else cursor.ensemble()
            if name in functions or name in models or name in ensembles:
                cursor.error(f"Zajęta nazwa modelu {name!r}.", pos)
            declarations = models if is_model else ensembles
            declarations[name] = (spec, pos)
            if policy and policies is not None:
                policies[name] = policy
            if script:
                script.append(("<fn>", pos))
        elif _looks_like_function(cursor):
            if depth:
                cursor.error("Funkcję zadeklaruj na najwyższym poziomie.")
            function = cursor.function()
            if policy == "immutable":
                function = replace(function, immutable=True)
            if function.name in models or function.name in ensembles:
                cursor.error(f"Nazwa {function.name!r} jest już nazwą modelu.", function.position)
            if function.name in functions:
                cursor.error(f"Powtórzona funkcja {function.name!r}.", function.position)
            functions[function.name] = function
            # Definicja nie może łączyć dwóch fragmentów wyrażenia.
            if script:
                script.append(("<fn>", function.position))
        else:
            depth += int(cursor.token == "{") - int(cursor.token == "}")
            script.append((cursor.token, cursor.pos))
            cursor.advance()
    if "main" in functions and script:
        cursor.error("Przenieś instrukcje z poziomu pliku do fn main().", script[0][1])
    return functions, script, models, ensembles, training, imports


def split_program(source, *, base_dir=".", dependencies=None, warn=None, policies=None):
    """Rozwiąż importy w jednej przestrzeni nazw przed rozwinięciem wywołań."""
    functions, script, models, ensembles, training, imports = _split_file(
        source, warn=warn, policies=policies)
    loaded = set()
    builtins = set()
    visiting = []

    def load(base, spec, position):
        def fail(message):
            raise source_error(source, position, message)

        if spec.startswith("std:"):
            if spec != "std:text":
                fail(f"Nieznany moduł standardowy {spec!r}. Użyj import \"std:text\".")
            if spec in builtins:
                return
            for name in TEXT_FILTERS:
                if name in functions or name in models or name in ensembles:
                    fail(f"Kolizja nazwy {name!r} przy imporcie {spec!r}. Zmień nazwę definicji.")
                functions[name] = Function(name, position, (("text", "text"),), "text", [],
                                           text_filter=True)
            builtins.add(spec)
            return
        if Path(spec).suffix.lower() != ".aim":
            fail(f"Import {spec!r} wymaga pliku z rozszerzeniem .aim.")
        try:
            path = (base / spec).resolve()
        except (OSError, RuntimeError) as error:
            fail(f"Nie można rozwiązać ścieżki modułu {spec!r}. {error}")
        if path in loaded:
            return
        if path in visiting:
            cycle = visiting[visiting.index(path):] + [path]
            fail("Cykl importów. " + " → ".join(p.name for p in cycle))
        if len(visiting) >= 64:
            fail("Przekroczono 64 poziomy importów.")
        visiting.append(path)
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, ValueError) as error:
            fail(f"Nie można odczytać modułu {spec!r}. {error}")
        fns, statements, nets, groups, plans, links = _split_file(
            text, path, warn=warn, policies=policies)
        for nested, pos in links:
            load(path.parent, nested, pos)
        if statements or "main" in fns:
            fail(f"Moduł {spec!r} może zawierać tylko definicje i importy, bez main.")
        for name in (*fns, *nets, *groups):
            if name in functions or name in models or name in ensembles:
                fail(f"Kolizja nazwy {name!r} przy imporcie {spec!r}. Zmień nazwę definicji.")
        functions.update(fns)
        ensembles.update(groups)
        for name, (value, pos) in nets.items():
            if isinstance(value, str):
                value = str(path.parent / value)
            models[name] = value, pos
        for name, plan in plans.items():
            if name in training:
                fail(f"Powtórzony trening modelu {name!r} przy imporcie {spec!r}.")
            training[name] = replace(
                plan, data=str(path.parent / plan.data),
                validate=str(path.parent / plan.validate) if plan.validate else None,
            )
        visiting.pop()
        loaded.add(path)

    for spec, position in imports:
        load(Path(base_dir), spec, position)
    if dependencies is not None:
        dependencies.update(loaded)
    return functions, script, models, ensembles, training
