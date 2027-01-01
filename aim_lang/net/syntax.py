"""Składnia sieci AIM. Każde let nazywa wynik jednego działania na tensorach."""

import json
import math
import re
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Port:
    name: str
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class Graph:
    name: str
    inputs: tuple[Port, ...]
    output: Port
    file: str
    sha256: str


@dataclass(frozen=True)
class Step:
    output: str
    op: str
    args: tuple[str, ...]
    attrs: dict


@dataclass(frozen=True)
class If(Step):
    """Wybór gałęzi. op to znak porównania, a args to jego dwa argumenty.

    Każda gałąź to niepusty ciąg działań, a jej wynikiem jest ostatnie z nich. Wynik bez nazwy
    dostaje ją w kompilatorze, razem z nazwą warunku.
    """
    then: tuple[Step, ...]
    other: tuple[Step, ...]
    condition: str = ""


@dataclass(frozen=True)
class Function:
    name: str
    inputs: tuple[Port, ...]
    output: Port
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class Net:
    name: str
    input: Port
    outputs: tuple[Port, ...]
    opset: int
    ir_version: int
    weights_file: str | None
    weights_sha256: str | None
    weights: tuple[Port, ...]
    graphs: tuple[Graph, ...]
    steps: tuple[Step, ...]
    functions: tuple[Function, ...] = ()
    recipes: tuple[Step, ...] = ()


MAX_VECTOR_F32 = 4096
MAX_IMPORTS = 64
MAX_OUTPUTS = 256
MAX_DEPTH = 64  # Poziomy funkcji fn wywoływanych jedna w drugiej.
_TYPES = {"f32", "f64", "f16", "i64", "i32", "i16", "i8", "u8", "u16", "u32", "u64", "bool"}
_RESERVED = {"opset", "ir", "weights", "weight", "sha256", "graph", "from", "net", "let", "return"}
_BINARY = {"@": "matmul", "+": "add", "-": "sub", "*": "mul", "/": "div"}
_SYMBOL = {value: key for key, value in _BINARY.items()}
COMPARE = {">": "Greater", ">=": "GreaterOrEqual", "<": "Less", "<=": "LessOrEqual", "==": "Equal"}
_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_NUMBER = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
_TOKEN = re.compile(
    r'\s+|//[^\r\n]*|#[^\r\n]*|"(?:[^"\\\n]|\\[^\n])*"|->|' + _NAME + "|" + _NUMBER + "|."
)


def is_identifier(name: str) -> bool:
    return name not in _RESERVED and re.fullmatch(_NAME, name) is not None


def all_steps(steps):
    """Wszystkie działania razem z obiema gałęziami każdego if, w kolejności zapisu."""
    for step in steps:
        yield step
        if isinstance(step, If):
            yield from step.then
            yield from step.other


def _renamed(steps, names):
    """Zamień nazwy wywoływanych funkcji, także w gałęziach."""
    def rename(s):
        if isinstance(s, If):
            return replace(s, then=_renamed(s.then, names), other=_renamed(s.other, names))
        return replace(s, op=names[s.op]) if s.op in names else s
    return tuple(map(rename, steps))


def _operations():
    """Nazwy działań wbudowanych. Kompilator importuje ten plik, więc czytamy je dopiero tutaj."""
    from .build import DTYPES, OPS
    return OPS.keys() | DTYPES.keys() | {"vector_f32"}


def check_order(functions, names):
    """Funkcja woła tylko funkcje zapisane wyżej, więc rekurencja nie jest możliwa."""
    defined = set()
    for fn in functions:
        wrong = [s.op for s in fn.steps if s.op in names and s.op not in defined]
        if wrong:
            raise ValueError(f"Funkcja {fn.name!r} może wywoływać tylko funkcje zapisane wyżej, "
                             f"a {wrong[0]!r} nie jest wyżej.")
        defined.add(fn.name)


class _Parser:
    def __init__(self, source, modules=None):
        self.source = source
        self.modules = modules
        self.aliases = {}
        self.used_aliases = set()
        self.hidden = set()  # Nazwy z gałęzi if. Są zajęte, ale poza gałęzią niedostępne.
        self.no_if = None  # Powód odmowy if w miejscu, w którym teraz jest parser.
        self.called = set()  # Nazwy zapisane jako wywołanie, bez symboli takich jak +.
        self.tokens = (
            (m[0], m.start()) for m in _TOKEN.finditer(source)
            if not m[0].isspace() and not m[0].startswith(("//", "#"))
        )
        self.advance()

    def advance(self):
        self.token, self.pos = next(self.tokens, ("", len(self.source)))

    def error(self, message):
        # Samo CR też kończy wiersz, tak jak w edytorach i przy zwykłym odczycie tekstu.
        lines = re.split(r"\r\n|\r|\n", self.source[:self.pos])
        raise ValueError(f"{len(lines)}:{len(lines[-1]) + 1}  {message}")

    def accept(self, expected):
        if self.token != expected:
            return False
        self.advance()
        return True

    def expect(self, expected):
        if not self.accept(expected):
            self.error(f"Oczekiwano {expected!r}, napotkano {self.token!r}.")

    def name(self, *, defined=None, fresh=None):
        name = self.token
        if not is_identifier(name):
            self.error(f"Oczekiwano nazwy, napotkano {name!r}.")
        if defined is not None and name not in defined:
            self.error(f"Nieznana wartość {name!r}.")
        if fresh is not None and name in fresh:
            self.error(f"Powtórzona nazwa {name!r}.")
        self.advance()
        return name

    def string(self):
        if not self.token.startswith('"'):
            self.error("Oczekiwano tekstu w cudzysłowie.")
        try:
            value = json.loads(self.token)
            value.encode("utf-8")
        except ValueError:
            self.error("Błędny literał tekstowy.")
        self.advance()
        return value

    def import_modules(self):
        """Wczytaj deklaracje import. Moduł zawiera same definicje fn."""
        while self.accept("import"):
            line = self.source, self.pos
            spec = self.string()
            self.expect("as")
            pos = self.pos
            alias = self.name()
            self.check_callable(alias, pos)
            if len(self.aliases) >= MAX_IMPORTS:
                self.pos = pos
                self.error(f"Sieć może mieć do {MAX_IMPORTS} deklaracji import.")
            if alias in self.aliases:
                self.pos = pos
                self.error(f"Powtórzony alias {alias!r}.")
            if self.modules is None:
                self.error("Import działa tylko w programie wczytanym z pliku .aim.")
            try:
                functions = self.modules(spec, self.parse_module)
            except ValueError as exc:
                self.source, self.pos = line
                self.error(str(exc))
            self.aliases[alias] = {fn.name: fn for fn in functions}

    def check_callable(self, name, pos):
        """Miejsce na dodatkowe zasady nazw funkcji i aliasów, na przykład w multi."""

    def check_order(self, functions, names):
        # Symbol + oznacza zawsze działanie add, także obok funkcji o tej nazwie.
        check_order(functions, names - _operations())

    def parse_module(self, text):
        return type(self)(text).module()

    def module(self):
        functions, names = [], set()
        while self.accept("fn"):
            functions.append(self.function(names))
        if self.token or not functions:
            self.error("Moduł sieci może zawierać tylko definicje fn, co najmniej jedną.")
        # Nazwa jak relu wskazałaby operator, choć obok jest funkcja o tej samej nazwie.
        ambiguous = names & self.called & _operations()
        if ambiguous:
            raise ValueError(f"Nie wiadomo, czy {min(ambiguous)!r} to działanie sieci, czy funkcja fn "
                             "z tego modułu. Zmień nazwę funkcji.")
        self.check_order(functions, names)
        return tuple(functions)

    def imported(self, alias):
        """Po aliasie i kropce odczytaj nazwę funkcji. Zwróć nazwę w rozwiniętym programie."""
        if alias not in self.aliases:
            self.error(f"Nieznany alias importu {alias!r}.")
        if self.token not in self.aliases[alias]:
            self.error(f"Brak funkcji {self.token!r} w module {alias!r}.")
        name = self.name()
        self.used_aliases.add(alias)
        return f"{alias}.{name}"

    def check_aliases(self):
        unused = self.aliases.keys() - self.used_aliases
        if unused:
            raise ValueError(f"Nieużywany import {min(unused)!r}.")

    def asset(self, extension):
        file = self.string()
        # W obu systemach ścieżka wskazuje pojedynczy plik obok źródła.
        if (not file.endswith(extension) or file.startswith((".", " ")) or ".." in file
                or re.search(r'[<>:"/\\|?*\x00-\x1f]', file)
                or re.match(r"(?i)(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]) *\.", file)):
            self.error(f"Podaj samą nazwę pliku {extension} obok programu AIM.")
        self.expect("sha256")
        digest = self.string()
        if not re.fullmatch("[0-9a-f]{64}", digest):
            self.error("Skrót SHA-256 wymaga 64 znaków z zakresu 0–9 i a–f.")
        return file, digest

    def number(self, integer=False, positive=False, *, floating=False):
        sign = -1 if self.accept("-") else 1
        if not re.fullmatch(_NUMBER, self.token):
            self.error("Oczekiwano liczby.")
        if self.token.isdigit() and not floating:
            if len(self.token) > 19:
                self.error("Liczba poza zakresem i64.")
            value = sign * int(self.token)
            if not -(2**63) <= value < 2**63:
                self.error("Liczba poza zakresem i64.")
        else:
            value = sign * float(self.token)
            if integer or not math.isfinite(value):
                self.error("Oczekiwano liczby całkowitej." if integer else "Liczba musi być skończona.")
        if positive and value <= 0:
            self.error("Oczekiwano liczby dodatniej.")
        self.advance()
        return value

    def tensor_type(self):
        self.expect("[")
        dtype = self.token
        if dtype not in _TYPES:
            self.error(f"Nieznany typ tensora {dtype!r}.")
        self.advance()
        dims = []
        if self.accept(";"):
            while True:
                dims.append(self.number(integer=True, positive=True))
                if not self.accept(","):
                    break
        self.expect("]")
        return dtype, tuple(dims)

    def port(self, used):
        name = self.name(fresh=used)
        used.add(name)
        self.expect(":")
        return Port(name, *self.tensor_type())

    def signature(self, used):
        name = self.name(fresh=used)
        used.add(name)
        self.expect("(")
        params = set()
        inputs = [self.port(params)]
        while self.accept(","):
            inputs.append(self.port(params))
        self.expect(")")
        self.expect("->")
        return name, tuple(inputs), self.tensor_type()

    def graph(self, used):
        name, inputs, output_type = self.signature(used)
        self.expect("from")
        return Graph(name, inputs, Port("result", *output_type), *self.asset(".onnx"))

    def function(self, used):
        name, inputs, output_type = self.signature(used)
        # Wagi i wartości z net są dostępne tylko przez jawne parametry.
        self.no_if = "Warunek if działa na razie tylko w net, a nie w funkcji fn."
        (output,), steps = self.body({p.name for p in inputs}, (output_type,), function=True)
        self.no_if = None
        return Function(name, inputs, output, steps)

    def attribute(self):
        if self.token.startswith('"'):
            return self.string()
        if self.accept("["):
            values = [self.number(integer=True)]
            while self.accept(","):
                values.append(self.number(integer=True))
            self.expect("]")
            return values
        return self.number()

    def vector_values(self):
        self.expect("[")
        values = []
        if self.token == "]":
            self.error("vector_f32 wymaga niepustej listy liczb.")
        while True:
            if len(values) >= MAX_VECTOR_F32:
                self.error(f"vector_f32 przyjmuje do {MAX_VECTOR_F32} liczb.")
            # Również zapis -0 powinien zachować bit znaku.
            values.append(self.number(floating=True))
            if not self.accept(","):
                break
        self.expect("]")
        return values

    def step(self, values):
        if self.token in self.hidden:
            self.error(f"Powtórzona nazwa {self.token!r}.")
        output = self.name(fresh=values)
        self.expect("=")
        pos = self.pos
        first = self.name()
        # Wartość lub funkcja o nazwie if nie może stać tuż przed inną nazwą, więc to zawsze warunek.
        if first == "if" and is_identifier(self.token):
            return self.condition(output, values, pos)
        return self.expression(output, values, first)

    def comparison(self):
        """Znak porównania. >= to dwa sąsiednie znaki, bo podział tekstu na znaki jest wspólny."""
        first, pos = self.token, self.pos
        if first in ("<", ">", "="):
            self.advance()
            if self.token == "=" and self.pos == pos + 1:
                first += "="
                self.advance()
        if first not in COMPARE:
            self.pos = pos
            self.error("Warunek if wymaga jednego porównania >, >=, <, <= lub ==.")
        return first

    def condition(self, output, values, pos):
        if self.no_if:
            self.pos = pos
            self.error(self.no_if)

        def operand():
            if self.token == "-" or re.fullmatch(_NUMBER, self.token):
                self.error("Warunek if porównuje nazwy. Zapisz liczbę wcześniej, "
                           "np. let prog = vector_f32(values=[0.9]).")
            return self.name(defined=values)

        left, op, right = operand(), self.comparison(), operand()
        if self.token != "{":
            self.error("Warunek if to jedno porównanie dwóch nazw, a po nim gałąź w nawiasach { }.")
        self.hidden.add(output)
        self.no_if = "Warunek if wewnątrz innego if nie jest jeszcze obsługiwany."
        then = self.branch(values)
        if self.token != "else":
            self.error("Po pierwszej gałęzi if musi być else z drugą gałęzią.")
        self.advance()
        other = self.branch(values)
        self.no_if = None
        return If(output, op, (left, right), {}, then, other)

    def branch(self, values):
        """Gałąź widzi nazwy z values. Jej własne znikają po zamknięciu nawiasu."""
        self.expect("{")
        steps = []
        while self.accept("let"):
            step = self.step(values)
            steps.append(step)
            values.add(step.output)
        if self.token == "return":
            self.error("Gałąź if kończy się samym wynikiem, bez return.")
        pos = self.pos
        first = self.name()
        if self.token != "}":
            if first == "if" and is_identifier(self.token):
                self.condition("", values, pos)
            steps.append(self.expression("", values, first))
        elif not steps or first != steps[-1].output:
            self.pos = pos
            if first not in values:
                self.error(f"Nieznana wartość {first!r}.")
            if steps:
                self.error("Gałąź if musi zwrócić wynik ostatniego let albo jedno działanie.")
            # ONNX nie pozwala zwrócić nazwy spoza gałęzi bez działania.
            steps.append(Step("", "identity", (first,), {}))
        local = {s.output for s in steps} - {""}
        values -= local
        self.hidden |= local
        self.expect("}")
        return tuple(steps)

    def expression(self, output, values, first=None):
        first = self.name() if first is None else first
        if self.accept("."):
            first = self.imported(first)
            if self.token != "(":
                self.error("Funkcja z importu wymaga wywołania z argumentami.")
        if not self.accept("("):
            if values is None:
                self.error("Waga wymaga wywołania funkcji odtwarzającej.")
            if first not in values:
                self.error(f"Nieznana wartość {first!r}.")
            if self.token not in _BINARY:
                self.error("Oczekiwano wywołania albo operatora @, +, -, * lub /.")
            op = _BINARY[self.token]
            self.advance()
            return Step(output, op, (first, self.name(defined=values)), {})
        self.called.add(first)
        args, attrs = [], {}
        while True:
            name = self.name()
            if self.accept("="):
                if name in attrs:
                    self.error(f"Powtórzony atrybut {name!r}.")
                if first == "vector_f32" and name == "values":
                    attrs[name] = self.vector_values()
                else:
                    attrs[name] = self.attribute()
            elif attrs:
                self.error("Podaj wszystkie argumenty przed atrybutami.")
            elif values is not None and name not in values:
                self.error(f"Nieznana wartość {name!r}.")
            else:
                args.append(name)
            if not self.accept(","):
                break
        self.expect(")")
        return Step(output, first, tuple(args), attrs)

    def output_types(self):
        """Typ jedynego wyjścia albo typy co najmniej dwóch wyjść w nawiasach."""
        pos = self.pos
        if not self.accept("("):
            return self.tensor_type(),
        types = []
        if self.token != ")":
            types.append(self.tensor_type())
            while self.accept(","):
                if len(types) >= MAX_OUTPUTS:
                    self.error(f"Sieć może mieć najwyżej {MAX_OUTPUTS} wyjść.")
                types.append(self.tensor_type())
        self.expect(")")
        if len(types) < 2:
            self.pos = pos
            self.error(f"Jedno wyjście zapisz bez nawiasów: -> {_type(Port('', *types[0]))}." if types else
                       "Sieć musi mieć co najmniej jedno wyjście, np. -> [f32; 1, 4].")
        return tuple(types)

    def returned(self, values, count):
        """Nazwy po return: jedna bez nawiasów albo tyle w nawiasach, ile typów ma nagłówek."""
        pos, names = self.pos, []
        if not self.accept("("):
            names.append(self.name(defined=values))
        elif not self.accept(")"):
            while True:
                if len(names) >= MAX_OUTPUTS:
                    self.error(f"Sieć może mieć najwyżej {MAX_OUTPUTS} wyjść.")
                if self.token in names:
                    self.error(f"Wynik {self.token!r} stoi w return dwa razy. Każde wyjście wymaga osobnego działania.")
                names.append(self.name(defined=values))
                if not self.accept(","):
                    break
            self.expect(")")
            if len(names) == count == 1:
                self.pos = pos
                self.error(f"Jedno wyjście zapisz bez nawiasów: return {names[0]}.")
        if len(names) != count:
            self.pos = pos
            self.error(f"Nagłówek net podaje typy {count} wyjść, a return ma nazw: {len(names)}. Zapisz w return "
                       "po jednej nazwie na każdy typ, np. return (a, b)." if count > 1 else
                       f"Nagłówek net podaje typ jednego wyjścia, a return ma nazw: {len(names)}. Zapisz typy "
                       "wszystkich wyjść w nawiasach, np. -> ([f32; 1, 4], [f32; 1, 2]).")
        return names

    def body(self, values, types, *, function=False):
        self.expect("{")
        steps = []
        while self.accept("let"):
            step = self.step(values)
            steps.append(step)
            values.add(step.output)
        self.expect("return")
        if function and (not steps or self.token != steps[-1].output):
            self.error("Funkcja fn musi zwrócić wynik ostatniego let.")
        names = [self.name(defined=values)] if function else self.returned(values, len(types))
        self.expect("}")
        return tuple(Port(name, *kind) for name, kind in zip(names, types, strict=True)), tuple(steps)

    def parse(self):
        if self.token == "fn":
            self.error("To jest moduł sieci. Podaj program, który go importuje.")
        self.expect("opset")
        opset = self.number(integer=True, positive=True)
        self.expect("ir")
        ir = self.number(integer=True, positive=True)
        file = digest = None
        values, callables = set(), set()
        self.import_modules()
        weights, graphs, functions, recipes = [], [], [], []
        if self.accept("weights"):
            file, digest = self.asset(".safetensors")
            self.expect("weight")
            while True:
                weight = self.port(values)
                weights.append(weight)
                if self.accept("="):
                    # Argumenty po prawej to klucze pliku, poza zakresem net.
                    recipes.append(self.expression(weight.name, None))
                if not self.accept("weight"):
                    break
        while self.accept("graph"):
            graphs.append(self.graph(callables))
        # W starszych programach fn pozostaje dozwoloną nazwą wartości.
        while self.accept("fn"):
            functions.append(self.function(callables))
        self.expect("net")
        name = self.name(fresh=callables)
        self.expect("(")
        data = self.port(values)
        self.expect(")")
        self.expect("->")
        outputs, steps = self.body(values, self.output_types())
        if self.token:
            self.error("Nadmiarowy tekst po definicji net.")
        self.check_aliases()
        net = Net(name, data, outputs, opset, ir, file, digest,
                  tuple(weights), tuple(graphs), steps, tuple(functions), tuple(recipes))
        return self.inline_imports(net, callables | {name}) if self.aliases else net

    def inline_imports(self, net, occupied):
        """Dołącz użyte funkcje z modułów. Wynik jest samodzielnym programem bez import."""
        for step in net.recipes:
            if "." in step.op:
                raise ValueError(f"Funkcję {step.op!r} z importu można wywołać tylko w net i w fn.")
        used = {s.op for part in (net, *net.functions) for s in all_steps(part.steps)}
        selected = []
        for alias, module in self.aliases.items():
            # Jeden napis na funkcję, bo alias może być długi, a wywołań wiele.
            local = {name: f"{alias}.{name}" for name in module.keys() - _operations()}
            needed = []
            # Funkcje wołane w module są wyżej, więc jedno przejście od końca znajdzie wszystkie.
            for fn in reversed(module.values()):
                if f"{alias}.{fn.name}" in used:
                    steps = tuple(replace(s, op=local[s.op]) if s.op in local else s for s in fn.steps)
                    used.update(s.op for s in steps)
                    needed.append((f"{alias}.{fn.name}", replace(fn, steps=steps)))
            selected += reversed(needed)
        # Nowa nazwa nie może trafić na przypadkowe wywołanie zapisane w net lub w którejś funkcji.
        occupied = occupied | used
        names = {}
        for key, _ in selected:
            name = key.replace(".", "__")
            while name in occupied:
                name += "_"
            occupied.add(name)
            names[key] = name

        def renamed(part, **changes):
            return replace(part, steps=_renamed(part.steps, names), **changes)

        functions = [renamed(fn, name=names[key]) for key, fn in selected]
        return renamed(net, functions=(*functions, *map(renamed, net.functions)))


def parse_net(text: str, modules=None) -> Net:
    """Wczytaj jeden program net. Sprawdzanie operatorów i kształtów należy do kompilatora.

    modules(ścieżka, parse) zwraca funkcje z importowanego pliku. Bez niego import jest błędem.
    """
    return _Parser(text.removeprefix("\ufeff"), modules).parse()


def _type(port):
    dims = "; " + ", ".join(map(str, port.shape)) if port.shape else ""
    return f"[{port.dtype}{dims}]"


def _port(port):
    return f"{port.name}: {_type(port)}"


def _expression(step):
    if step.op in _SYMBOL and len(step.args) == 2 and not step.attrs:
        return f"{step.args[0]} {_SYMBOL[step.op]} {step.args[1]}"
    attrs = [
        f"{key}={json.dumps(value, allow_nan=False)}" for key, value in sorted(step.attrs.items())
    ]
    return f"{step.op}({', '.join([*step.args, *attrs])})"


def _let(step, indent="    "):
    """Wiersze jednego let. Warunek ze zwykłymi gałęziami mieści się w jednym wierszu."""
    if not isinstance(step, If):
        return [f"{indent}let {step.output} = {_expression(step)}"]

    def result(branch):
        *before, s = branch
        if s.output:
            return s.output
        # Sama nazwa po własnych let gałęzi oznacza ostatni z nich, a nie osobne identity.
        short = not before and s.op == "identity" and len(s.args) == 1 and not s.attrs
        return s.args[0] if short else _expression(s)

    head = f"{indent}let {step.output} = if {step.args[0]} {step.op} {step.args[1]} {{"
    if all(len(branch) == 1 and not branch[0].output for branch in (step.then, step.other)):
        return [f"{head} {result(step.then)} }} else {{ {result(step.other)} }}"]
    lines = [head]
    for branch, end in ((step.then, "} else {"), (step.other, "}")):
        for s in branch:
            if s.output:
                lines += _let(s, indent + "    ")
        lines += [f"{indent}    {result(branch)}", indent + end]
    return lines


def format_net(net: Net) -> str:
    """Zapisz w standardowej postaci. Nazwy i kolejność obliczeń pozostają bez zmian."""
    lines = [f"opset {net.opset} ir {net.ir_version}"]
    if net.weights_file is not None:
        filename = json.dumps(net.weights_file, ensure_ascii=False)
        lines += ["", f'weights {filename} sha256 "{net.weights_sha256}"']
        rules = {s.output: s for s in net.recipes}
        for port in net.weights:
            rule = rules.get(port.name)
            lines.append(f"weight {_port(port)}" + (f" = {_expression(rule)}" if rule else ""))
    for graph in net.graphs:
        inputs = ", ".join(_port(port) for port in graph.inputs)
        lines += ["", f"graph {graph.name}({inputs}) -> {_type(graph.output)} "
                      f'from {json.dumps(graph.file, ensure_ascii=False)} sha256 "{graph.sha256}"']

    def listed(items):
        return items[0] if len(items) == 1 else f"({', '.join(items)})"

    def body(prefix, inputs, outputs, steps):
        params = ", ".join(_port(p) for p in inputs)
        lines.extend(["", f"{prefix}({params}) -> {listed([_type(p) for p in outputs])} {{"])
        for step in steps:
            lines.extend(_let(step))
        lines.extend([f"    return {listed([p.name for p in outputs])}", "}"])

    for fn in net.functions:
        body(f"fn {fn.name}", fn.inputs, (fn.output,), fn.steps)
    body(f"net {net.name}", (net.input,), net.outputs, net.steps)
    return "\n".join(lines) + "\n"
