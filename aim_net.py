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
class Function:
    name: str
    inputs: tuple[Port, ...]
    output: Port
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class Net:
    name: str
    input: Port
    output: Port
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
_TYPES = {"f32", "f64", "f16", "i64", "i32", "i16", "i8", "u8", "u16", "u32", "u64", "bool"}
_RESERVED = {"opset", "ir", "weights", "weight", "sha256", "graph", "from", "net", "let", "return"}
_BINARY = {"@": "matmul", "+": "add", "-": "sub", "*": "mul", "/": "div"}
_SYMBOL = {value: key for key, value in _BINARY.items()}
_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_NUMBER = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
_TOKEN = re.compile(
    r'\s+|//[^\r\n]*|#[^\r\n]*|"(?:[^"\\\n]|\\[^\n])*"|->|' + _NAME + "|" + _NUMBER + "|."
)


def is_identifier(name: str) -> bool:
    return name not in _RESERVED and re.fullmatch(_NAME, name) is not None


class _Parser:
    def __init__(self, source, modules=None):
        self.source = source
        self.modules = modules
        self.aliases = {}
        self.used_aliases = set()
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

    def parse_module(self, text):
        return type(self)(text).module()

    def module(self):
        functions, names = [], set()
        while self.accept("fn"):
            functions.append(self.function(names))
        if self.token or not functions:
            self.error("Moduł sieci może zawierać tylko definicje fn, co najmniej jedną.")
        # Nazwa jak relu wskazałaby operator, choć obok jest funkcja o tej samej nazwie.
        nested = names & self.called
        if nested:
            raise ValueError(f"Funkcja fn nie może wywoływać funkcji {min(nested)!r} z tego samego modułu.")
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
        output, steps = self.body({p.name for p in inputs}, output_type, function=True)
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
        output = self.name(fresh=values)
        self.expect("=")
        return self.expression(output, values)

    def expression(self, output, values):
        first = self.name()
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

    def body(self, values, output_type, *, function=False):
        self.expect("{")
        steps = []
        while self.accept("let"):
            step = self.step(values)
            steps.append(step)
            values.add(step.output)
        self.expect("return")
        if function and (not steps or self.token != steps[-1].output):
            self.error("Funkcja fn musi zwrócić wynik ostatniego let.")
        output = Port(self.name(defined=values), *output_type)
        self.expect("}")
        return output, tuple(steps)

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
        output, steps = self.body(values, self.tensor_type())
        if self.token:
            self.error("Nadmiarowy tekst po definicji net.")
        self.check_aliases()
        net = Net(name, data, output, opset, ir, file, digest,
                  tuple(weights), tuple(graphs), steps, tuple(functions), tuple(recipes))
        return self.inline_imports(net, callables | {name}) if self.aliases else net

    def inline_imports(self, net, occupied):
        """Dołącz użyte funkcje z modułów. Wynik jest samodzielnym programem bez import."""
        for step in (*net.recipes, *(s for fn in net.functions for s in fn.steps)):
            if "." in step.op:
                raise ValueError(f"Funkcję {step.op!r} z importu można wywołać tylko w net.")
        used = {step.op for step in net.steps}
        names, functions = {}, []
        for alias, module in self.aliases.items():
            for fn in module.values():
                key = f"{alias}.{fn.name}"
                if key in used:
                    name = f"{alias}__{fn.name}"
                    while name in occupied:
                        name += "_"
                    occupied.add(name)
                    names[key] = name
                    functions.append(replace(fn, name=name))
        steps = tuple(replace(s, op=names[s.op]) if s.op in names else s for s in net.steps)
        return replace(net, steps=steps, functions=(*functions, *net.functions))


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

    def body(prefix, inputs, output, steps):
        params = ", ".join(_port(p) for p in inputs)
        lines.extend(["", f"{prefix}({params}) -> {_type(output)} {{"])
        lines.extend(f"    let {step.output} = {_expression(step)}" for step in steps)
        lines.extend([f"    return {output.name}", "}"])

    for fn in net.functions:
        body(f"fn {fn.name}", fn.inputs, fn.output, fn.steps)
    body(f"net {net.name}", (net.input,), net.output, net.steps)
    return "\n".join(lines) + "\n"
