"""Kompilator AIM Language. Tylko ta część systemu zna składnię i instrukcje."""

import json
import re

import numpy as np

from integers import BYTE, Integers, Value, bounds
from network import CompileError, MAX_WIDTH, Op, Test, weights


TOKEN = re.compile(
    r'\s+|#[^\n]*|"(?:[^"\\\n]|\\[^\n])*"|==|!=|<=|>=|[a-zA-Z_]\w*|[0-9]+|.'
)
KEYWORDS = {"let", "true", "false", "if", "else", "for", "in", "input", "print"}
COMPARISONS = {"==", "!=", "<", ">", "<=", ">="}


class Parser:
    def __init__(self, source):
        self.source = source
        self.tokens = (
            (m.group(), m.start()) for m in TOKEN.finditer(source)
            if not m.group().isspace() and not m.group().startswith("#")
        )
        self.flags = {}
        self.numbers = {}
        self.initial = []
        self.byte = None
        self.used_input = False
        self.ops = []
        self.math = Integers(self.ops, self.initial)
        self.next_token = next(self.tokens, ("", len(self.source)))
        self.advance()

    def advance(self):
        self.token, self.pos = self.next_token
        self.next_token = next(self.tokens, ("", len(self.source)))

    def error(self, message, pos=None):
        if pos is None:
            pos = self.pos
        line = self.source.count("\n", 0, pos) + 1
        col = pos - self.source.rfind("\n", 0, pos)
        raise CompileError(f"{line}:{col}  {message}")

    def accept(self, expected):
        if self.token != expected:
            return False
        self.advance()
        return True

    def expect(self, expected):
        if not self.accept(expected):
            self.error(f"Oczekiwano {expected!r}, znaleziono {self.token!r}.")

    def new_name(self):
        name = self.token
        if (not name.isidentifier() or name in KEYWORDS or name in self.flags
                or name in self.numbers):
            self.error(f"Niepoprawna lub zajęta nazwa {name!r}.")
        self.advance()
        return name

    def literal(self):
        if not self.token.startswith('"'):
            self.error('Oczekiwano tekstu w podwójnych cudzysłowach.')
        try:
            value = json.loads(self.token).encode("utf-8")
        except ValueError:
            self.error("Niepoprawny literał tekstowy.")
        return value

    def check_size(self):
        if len(self.ops) + len(self.initial) >= MAX_WIDTH:
            self.error("Program przekracza rozmiar modelu.")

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

    def atom(self, depth):
        if depth > 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia wyrażenia.")
        if self.accept("("):
            value = self.expression(depth + 1)
            self.expect(")")
            return value
        if self.token in self.numbers:
            value = self.numbers[self.token]
            self.advance()
            return value
        if self.byte and self.accept(self.byte):
            return BYTE
        negative = self.accept("-")
        if self.token.isdecimal():
            digits = self.token.lstrip("0") or "0"
            if len(digits) > 20 or int(digits) >= 1 << 64:
                self.error("Literał liczbowy przekracza 64 bity.")
            value = int(digits)
            self.advance()
            return Value.literal(-value if negative else value)
        if negative:
            return self.math.calculate(Value.literal(0), "-", self.atom(depth + 1))
        self.error("Oczekiwano liczby całkowitej, zmiennej liczbowej lub nawiasu.")

    def expression(self, depth=0):
        left = self.atom(depth)
        while self.token in ("+", "-"):
            operator = self.token
            self.advance()
            left = self.math.calculate(left, operator, self.atom(depth))
            self.check_size()
        return left

    def comparison(self, left, invert=False):
        if self.token not in COMPARISONS:
            self.error("Warunek wymaga porównania, np. x > 0.")
        operator = self.token
        self.advance()
        start = self.pos
        if left is BYTE and self.token.startswith('"'):
            data = self.literal()
            if len(data) != 1:
                self.error("Porównanie wymaga dokładnie jednego bajtu UTF-8.")
            right = Value.literal(data[0])
            self.advance()
        else:
            right = self.expression()
        if (left is BYTE and operator in ("==", "!=")
                and all(b.kind == "true" for b in right.bits)):
            if not 0 <= right.low <= 255:
                self.error("Wartość bajtu musi należeć do zakresu 0–255.", start)
            return Test("byte", right.low, invert != (operator == "!="))
        test = self.math.compare(left, operator, right)
        return Test(test.kind, test.value, test.invert != invert)

    def test(self):
        invert = self.accept("!")
        if self.accept("true"):
            return Test("true", invert=invert)
        if self.accept("false"):
            return Test("true", invert=not invert)
        if self.token in self.flags:
            flag = self.flags[self.token]
            self.advance()
            return Test("flag", flag, invert)
        return self.comparison(self.expression(), invert)

    def declare_flag(self, name, test):
        self.flags[name] = len(self.initial)
        self.initial.append(test.kind == "true" and not test.invert)
        if test.kind != "true":
            self.ops.append(Op("set", self.flags[name], test))

    def assign(self, name, first=False):
        target = self.declared_type() if first and self.accept(":") else None
        self.expect("=")
        start = self.pos
        # Nazwa wrap była dozwolona jako identyfikator już w AIM 0.1.
        wrap = self.token == "wrap" and self.next_token[0] == "("
        boolean = self.token in ("true", "false", "!") or self.token in self.flags
        if first and (target == "bool" or (target is None and boolean and not wrap)):
            self.declare_flag(name, self.test())
            return

        if wrap:
            if first and target is None:
                self.error("wrap wymaga jawnego typu zmiennej docelowej.")
            self.advance()
            self.expect("(")
        value = self.expression()
        if wrap:
            self.expect(")")
        if first and target is None and self.token in COMPARISONS:
            self.declare_flag(name, self.comparison(value))
            return
        if first:
            if target is None:
                target = bounds(len(value.bits), value.low < 0)
            self.numbers[name] = self.math.register(*target)
        variable = self.numbers[name]
        if not wrap and (value.low < variable.low or value.high > variable.high):
            self.error(f"Zakres {value.low}…{value.high} nie mieści się w "
                       f"{variable.low}…{variable.high}. Użyj szerszego typu lub wrap(...).",
                       start)
        self.math.store(variable, value, first=first)

    def block(self, depth):
        if depth > 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia.")
        if depth:
            self.expect("{")
        while self.token and self.token != "}":
            if self.accept("let"):
                if depth:
                    self.error("Zmienne deklaruj na najwyższym poziomie.")
                self.assign(self.new_name(), first=True)
            elif self.accept("print"):
                if self.token.startswith('"'):
                    data = self.literal()
                    if len(data) + len(self.ops) > MAX_WIDTH:
                        self.error("Tekst przekracza rozmiar modelu.")
                    self.ops.extend(Op("emit", b) for b in data)
                    self.advance()
                else:
                    value = self.expression()
                    if value is BYTE:
                        self.ops.append(Op("copy"))
                    else:
                        self.math.decimal(value)
            elif self.accept("for"):
                if depth or self.used_input:
                    self.error("Dozwolona jest jedna pętla po wejściu na najwyższym poziomie.")
                self.used_input = True
                self.byte = self.new_name()
                self.expect("in")
                self.expect("input")
                start = len(self.ops)
                loop = Op("branch", test=Test("eof", invert=True))
                self.ops.append(loop)
                self.block(depth + 1)
                self.ops.append(Op("advance", start))
                loop.arg = len(self.ops)
                self.byte = None
            elif self.accept("if"):
                branch = Op("branch", test=self.test())
                self.ops.append(branch)
                self.block(depth + 1)
                if self.accept("else"):
                    jump = Op("jump")
                    self.ops.append(jump)
                    branch.arg = len(self.ops)
                    self.block(depth + 1)
                    jump.arg = len(self.ops)
                else:
                    branch.arg = len(self.ops)
            elif self.token in self.flags:
                flag = self.flags[self.token]
                self.advance()
                self.expect("=")
                self.ops.append(Op("set", flag, self.test()))
            elif self.token in self.numbers:
                name = self.token
                self.advance()
                self.assign(name)
            else:
                self.error(f"Nieznana instrukcja lub zmienna {self.token!r}.")
            self.accept(";")
            self.check_size()
        if depth:
            self.expect("}")
        elif self.token:
            self.error("Nadmiarowy nawias zamykający.")


def compile_source(source: str) -> dict[str, np.ndarray]:
    parser = Parser(source)
    parser.block(0)
    parser.ops.append(Op("halt"))
    return weights(parser.ops, parser.initial)
