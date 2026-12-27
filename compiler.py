"""Kompilator AIM Language. Tylko ta część systemu zna składnię i instrukcje."""

import json
import re
from dataclasses import dataclass

import numpy as np


class CompileError(ValueError):
    pass


@dataclass(frozen=True)
class Test:
    kind: str
    value: int = 0
    invert: bool = False


@dataclass
class Op:
    kind: str
    arg: int = 0  # bajt, numer flagi lub adres skoku
    test: Test | None = None


TOKEN = re.compile(
    r'\s+|#[^\n]*|"(?:[^"\\\n]|\\[^\n])*"|==|!=|[a-zA-Z_]\w*|[0-9]+|.'
)
KEYWORDS = {"let", "true", "false", "if", "else", "for", "in", "input", "print"}
MAX_WIDTH = 2048  # ogranicza rozmiar gęstych macierzy


class Parser:
    def __init__(self, source):
        self.source = source
        self.tokens = (
            (m.group(), m.start()) for m in TOKEN.finditer(source)
            if not m.group().isspace() and not m.group().startswith("#")
        )
        self.flags = {}
        self.initial = []
        self.byte = None
        self.used_input = False
        self.ops = []
        self.advance()

    def advance(self):
        self.token, self.pos = next(self.tokens, ("", len(self.source)))

    def error(self, message):
        line = self.source.count("\n", 0, self.pos) + 1
        col = self.pos - self.source.rfind("\n", 0, self.pos)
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
        if not name.isidentifier() or name in KEYWORDS or name in self.flags:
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
        if self.byte and self.accept(self.byte):
            if self.accept("!="):
                invert = not invert
            else:
                self.expect("==")
            if self.token.isdecimal():
                if len(self.token) > 3 or int(self.token) > 255:
                    self.error("Wartość bajtu musi należeć do zakresu 0–255.")
                value = int(self.token)
            else:
                data = self.literal()
                if len(data) != 1:
                    self.error("Porównanie wymaga dokładnie jednego bajtu UTF-8.")
                value = data[0]
            self.advance()
            return Test("byte", value, invert)
        self.error("Oczekiwano flagi, wartości logicznej lub porównania bajtu.")

    def block(self, depth):
        if depth > 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia.")
        if depth:
            self.expect("{")
        while self.token and self.token != "}":
            if self.accept("let"):
                if depth:
                    self.error("Flagi deklaruj na najwyższym poziomie.")
                name = self.new_name()
                self.expect("=")
                if self.token not in ("true", "false"):
                    self.error("Początkowa wartość flagi to true lub false.")
                self.flags[name] = len(self.initial)
                self.initial.append(self.token == "true")
                self.advance()
            elif self.accept("print"):
                if self.byte and self.accept(self.byte):
                    self.ops.append(Op("copy"))
                else:
                    data = self.literal()
                    if len(data) + len(self.ops) > MAX_WIDTH:
                        self.error("Tekst przekracza rozmiar modelu.")
                    self.ops.extend(Op("emit", b) for b in data)
                    self.advance()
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
            else:
                self.error(f"Nieznana instrukcja lub flaga {self.token!r}.")
            self.accept(";")
            if len(self.ops) + len(self.flags) >= MAX_WIDTH:
                self.error("Program przekracza rozmiar modelu.")
        if depth:
            self.expect("}")
        elif self.token:
            self.error("Nadmiarowy nawias zamykający.")


def _weights(ops, initial):
    # h = [jedna aktywna pozycja w programie, flagi logiczne].
    n = len(ops)
    H = n + len(initial)
    gates = []
    connections = []

    def gate(pc, test):
        # ReLU(pc + liczba dopasowanych bitów - liczba wymaganych bitów).
        if test.kind == "true":
            return pc
        if test.kind == "byte":
            bits = [(H + i, (test.value >> i) & 1) for i in range(8)]
        elif test.kind == "flag":
            bits = [(n + test.value, 1)]
        elif test.kind == "eof":
            bits = [(H + 8, 1)]
        elif test.kind == "bit":
            bits = [(H + test.value, 1)]
        else:
            raise AssertionError(test.kind)
        gates.append((pc, bits))
        return H + len(gates) - 1

    def connect(unit, output, weight=1):
        connections.append((unit, output, weight))

    # Pierwsze H neuronów przenosi stan przez ReLU. Flagi domyślnie się zachowują.
    for flag in range(n, H):
        connect(flag, flag)
    for pc, op in enumerate(ops):
        if op.kind == "halt":
            connect(pc, H + 10)
        elif op.kind == "branch":
            yes, no = pc + 1, op.arg
            if op.test.invert:
                yes, no = no, yes
            match = gate(pc, op.test)
            connect(pc, no)
            connect(match, no, -1)
            connect(match, yes)
        elif op.kind in ("jump", "advance"):
            connect(pc, op.arg)
            if op.kind == "advance":
                connect(pc, H + 9)
        else:
            connect(pc, pc + 1)
            if op.kind == "set":
                target = n + op.arg
                # Usuń starą wartość tylko w aktywnym kroku i dodaj wynik testu.
                connect(gate(pc, Test("flag", op.arg)), target, -1)
                if op.test.invert:
                    connect(pc, target)
                connect(gate(pc, op.test), target, -1 if op.test.invert else 1)
            elif op.kind in ("emit", "copy"):
                connect(pc, H + 8)
                for i in range(8):
                    if op.kind == "copy":
                        connect(gate(pc, Test("bit", i)), H + i)
                    elif op.arg & (1 << i):
                        connect(pc, H + i)
            else:
                raise AssertionError(op.kind)

    R = H + len(gates)
    if R > MAX_WIDTH:
        raise CompileError(f"Warstwa wymaga {R} neuronów, limit wynosi {MAX_WIDTH}.")
    h0 = np.zeros(H, dtype=np.float32)
    h0[0] = 1
    h0[n:] = initial
    W = np.zeros((H + 9, R), dtype=np.float32)
    np.fill_diagonal(W[:H], 1)
    b = np.zeros(R, dtype=np.float32)
    for neuron, (pc, bits) in enumerate(gates, H):
        W[pc, neuron] = 1
        for index, required in bits:
            W[index, neuron] = 1 if required else -1
            b[neuron] -= required
    V = np.zeros((R, H + 11), dtype=np.float32)
    for neuron, output, weight in connections:
        V[neuron, output] += weight
    return {"h0": h0, "W": W, "b": b, "V": V}


def compile_source(source: str) -> dict[str, np.ndarray]:
    parser = Parser(source)
    parser.block(0)
    parser.ops.append(Op("halt"))
    return _weights(parser.ops, parser.initial)
