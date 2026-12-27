"""Kompilator AIM Language. Tylko ta część systemu zna składnię i instrukcje."""

import json

import numpy as np

from integers import BYTE, Integers, Value, bounds
from network import CompileError, MAX_WIDTH, Op, Test, weights
from syntax import Tokens, split_program


COMPARISONS = {"==", "!=", "<", ">", "<=", ">="}


class Program:
    def __init__(self, source):
        self.source = source
        self.functions, self.script = split_program(source)
        self.checked = set()


class Parser(Tokens):
    def __init__(self, program, function=None, caller=None, depth=0):
        super().__init__(program.source, function.body if function else program.script)
        self.program = program
        self.function = function
        self.chain = caller.chain if caller else ()
        # Zliczaj również nawiasy i bloki oczekujące na wynik funkcji.
        self.nesting = caller.nesting + depth + 1 if caller else 0
        if function:
            self.chain += (function.name,)
        # Wywołania współdzielą kod modelu, lecz mają własne zmienne i skoki powrotne.
        self.math = caller.math if caller else Integers([], [])
        self.initial = self.math.initial
        self.ops = self.math.ops
        self.flags = {}
        self.numbers = {}
        self.byte = None
        self.used_input = False
        self.returns = []
        self.result = None

    def new_name(self):
        if self.token in self.flags or self.token in self.numbers:
            self.error(f"Zajęta nazwa {self.token!r}.")
        return self.identifier()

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

    def is_call(self):
        return self.token.isidentifier() and self.next_token[0] == "("

    def bool_call(self):
        fn = self.program.functions.get(self.token)
        return self.is_call() and fn is not None and fn.result == "bool"

    def check_range(self, value, target, pos, label="Zakres"):
        low, high = target
        if value.low < low or value.high > high:
            self.error(f"{label} {value.low}…{value.high} nie mieści się w "
                       f"{low}…{high}. Użyj szerszego typu lub wrap(...).", pos)

    def call(self, kind, depth=0):
        if depth > 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia wyrażenia.")
        name, start = self.token, self.pos
        fn = self.program.functions.get(name)
        if fn is None:
            self.error(f"Nieznana funkcja {name!r}.")
        if name == "main":
            self.error("Procedura main jest uruchamiana automatycznie.")
        if name in self.chain:
            self.error("Rekurencja jest niedozwolona. " + " → ".join((*self.chain, name)))
        if self.nesting + depth >= 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia wywołań i wyrażeń.")
        if kind == "statement" and fn.result is not None:
            self.error(f"Użyj wyniku funkcji {name!r} w wyrażeniu.")
        if kind != "statement" and fn.result is None:
            self.error(f"Procedura {name!r} nie zwraca wartości.")
        if kind == "number" and fn.result == "bool":
            self.error(f"Funkcja {name!r} zwraca bool. Oczekiwano liczby.")
        self.advance()
        self.expect("(")
        values = []
        for i, (parameter, target) in enumerate(fn.params):
            if (i and not self.accept(",")) or self.token in ("", ")", ","):
                self.error(f"Brak argumentu {parameter!r} w wywołaniu {name!r}.", start)
            pos = self.pos
            if target == "bool":
                value = self.test(depth + 1)
            else:
                value = self.expression(depth + 1)
                self.check_range(value, target, pos, f"Argument {parameter!r} o zakresie")
            values.append(value)
        if not self.accept(")"):
            self.error(f"Funkcja {name!r} oczekuje {len(fn.params)} argumentów i nawiasu ')'.")
        return Parser(self.program, fn, self, depth).expand(values)

    def expand(self, values):
        fn = self.function
        self.program.checked.add(fn.name)
        start = len(self.ops)
        for (name, target), value in zip(fn.params, values, strict=True):
            if target == "bool":
                self.declare_flag(name, value)
            else:
                self.numbers[name] = self.math.register(*target)
                self.math.store(self.numbers[name], value)
            self.check_size()
        if fn.result == "bool":
            self.result = Test("flag", self.math.allocate(1)[0])
        elif fn.result is not None:
            self.result = self.math.register(*fn.result)
        always_returns = self.block(0)
        if fn.result is not None and not always_returns:
            self.error(f"Funkcja {fn.name!r} wymaga return na każdej ścieżce.", fn.position)
        # Nawet puste procedury wliczamy do limitu rozwinięcia programu.
        if len(self.ops) == start:
            self.ops.append(Op("jump", start + 1))
        for jump in self.returns:
            jump.arg = len(self.ops)
        self.check_size()
        return self.result

    def return_statement(self):
        if not self.function:
            self.error("Instrukcja return wymaga funkcji.")
        self.expect("return")
        if self.result is None:
            if self.token not in (";", "}", ""):
                self.error("Procedura nie może zwrócić wartości.")
        elif self.function.result == "bool":
            self.ops.append(Op("set", self.result.value, self.test()))
        else:
            start = self.pos
            value, wrap = self.numeric_rhs()
            if not wrap:
                self.check_range(value, self.function.result, start, "Wynik o zakresie")
            self.math.store(self.result, value)
        jump = Op("jump")
        self.ops.append(jump)
        self.returns.append(jump)

    def atom(self, depth):
        if depth > 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia wyrażenia.")
        if self.accept("("):
            value = self.expression(depth + 1)
            self.expect(")")
            return value
        if self.is_call():
            return self.call("number", depth)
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

    def comparison(self, left, invert=False, depth=0):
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
            right = self.expression(depth)
        if (left is BYTE and operator in ("==", "!=")
                and all(b.kind == "true" for b in right.bits)):
            if not 0 <= right.low <= 255:
                self.error("Wartość bajtu musi należeć do zakresu 0–255.", start)
            return Test("byte", right.low, invert != (operator == "!="))
        test = self.math.compare(left, operator, right)
        return Test(test.kind, test.value, test.invert != invert)

    def test(self, depth=0):
        invert = self.accept("!")
        if self.accept("true"):
            return Test("true", invert=invert)
        if self.accept("false"):
            return Test("true", invert=not invert)
        if self.bool_call():
            result = self.call("bool", depth)
            return Test("flag", result.value, invert)
        if self.token in self.flags and not self.is_call():
            flag = self.flags[self.token]
            self.advance()
            return Test("flag", flag, invert)
        return self.comparison(self.expression(depth), invert, depth)

    def declare_flag(self, name, test):
        self.flags[name] = len(self.initial)
        constant = not self.function and test.kind == "true"
        self.initial.append(constant and not test.invert)
        if not constant:
            self.ops.append(Op("set", self.flags[name], test))

    def numeric_rhs(self):
        wrap = self.token == "wrap" and self.next_token[0] == "("
        if wrap:
            self.advance()
            self.expect("(")
        value = self.expression()
        if wrap:
            self.expect(")")
        return value, wrap

    def assign(self, name, first=False):
        target = self.declared_type() if first and self.accept(":") else None
        self.expect("=")
        start = self.pos
        boolean = (self.token in ("true", "false", "!") or self.bool_call()
                   or (self.token in self.flags and not self.is_call()))
        if first and (target == "bool" or (target is None and boolean)):
            self.declare_flag(name, self.test())
            return

        value, wrap = self.numeric_rhs()
        if wrap and first and target is None:
            self.error("wrap wymaga jawnego typu zmiennej docelowej.", start)
        if first and target is None and self.token in COMPARISONS:
            self.declare_flag(name, self.comparison(value))
            return
        if first:
            if target is None:
                target = bounds(len(value.bits), value.low < 0)
            self.numbers[name] = self.math.register(*target)
        variable = self.numbers[name]
        if not wrap:
            self.check_range(value, (variable.low, variable.high), start)
        self.math.store(variable, value, first=first and not self.function)

    def block(self, depth):
        if depth:
            self.nesting += 1
            if self.nesting > 64:
                self.error("Przekroczono 64 poziomy zagnieżdżenia.")
            self.expect("{")
        always_returns = False
        while self.token and self.token != "}":
            if self.accept("<fn>"):
                continue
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
                if self.function and self.function.name != "main":
                    self.error("Pętlę po wejściu umieść w programie głównym lub w main.")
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
                then_returns = self.block(depth + 1)
                if self.accept("else"):
                    jump = Op("jump")
                    self.ops.append(jump)
                    branch.arg = len(self.ops)
                    else_returns = self.block(depth + 1)
                    always_returns |= then_returns and else_returns
                    jump.arg = len(self.ops)
                else:
                    branch.arg = len(self.ops)
            elif self.token == "return" and self.next_token[0] != "=":
                self.return_statement()
                always_returns = True
            elif self.is_call():
                self.call("statement")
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
            self.nesting -= 1
        elif self.token:
            self.error("Nadmiarowy nawias zamykający.")
        return always_returns


def compile_source(source: str) -> dict[str, np.ndarray]:
    program = Program(source)
    main = program.functions.get("main")
    parser = Parser(program, main)
    if main:
        parser.expand([])
    else:
        parser.block(0)
    # Sprawdź również nieużywane definicje, bez dodawania ich wag do modelu.
    for fn in program.functions.values():
        if fn.name not in program.checked:
            dummy = [Test("true") if t == "bool" else Value.literal(0) for _, t in fn.params]
            Parser(program, fn).expand(dummy)
    parser.ops.append(Op("halt"))
    return weights(parser.ops, parser.initial)
