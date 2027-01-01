"""Kompilator AIM Language. Tylko ta część systemu zna składnię i instrukcje."""

import json
from pathlib import Path

import numpy as np

from .integers import BYTE, Integers, Value, bounds
from .memory import Array
from .models import load_classifier
from .network import (CompileError, EmitByte, LiteralByte, LoopBack, LoopCounter, MAX_WIDTH,
                     Op, Predict, Test, weights)
from .syntax import (ArrayType, TEXT_FILTERS, Text, Tokens, source_error, source_message,
                    split_program, text_loop)


COMPARISONS = {"==", "!=", "<", ">", "<=", ">="}
DEFAULT_ITERATIONS = 256


class Program:
    def __init__(self, source, base_dir=".", *, assertion=False):
        self.source = source
        self.assertion = assertion
        self.warnings = []
        self._seen_warnings = set()
        self.dependencies = set()
        self.policies = {}
        self.transfers = {}
        self.functions, self.script, declarations, groups, self.training = split_program(
            source, base_dir=base_dir, dependencies=self.dependencies, warn=self.warn,
            policies=self.policies
        )
        self.base = Path(base_dir)
        self.checked = set()
        self.models = {}
        self.contracts = {}
        self.sizes = {}
        self.trained = {}
        loaded = {}
        for name, (spec, pos) in declarations.items():
            if isinstance(spec, tuple):
                if name not in self.training:
                    raise source_error(source, pos, f"Brakuje bloku train dla modelu {name!r}.")
                self.sizes[name] = spec
                continue
            try:
                path = (self.base / spec).resolve()
                self.dependencies.add(path)
                if path not in loaded:
                    loaded[path] = load_classifier(path)
                layers, self.contracts[name] = loaded[path]
                self.models[name] = layers
                self.sizes[name] = (layers[0][0].shape[1], *(w.shape[0] for w, _ in layers))
            except (OSError, ValueError) as error:
                raise source_error(source, pos, f"Model {name!r} ({spec}): {error}") from error
        for name, plan in self.training.items():
            if name not in self.sizes or name in self.models:
                raise source_error(source, plan.position,
                                   f"Trening wymaga lokalnej definicji modelu {name!r}.")
            for filename in (plan.data, plan.validate):
                if filename is not None:
                    if Path(filename).suffix.lower() != ".csv":
                        raise source_error(source, plan.position, "Użyj danych z pliku .csv.")
                    self.dependencies.add((self.base / filename).resolve())
        self.groups = groups
        self.ensembles = {}
        for name, (members, pos) in groups.items():
            shapes = set()
            for member in members:
                if member not in self.sizes:
                    raise source_error(source, pos, f"Zespół {name!r} wymaga zdefiniowanego "
                                       f"modelu {member!r}. Nie można zagnieżdżać zespołów.")
                sizes = self.sizes[member]
                shapes.add((sizes[0], sizes[-1]))
            if len(shapes) > 1:
                raise source_error(source, pos, f"Modele w zespole {name!r} muszą mieć "
                                   "taką samą liczbę wejść i klas.")
            self.ensembles[name] = tuple(members)
        self.check_contracts()

    def check_contracts(self):
        for name, (members, pos) in self.groups.items():
            schemas = [self.contracts[member] for member in members if member in self.contracts]
            if len(set(schemas)) > 1:
                raise source_error(self.source, pos, f"Zespół {name!r} wymaga tych samych nazw "
                                   "i kolejności cech i klas. Sprawdź nagłówki CSV i classes "
                                   "we wszystkich modelach.")
        for (student, teacher), pos in self.transfers.items():
            members = self.ensembles.get(teacher, (teacher,))
            schemas = {self.contracts.get(n) for n in (student, *members)}
            if None in schemas or len(schemas) != 1:
                raise source_error(self.source, pos, "Instrukcja teach wymaga zgodnych nazw i "
                                   "kolejności cech oraz klas. Sprawdź nagłówki CSV i classes.")

    def warn(self, pos, message):
        key = (pos, message)
        if key not in self._seen_warnings:
            self._seen_warnings.add(key)
            self.warnings.append(source_message(self.source, pos, f"Ostrzeżenie: {message}"))

    def check_outputs(self, paths):
        used = set(self.dependencies)
        for target in paths:
            path = Path(target).resolve()
            if path in used or (path.exists() and any(p.exists() and path.samefile(p) for p in used)):
                raise CompileError(f"Kolizja pliku {target}. Zmień nazwę programu lub modelu.")
            if path.is_dir():
                raise CompileError(f"Ścieżka {target} prowadzi do katalogu.")
            used.add(path)

    def train(self, *, check_only=False):
        from .training import fit, load_datasets

        for name, plan in self.training.items():
            try:
                data = self.base / plan.data
                validation = self.base / plan.validate if plan.validate else None
                if check_only:
                    _, _, self.contracts[name] = load_datasets(
                        data, self.sizes[name], validation, classes=plan.classes,
                        text_ngrams=plan.text_ngrams,
                    )
                    continue
                result = fit(data, self.sizes[name], epochs=plan.epochs,
                             learning_rate=plan.learning_rate, seed=plan.seed,
                             validation=validation, classes=plan.classes,
                             weights=plan.weights, text_ngrams=plan.text_ngrams)
            except (OSError, ValueError) as error:
                raise source_error(self.source, plan.position, f"Trening {name!r}: {error}") from error
            self.trained[name] = result
            self.models[name] = result.layers
            self.contracts[name] = result.contract
        self.check_contracts()


class Parser(Tokens):
    def __init__(self, program, function=None, caller=None, depth=0):
        super().__init__(
            program.source,
            function.body if function else program.script,
            warn=program.warn,
        )
        self.program = program
        self.function = function
        self.immutable = bool((function and function.immutable) or (caller and caller.immutable))
        self.chain = caller.chain if caller else ()
        # Zliczaj również nawiasy i bloki oczekujące na wynik funkcji.
        self.nesting = caller.nesting + depth + 1 if caller else 0
        self.base_nesting = self.nesting
        self.root = caller.root if caller else self
        self.allow_stream = not caller or (caller.allow_stream and caller.nesting == caller.base_nesting)
        self.pure_text = bool((function and function.result == "text") or (caller and caller.pure_text))
        # Podpowiedź przeniesienia obliczenia do let dotyczy argumentów
        # wywołania. Nie przechodzi do ciała funkcji zwracającej tekst.
        self.text_argument = caller.text_argument if caller and function and function.result != "text" else None
        self.text_returns = []
        self.visit_byte = None
        self.byte_value = BYTE
        if function:
            self.chain += (function.name,)
        # Wywołania współdzielą kod modelu, lecz mają własne zmienne i skoki powrotne.
        self.math = caller.math if caller else Integers([], [])
        self.initial = self.math.initial
        self.ops = self.math.ops
        self.flags = {}
        self.numbers = {}
        self.inferred_numbers = set()
        self.arrays = {}
        self.texts = {}
        self.unused_texts = {}
        self.read_only = set()
        self.byte = None
        self.used_input = False
        self.returns = []
        self.result = None

    def new_name(self):
        if any(self.token in group for group in (self.flags, self.numbers, self.arrays, self.texts)):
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

    def starts_text(self):
        offset = 0
        while (self.peek(offset) if offset else self.token) == "(":
            offset += 1
            if offset > 64:
                self.error("Przekroczono 64 poziomy zagnieżdżenia wyrażenia.")
        name = self.peek(offset) if offset else self.token
        if name == "input" or name.startswith('"'):
            return True
        if self.peek(offset + 1) == "(" and (offset or self.is_call()):
            fn = self.program.functions.get(name)
            return fn is not None and fn.result == "text" and not self.length_call()
        return name in self.texts

    def text_expression(self, depth=0):
        if self.nesting + depth > 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia wyrażenia.")
        if self.accept("("):
            value = self.text_expression(depth + 1)
            self.expect(")")
            return value
        if self.token == "input":
            if self.function and self.function.name != "main":
                self.error("Użyj input bezpośrednio w programie głównym i przekaż go do funkcji jako parametr text.")
            self.advance()
            return Text()
        if self.token.startswith('"'):
            value = Text(self.literal())
            self.advance()
            return value
        if not self.is_call():
            if self.token not in self.texts:
                self.error('Oczekiwano tekstu, np. input, nazwy tekstu lub "A 1 2".')
            value = self.texts[self.token]
            self.unused_texts.pop(self.token, None)
            self.advance()
            return value
        fn = self.program.functions.get(self.token)
        if fn is None or fn.result != "text":
            self.error(f"Oczekiwano funkcji tekstowej. Sprawdź {self.token!r} i import modułu.")
        # W tym kontekście także zagnieżdżone argumenty nie mogą zmieniać
        # wyjścia ani modelu. Poza wyrażeniem zachowujemy semantykę programu.
        previous, outer_argument = self.pure_text, self.text_argument
        self.text_argument = (self.token, self.pos, not previous)
        self.pure_text = True
        try:
            return self.call("text", depth)
        finally:
            self.pure_text, self.text_argument = previous, outer_argument

    def reserve_stream(self, value, start):
        if not value.uses_input:
            return
        if self.pure_text:
            self.error("Funkcja zwracająca text nie może zużyć wejścia. Zwróć opis tekstu.", start)
        if not self.allow_stream or self.nesting != self.base_nesting:
            self.error("Odczytaj strumień bezpośrednio w programie głównym lub w main, "
                       "poza pętlą i warunkiem.", start)
        if self.root.used_input:
            self.error("Nie można ponownie odczytać tego samego wejścia. "
                       "Wielokrotnie można odczytać literał. Dla input użyj jednego print, jednej pętli for lub jednej funkcji czytającej input.", start)
        self.root.used_input = True

    def emit_text(self, value, start, visit=None):
        """Wypisz wybraną gałąź lub przekaż jej bajty bezpośrednio do ciała for."""
        if value.choices:
            jumps = []
            for guard, part in value.choices:
                if guard is not None:
                    branch = Op("branch", test=guard)
                    self.ops.append(branch)
                self.emit_text(part, start, visit)
                if guard is not None:
                    jumps.append(Op("jump"))
                    self.ops.append(jumps[-1])
                    branch.arg = len(self.ops)
            for jump in jumps:
                jump.arg = len(self.ops)
        elif value.data is not None:
            if len(value.data) + len(self.ops) > MAX_WIDTH:
                self.error("Tekst przekracza rozmiar modelu.", start)
            if visit is None:
                self.ops.extend(Op("emit", b) for b in value.data)
            else:
                self.iterate_literal(value.data, start, visit)
        else:
            loop = Parser(self.program, text_loop(value.transform), self)
            loop.visit_byte = visit
            loop.expand([])
        self.check_size()

    def iterate_literal(self, data, pos, visit):
        size = len(data)
        if size > 256:
            self.error(f"Pętla for po literale ma limit 256 bajtów UTF-8, otrzymano {size}. "
                       "Dłuższy tekst podaj przez input.", pos)
        # Także dla pustego tekstu i spacji wstawianej przez normalize_spaces
        # sprawdzamy ciało dla pełnego zakresu u8, tak samo jak przy input.
        byte = self.math.register(0, 255)
        if size <= 1:
            self.math.store(byte, Value.literal(data[0] if data else 0), first=True)
            if not size:
                skip = Op("jump")
                self.ops.append(skip)
            visit(byte)
            if not size:
                skip.arg = len(self.ops)
            return
        index = self.math.register(0, size)
        self.math.store(index, Value.literal(0))
        start = len(self.ops)
        branch = Op("branch", test=self.math.compare(index, "<", Value.literal(size)))
        self.ops.append(branch)
        guard = len(self.ops)
        self.ops.append(LiteralByte(data, index.bits, byte.bits))
        visit(byte)
        self.math.store(index, self.math.calculate(index, "+", Value.literal(1)))
        # Indeks jest prywatny i rośnie dokładnie o jeden w każdym przebiegu.
        self.ops.append(LoopBack(start, guard, size))
        branch.arg = len(self.ops)

    def print_text(self, value, start):
        self.reserve_stream(value, start)
        self.emit_text(value, start, self.visit_byte)

    def iterate_text(self, depth, name):
        """Rozwiń ciało nad bajtem wejścia, literału lub wyniku filtra."""
        start = self.pos
        value = self.text_expression()
        self.reserve_stream(value, start)
        self.expect("{")
        body = [("{", start)]
        level = 1
        while level:
            if not self.token:
                self.error("Brak zamknięcia pętli for.")
            level += int(self.token == "{") - int(self.token == "}")
            body.append((self.token, self.pos))
            self.advance()
        after = self.tokens, self.pending, self.token, self.pos

        def visit(byte):
            self.byte = name
            self.byte_value = byte
            Tokens.__init__(self, self.source, body, warn=self.program.warn)
            self.block(depth + 1)
            self.check_size()

        self.emit_text(value, start, visit)
        self.tokens, self.pending, self.token, self.pos = after
        self.byte_value = BYTE

    def is_call(self):
        # W „print x (id, p) = model(...)” nawias otwiera następną instrukcję.
        return (self.token.isidentifier() and self.peek() == "("
                and not (self.peek(3) == "," and self.peek(5) == ")" and self.peek(6) == "="))

    def length_call(self):
        # Dotychczasowa funkcja len nadal obsługuje zwykłe argumenty skalarne.
        return (self.token == "len" and self.is_call()
                and ("len" not in self.program.functions
                     or (self.peek(2) in self.arrays and self.peek(3) == ")")))

    def bool_call(self):
        fn = self.program.functions.get(self.token)
        return (self.is_call() and fn is not None and fn.result == "bool"
                and not self.length_call())

    def check_range(self, value, target, pos, label="Zakres"):
        low, high = target
        if value.low < low or value.high > high:
            self.error(f"{label} {value.low}…{value.high} nie mieści się w "
                       f"{low}…{high}. Sprawdź typ i granice. Przy zwiększaniu licznika "
                       "sprawdź górną granicę przed użyciem wrap(...).", pos)

    def array_argument(self, parameter, target):
        if self.token not in self.arrays or self.peek() not in (",", ")"):
            self.error(f"Argument {parameter!r} wymaga nazwy całej tablicy.")
        array = self.arrays[self.token]
        if len(array.cells) != target.size:
            self.error(f"Argument {parameter!r} wymaga tablicy długości {target.size}. "
                       f"Tablica {self.token!r} ma {len(array.cells)} elementów.")
        if array.element_type != target.element:
            self.error(f"Niezgodny typ elementów tablicy {self.token!r} dla {parameter!r}. "
                       "Model wymaga u8, funkcja wymaga dokładnego typu z deklaracji.")
        self.advance()
        return array

    def call(self, kind, depth=0):
        if depth > 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia wyrażenia.")
        name, start = self.token, self.pos
        fn = self.program.functions.get(name)
        names = self.program.ensembles.get(name, (name,))
        model = self.program.sizes.get(names[0])
        if self.immutable and model is not None and any(
                self.program.policies.get(member) != "immutable" for member in names):
            self.error(f"Funkcja immutable może używać tylko modeli immutable. Sprawdź {name!r}.")
        if kind == "learn" and self.program.policies.get(name) != "adaptive":
            self.error(f"Instrukcja learn wymaga deklaracji adaptive model {name}.", start)
        if kind == "pair" and model is None:
            self.error("Parę (klasa, pewność) zwraca wywołanie modelu lub zespołu.")
        if fn is None and model is None:
            if name in TEXT_FILTERS:
                self.error(f'Nieznana funkcja {name!r}. Dodaj import "std:text".')
            self.error(f"Nieznana funkcja {name!r}.")
        if self.pure_text and kind == "learn":
            self.error("Funkcja zwracająca text nie może wykonywać learn.")
        if fn is not None and fn.result == "text" and kind != "text":
            if fn.text_filter and kind == "statement" and self.peek(2) == ")":
                # Zgodność z pierwszą wersją kursu na Pages.
                if self.pure_text:
                    self.error(f"Zwróć {name}(s) bez wypisywania wyniku.")
                if self.function and self.function.name != "main":
                    self.error(f"Wywołaj {name}() bezpośrednio w programie głównym lub w main.")
                self.warn(f"Przestarzały zapis {name}(). Użyj print {name}(input).", start)
                self.advance()
                self.expect("(")
                self.expect(")")
                self.print_text(Text().filtered(name), start)
                return
            self.error(f"Użyj wyniku tekstowego funkcji {name!r} w let lub print.")
        if name == "main":
            self.error("Procedura main jest uruchamiana automatycznie.")
        if name in self.chain:
            self.error("Rekurencja jest niedozwolona. " + " → ".join((*self.chain, name)))
        if self.nesting + depth >= 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia wywołań i wyrażeń.")
        if model is not None:
            count = model[0]
            params = [(str(i + 1), (0, 255)) for i in range(count)]
            result = (0, model[-1] - 1)
        else:
            params, result = fn.params, fn.result
        if kind == "statement" and result is not None:
            self.error(f"Użyj wyniku funkcji {name!r} w wyrażeniu.")
        if kind != "statement" and result is None:
            self.error(f"Procedura {name!r} nie zwraca wartości.")
        if kind == "number" and result == "bool":
            self.error(f"Funkcja {name!r} zwraca bool. Oczekiwano liczby.")
        self.advance()
        self.expect("(")
        if model is not None and self.token in self.arrays and self.peek() in (")", ","):
            params = [("wektor", ArrayType((0, 255), count))]
        values = []
        for i, (parameter, target) in enumerate(params):
            if (i and not self.accept(",")) or self.token in ("", ")", ","):
                if fn and fn.text_filter:
                    self.error(f"Brak tekstu w {name}(). Użyj {name}(input).", start)
                self.error(f"Brak argumentu {parameter!r} w wywołaniu {name!r}.", start)
            pos = self.pos
            if isinstance(target, ArrayType):
                array = self.array_argument(parameter, target)
                if model is not None:
                    values.extend(array.read(i) for i in range(target.size))
                else:
                    values.append(array)
                continue
            if target == "text":
                value = self.text_expression(depth + 1)
            elif target == "bool":
                value = self.test(depth + 1)
            else:
                value = self.expression(depth + 1)
                self.check_range(value, target, pos, f"Argument {parameter!r} o zakresie")
            values.append(value)
        if not self.accept(")"):
            if fn and fn.text_filter:
                self.error(f"Funkcja {name} wymaga jednego tekstu i nawiasu ')'.")
            self.error(f"Funkcja {name!r} oczekuje {len(params)} argumentów i nawiasu ')'.")
        if fn and fn.text_filter:
            return values[0].filtered(name)
        if model is not None:
            target = ()
            if kind == "learn":
                self.expect("=")
                pos = self.pos
                label = self.expression(depth + 1)
                self.check_range(label, (0, 255), pos, "Etykieta o zakresie")
                if label.low >= model[-1]:
                    self.error(f"Etykieta musi należeć do zakresu 0…{model[-1] - 1}.", pos)
                if label.high >= model[-1]:
                    # Dynamiczny indeks musi być poprawny, zanim graf obliczy korektę.
                    invalid = self.math.compare(label, ">=", Value.literal(model[-1]))
                    self.ops.extend([Op("branch", len(self.ops) + 2, invalid), Op("halt", 4)])
                target = tuple(label.bit(i) for i in range(8))
            out = self.math.register(*result)
            confidence = self.math.register(0, 100) if kind == "pair" else None
            inputs = tuple(tuple(value.bit(i) for i in range(8)) for value in values)
            bits = out.bits + (confidence.bits if confidence is not None else ())
            self.ops.append(Predict(name, names, inputs, tuple(bit.value for bit in bits),
                                    confidence is not None, target))
            self.check_size()
            return (out, confidence) if confidence is not None else out
        return Parser(self.program, fn, self, depth).expand(values)

    def expand(self, values):
        fn = self.function
        self.program.checked.add(fn.name)
        start = len(self.ops)
        for (name, target), value in zip(fn.params, values, strict=True):
            if isinstance(target, ArrayType):
                # Wywołujący przekazuje adresy komórek w tym samym stanie sieci.
                # Tylko przy sprawdzaniu nieużywanej funkcji tworzymy zastępczą tablicę.
                self.arrays[name] = value if value is not None else Array(
                    self.math, target.element, target.size
                )
                self.read_only.add(name)
            elif target == "text":
                self.texts[name] = value
            elif target == "bool":
                self.declare_flag(name, value)
            else:
                self.numbers[name] = self.math.register(*target)
                self.math.store(self.numbers[name], value)
            self.check_size()
        if fn.result == "text":
            # Wybrany return zapamiętujemy przy wywołaniu, nawet gdy print
            # nastąpi po zmianie warunku lub dopiero po kolejnym filtrze.
            count = sum(token == "return" for token, _ in fn.body)
            self.selectors = self.math.allocate(max(0, count - 1))
            for slot in self.selectors:
                self.ops.append(Op("set", slot, Test("true", invert=True)))
            self.check_size()
        elif fn.result == "bool":
            self.result = Test("flag", self.math.allocate(1)[0])
        elif fn.result is not None:
            self.result = self.math.register(*fn.result)
        always_returns = self.block(0)
        if fn.result is not None and not always_returns:
            self.error(f"Funkcja {fn.name!r} wymaga return na każdej ścieżce.", fn.position)
        if fn.result == "text":
            last = self.text_returns[-1][1]
            self.text_returns[-1] = None, last
            leaves = sum(value.leaves for _, value in self.text_returns)
            if leaves > 256:
                self.error("Wyrażenie przekracza 256 wariantów tekstu.", fn.position)
            self.result = (last if len(self.text_returns) == 1
                           else Text(choices=tuple(self.text_returns), leaves=leaves))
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
        if self.function.result == "text":
            value = self.text_expression()
            index = len(self.text_returns)
            guard = None
            if index < len(self.selectors):
                slot = self.selectors[index]
                self.ops.append(Op("set", slot, Test("true")))
                guard = Test("flag", slot)
            self.text_returns.append((guard, value))
        elif self.result is None:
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

    def element_value(self, kind):
        if kind == "bool":
            return self.test()
        pos = self.pos
        value, wrap = self.numeric_rhs()
        if not wrap:
            self.check_range(value, kind, pos, "Element o zakresie")
        return value

    def declare_array(self, name):
        target = self.array_type()
        kind, size = target.element, target.size
        self.expect("=")
        self.expect("[")
        start = self.pos
        values = [self.element_value(kind)]
        if self.accept(";"):
            count = self.bounded_literal("Liczba powtórzeń", 1, 256)
            values *= count
        else:
            while self.accept(","):
                if len(values) >= size:
                    self.error(f"Za dużo elementów tablicy {name!r}, oczekiwano {size}.")
                values.append(self.element_value(kind))
        self.expect("]")
        if len(values) != size:
            self.error(f"Tablica {name!r} wymaga {size} elementów, podano {len(values)}.", start)
        array = Array(self.math, kind, size)
        self.arrays[name] = array
        for i, value in enumerate(values):
            array.write(i, value, first=self.function is None)

    def array_index(self, depth):
        name = self.token
        array = self.arrays[name]
        self.advance()
        self.expect("[")
        pos = self.pos
        index = self.expression(depth + 1)
        self.expect("]")
        if index.low == index.high:
            index = index.low
            if not 0 <= index < len(array.cells):
                self.error(f"Indeks {index} poza zakresem tablicy {name!r} "
                           f"(0…{len(array.cells)-1}).", pos)
        return array, index

    def bool_array(self):
        return (self.token in self.arrays and self.peek() == "["
                and self.arrays[self.token].element_type == "bool")

    def atom(self, depth):
        if depth > 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia wyrażenia.")
        if self.starts_text():
            # Po nazwie funkcji porównanie zaczyna się dopiero za jej argumentami.
            offset = 1
            if self.is_call():
                level = 0
                while self.peek(offset):
                    token = self.peek(offset)
                    level += (token == "(") - (token == ")")
                    offset += 1
                    if level <= 0:
                        break
            if self.peek(offset) in COMPARISONS:
                self.error(f"{self.token!r} oznacza tekst. Porównanie całych tekstów jest dostępne "
                           "tylko w asercji testowej z wywołaniem funkcji.")
            if not self.token.startswith('"'):
                self.error(f"{self.token!r} oznacza tekst. To miejsce wymaga liczby.")
        if self.accept("("):
            value = self.expression(depth + 1)
            self.expect(")")
            return value
        if self.length_call():
            self.advance()
            self.expect("(")
            if self.token not in self.arrays:
                self.error("len wymaga nazwy tablicy.")
            size = len(self.arrays[self.token].cells)
            self.advance()
            self.expect(")")
            return Value.literal(size)
        if self.is_call():
            return self.call("number", depth)
        if self.token in self.arrays:
            if self.bool_array():
                self.error("Element typu bool wymaga warunku lub zmiennej logicznej.")
            array, index = self.array_index(depth)
            return array.read(index)
        if self.token in self.numbers:
            value = self.numbers[self.token]
            self.advance()
            return value
        if self.byte and self.accept(self.byte):
            return self.byte_value
        negative = self.accept("-")
        if self.token.isdecimal():
            raw, start = self.token, self.pos
            normalized = self.ascii_digits(raw, start, emit_warning=False)
            digits = normalized.lstrip("0") or "0"
            if len(digits) > 20 or int(digits) >= 1 << 64:
                self.error("Literał liczbowy przekracza 64 bity.")
            if not raw.isascii():
                self.ascii_digits(raw, start, emit_warning=True)
            value = int(digits)
            self.advance()
            return Value.literal(-value if negative else value)
        if negative:
            return self.math.calculate(Value.literal(0), "-", self.atom(depth + 1))
        if (self.token.isidentifier() and self.token not in ("true", "false")
                and self.token not in self.flags):
            self.error(f"Nieznana zmienna {self.token!r}. Sprawdź pisownię i deklarację let.")
        self.error("Oczekiwano liczby całkowitej, zmiennej liczbowej lub nawiasu.")

    def product(self, depth, left=None):
        if left is None:
            left = self.atom(depth)
        while self.token in ("*", "/", "%"):
            operator, pos = self.token, self.pos
            self.advance()
            right = self.atom(depth)
            for operand in (left, right):
                if operand.low < 0 or operand.high > 255:
                    self.error(f"Operator {operator} wymaga operandów z zakresu 0…255. "
                               f"Otrzymano {operand.low}…{operand.high}.", pos)
            left = self.math.byte_operation(left, operator, right)
            self.check_size()
        return left

    def expression(self, depth=0, left=None):
        left = self.product(depth, left)
        while self.token in ("+", "-"):
            operator = self.token
            self.advance()
            left = self.math.calculate(left, operator, self.product(depth))
            self.check_size()
        return left

    def comparison(self, left, invert=False, depth=0):
        if self.token not in COMPARISONS:
            self.error("Warunek wymaga porównania, np. x > 0.")
        operator = self.token
        self.advance()
        start = self.pos
        if left is self.byte_value and self.token.startswith('"'):
            data = self.literal()
            if len(data) != 1:
                self.error("Porównanie wymaga dokładnie jednego bajtu UTF-8.")
            right = Value.literal(data[0])
            self.advance()
        else:
            right = self.expression(depth)
        if (left is self.byte_value and operator in ("==", "!=")
                and all(b.kind == "true" for b in right.bits)):
            if not 0 <= right.low <= 255:
                self.error("Wartość bajtu musi należeć do zakresu 0–255.", start)
            if left is BYTE:
                return Test("byte", right.low, invert != (operator == "!="))
        test = self.math.compare(left, operator, right)
        return Test(test.kind, test.value, test.invert != invert)

    def predicate(self, depth):
        if depth > 64:
            self.error("Przekroczono 64 poziomy zagnieżdżenia wyrażenia.")
        invert = self.accept("!")
        if self.accept("true"):
            return Test("true", invert=invert)
        if self.accept("false"):
            return Test("true", invert=not invert)
        if self.bool_array():
            array, index = self.array_index(depth)
            return Test("flag", array.read(index).value, invert)
        if self.bool_call():
            result = self.call("bool", depth)
            return Test("flag", result.value, invert)
        if self.token in self.flags and not self.is_call():
            flag = self.flags[self.token]
            self.advance()
            return Test("flag", flag, invert)
        # Nawias może otwierać zarówno warunek, jak i lewą stronę porównania.
        left = None
        if self.accept("("):
            left = self.logic(depth + 1)
            self.expect(")")
            if isinstance(left, Test):
                return Test(left.kind, left.value, left.invert != invert)
        left = self.expression(depth, left)
        if invert or self.token in COMPARISONS:
            return self.comparison(left, invert, depth)
        return left

    def require_test(self, result):
        if not isinstance(result, Test):
            self.error("Warunek wymaga porównania, np. x > 0.")
        return result

    def logical_chain(self, depth, operator, operand):
        left = operand(depth)
        while self.accept(operator):
            self.require_test(left)
            # Zapisz wynik przed ewentualnym pominięciem prawej strony. Skok
            # omija także jej wywołania funkcji, odczyty tablic i dzielenie.
            slot, = self.math.allocate(1)
            self.ops.append(Op("set", slot, left))
            branch = Op("branch", test=Test("flag", slot, operator == "||"))
            self.ops.append(branch)
            right = self.require_test(operand(depth))
            self.ops.append(Op("set", slot, right))
            branch.arg = len(self.ops)
            left = Test("flag", slot)
            self.check_size()
        return left

    def conjunction(self, depth):
        return self.logical_chain(depth, "&&", self.predicate)

    def logic(self, depth=0):
        return self.logical_chain(depth, "||", self.conjunction)

    def test(self, depth=0):
        return self.require_test(self.logic(depth))

    def declare_flag(self, name, test):
        self.flags[name] = len(self.initial)
        constant = not self.function and test.kind == "true"
        self.initial.append(constant and not test.invert)
        if not constant:
            self.ops.append(Op("set", self.flags[name], test))

    def numeric_rhs(self):
        wrap = self.token == "wrap" and self.peek() == "("
        if wrap:
            self.advance()
            self.expect("(")
        value = self.expression()
        if wrap:
            self.expect(")")
        return value, wrap

    def assign(self, name, first=False):
        target = None
        if first and self.accept(":"):
            if self.accept("["):
                self.declare_array(name)
                return
            target = self.function_type()
        self.expect("=")
        start = self.pos
        if first and target == "bool":
            self.declare_flag(name, self.test())
            return

        if first and target in (None, "text"):
            if target == "text" or self.starts_text():
                self.texts[name] = self.text_expression()
                self.unused_texts[name] = start
                if self.token in COMPARISONS or self.token in ("+", "-", "*", "/", "%"):
                    self.error("Nie można użyć tego operatora dla tekstu. Przekaż tekst do funkcji lub print.")
                return
            if self.token == "wrap" and self.peek() == "(":
                self.error("wrap wymaga jawnego typu zmiennej docelowej.", start)
            value, wrap = self.logic(), False
            if isinstance(value, Test):
                self.declare_flag(name, value)
                return
        else:
            value, wrap = self.numeric_rhs()
        if first:
            if target is None:
                target = bounds(len(value.bits), value.low < 0)
                self.inferred_numbers.add(name)
            self.numbers[name] = self.math.register(*target)
        variable = self.numbers[name]
        if not wrap:
            if name in self.inferred_numbers and (value.low < variable.low or value.high > variable.high):
                self.error(f"Zakres {value.low}…{value.high} nie mieści się w "
                           f"{variable.low}…{variable.high}. Typ {name!r} wynika z wartości "
                           "początkowej. Podaj jawny typ odpowiedni dla całego zakresu danych. "
                           "Przy zwiększaniu licznika uwzględnij też przepełnienie.", start)
            self.check_range(value, (variable.low, variable.high), start)
        elif name in self.inferred_numbers and (value.low < variable.low or value.high > variable.high):
            self.warn(f"wrap zawija wynik do wywnioskowanego zakresu {variable.low}…{variable.high}. "
                      f"Sprawdź, czy zmienna {name!r} ma wystarczająco szeroki typ.", start)
        self.math.store(variable, value, first=first and not self.function)

    def prediction_pair(self, first=False):
        self.expect("(")
        read_name = self.new_name if first else self.identifier
        label = read_name()
        self.expect(",")
        if self.token == label:
            self.error("Klasa i pewność wymagają dwóch różnych zmiennych.")
        score = read_name()
        self.expect(")")
        self.expect("=")
        start = self.pos
        predictions = self.call("pair")
        for name, value in zip((label, score), predictions, strict=True):
            if first:
                # Wynik już ma własny rejestr. Przypisania używają jego pełnej szerokości.
                self.numbers[name] = Value(value.bits, *bounds(len(value.bits), False))
            else:
                if name not in self.numbers:
                    self.error(f"Oczekiwano zadeklarowanej zmiennej liczbowej {name!r}.", start)
                variable = self.numbers[name]
                if variable.high < value.high:
                    self.error(f"Zmienna {name!r} nie mieści wyniku 0…{value.high}. "
                               f"Użyj typu u{len(value.bits)} lub szerszego.", start)
                self.math.store(variable, value)

    def while_loop(self, depth):
        self.expect("while")
        counter, = self.math.allocate(1)
        reset = len(self.ops)
        self.ops.append(LoopCounter(counter, DEFAULT_ITERATIONS, True))
        # Skok musi powtórzyć też wywołania funkcji i odczyty w warunku.
        start = len(self.ops)
        allowed, self.allow_stream = self.allow_stream, False
        branch = Op("branch", test=self.test())
        self.allow_stream = allowed
        limit = DEFAULT_ITERATIONS
        if self.accept("limit"):
            limit = self.bounded_literal("Limit while", 0, 65535)
        self.ops[reset] = LoopCounter(counter, limit, True)
        self.ops.append(branch)
        guard = len(self.ops)
        self.ops.append(LoopCounter(counter, limit, False))
        self.block(depth + 1)
        self.ops.append(LoopBack(start, guard, limit))
        branch.arg = len(self.ops)

    def teach(self):
        """Rozwiń transfer na predykcję, sprawdzenie progu i warunkową korektę."""
        pos = self.pos
        self.expect("teach")
        if self.pure_text:
            self.error("Funkcja zwracająca text nie może wykonywać teach.", pos)
        student = self.model_name()
        if self.immutable:
            self.error("Nie wolno wykonywać teach wewnątrz funkcji immutable.", pos)
        if self.program.policies.get(student) != "adaptive":
            self.error(f"Uczeń {student!r} wymaga deklaracji adaptive model.", pos)
        self.expect("from")
        teacher = self.token
        members = self.program.ensembles.get(teacher, (teacher,))
        if members[0] not in self.program.sizes:
            self.error("Nauczycielem musi być model lub zespół.")
        if student in members:
            self.error("Uczeń nie może jednocześnie pełnić roli nauczyciela.")
        teacher_shape = self.program.sizes[members[0]]
        size = self.program.sizes[student]
        if (teacher_shape[0], teacher_shape[-1]) != (size[0], size[-1]):
            self.error("Nauczyciel i uczeń wymagają zgodnej liczby cech i klas.")
        self.program.transfers[student, teacher] = pos
        label, score = self.call("pair")
        # Nie obliczaj wyrażeń argumentów drugi raz. Wcześniejsza wywołana funkcja
        # mogła np. wypisać wynik albo skorygować jeden z klasyfikatorów.
        inputs = self.ops[-1].inputs
        self.expect("threshold")
        threshold = self.bounded_literal("threshold", 0, 100)
        accept = self.math.compare(score, ">=", Value.literal(threshold))
        self.ops.append(Op("branch", len(self.ops) + 2, accept))
        dest = self.math.allocate(len(label.bits))
        self.ops.append(Predict(student, (student,), inputs, dest, False,
                                tuple(label.bit(i) for i in range(8))))

    def block(self, depth, *, single_if=False):
        if depth:
            self.nesting += 1
            if self.nesting > 64:
                self.error("Przekroczono 64 poziomy zagnieżdżenia.")
            if not single_if:
                self.expect("{")
        always_returns = False
        while self.token and self.token != "}":
            if self.accept("<fn>"):
                continue
            if self.accept("let"):
                if depth:
                    self.error("Zmienne deklaruj na najwyższym poziomie.")
                if self.token == "(":
                    self.prediction_pair(first=True)
                else:
                    self.assign(self.new_name(), first=True)
            elif self.token == "(":
                self.prediction_pair()
            elif self.accept("print"):
                if self.pure_text:
                    self.error("Funkcja zwracająca text nie może używać print, także pośrednio. "
                               "Wypisz wartość poza funkcją.")
                if self.starts_text():
                    start = self.pos
                    self.print_text(self.text_expression(), start)
                    if self.token in COMPARISONS or self.token in ("+", "-", "*", "/", "%"):
                        self.error("Aby wypisać dwa teksty, użyj dwóch instrukcji print.")
                else:
                    value = self.expression()
                    if value is self.byte_value:
                        if self.visit_byte:
                            self.visit_byte(value)
                        elif value is BYTE:
                            self.ops.append(Op("copy"))
                        else:
                            self.ops.append(EmitByte(value.bits))
                    else:
                        self.math.decimal(value)
            elif self.accept("for"):
                if depth:
                    self.error("Pętlę for umieść bezpośrednio w ciele funkcji lub programu, poza if i innymi pętlami.")
                # Zmienna jest widoczna dopiero w ciele pętli, poza wyrażeniem źródła.
                byte_name = self.new_name()
                self.expect("in")
                if self.token == "input":
                    if self.function and self.function.name != "main" and not self.function.reads_input:
                        self.error("Pętlę po wejściu umieść w programie głównym lub w main. "
                                   "W funkcji użyj parametru text.")
                    if not (self.function and self.function.reads_input):
                        if self.root.used_input:
                            self.error("Dozwolona jest jedna pętla po wejściu. "
                                       "Wcześniejsza pętla lub print już zużywa input.")
                        self.reserve_stream(Text(), self.pos)
                    self.advance()
                    start = len(self.ops)
                    loop = Op("branch", test=Test("eof", invert=True))
                    self.ops.append(loop)
                    self.byte = byte_name
                    self.block(depth + 1)
                    self.ops.append(Op("advance", start))
                    loop.arg = len(self.ops)
                else:
                    if self.pure_text:
                        if self.text_argument:
                            name, pos, can_use_let = self.text_argument
                            if self.program.assertion:
                                self.error(f"Argument funkcji {name!r} wykonuje pętlę po tekście. "
                                           "Sprawdź go osobną asercją i przekaż oczekiwaną wartość "
                                           "do drugiej asercji.", pos)
                            if not can_use_let:
                                self.error("Funkcja zwracająca text nie może wykonywać pętli po tekście "
                                           f"w argumencie {name!r}. Przekaż jej już obliczoną wartość.", pos)
                            self.error(f"Argument funkcji {name!r} wykonuje pętlę po tekście. "
                                       "Najpierw oblicz go w osobnej instrukcji let i przekaż wynik.", pos)
                        self.error("Funkcja zwracająca text nie może wykonywać pętli po tekście.")
                    self.iterate_text(depth, byte_name)
                self.byte = None
            elif self.token in self.arrays and self.peek() == "[":
                if self.token in self.read_only:
                    self.error(f"Parametr tablicowy {self.token!r} służy tylko do odczytu.")
                array, index = self.array_index(0)
                self.expect("=")
                array.write(index, self.element_value(array.element_type))
            elif (self.token == "while" and self.peek() != "="
                  and not (self.is_call() and "while" in self.program.functions)):
                self.while_loop(depth)
            elif self.accept("if"):
                branch = Op("branch", test=self.test())
                self.ops.append(branch)
                then_returns = self.block(depth + 1)
                if self.accept("else"):
                    jump = Op("jump")
                    self.ops.append(jump)
                    branch.arg = len(self.ops)
                    else_returns = self.block(depth + 1, single_if=self.token == "if")
                    always_returns |= then_returns and else_returns
                    jump.arg = len(self.ops)
                else:
                    branch.arg = len(self.ops)
            elif self.token == "return" and self.peek() != "=":
                self.return_statement()
                always_returns = True
            elif self.token == "teach" and self.peek().isidentifier() and self.peek(2) == "from":
                self.teach()
            elif self.token == "learn" and self.peek().isidentifier() and self.peek(2) == "(":
                self.advance()
                self.call("learn")
            elif self.is_call():
                self.call("statement")
            elif self.token in self.texts:
                self.error(f"Tekst {self.token!r} jest niezmienny. Użyj let z nową nazwą.")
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
            if single_if:
                break
            self.accept(";")
            self.check_size()
        if depth:
            if not single_if:
                self.expect("}")
            self.nesting -= 1
        elif self.token:
            self.error("Nadmiarowy nawias zamykający.")
        else:
            for name, pos in self.unused_texts.items():
                if self.function and self.function.name != "main":
                    hint = "Usuń zbędną deklarację lub użyj tekstu w obliczeniu."
                elif self.root.used_input and self.texts[name].uses_input:
                    hint = (f"Usuń deklarację lub zastąp dotychczasowy odczyt wejścia przez print {name}. "
                            "Strumień można odczytać tylko raz.")
                else:
                    hint = f"Aby go wypisać, dodaj print {name}."
                self.warn(f"Nieużywany tekst {name!r}. {hint}", pos)
        return always_returns


def compile_program(program, *, check_only=False, layout=None):
    """Sprawdź cały program przed rozpoczęciem uczenia."""
    main = program.functions.get("main")
    parser = Parser(program, main)
    if main:
        parser.expand([])
    else:
        parser.block(0)
    # Sprawdź również nieużywane definicje, bez dodawania ich wag do modelu.
    for fn in program.functions.values():
        if not fn.text_filter and fn.name not in program.checked:
            dummy = [None if isinstance(t, ArrayType) else Text(b"") if t == "text"
                     else Test("true") if t == "bool"
                     else Value.literal(0) for _, t in fn.params]
            Parser(program, fn).expand(dummy)
    parser.ops.append(Op("halt"))
    if not program.training:
        program.check_contracts()
    if program.training or check_only:
        # Sprawdź również rzeczywistą szerokość warstwy ReLU przed kosztownym treningiem.
        dimensions = weights(parser.ops, parser.initial, check_only=True, layout=layout)
        if program.training:
            program.train(check_only=check_only)
        if check_only:
            return dimensions
    return weights(parser.ops, parser.initial, program.models, layout=layout,
                   contracts=program.contracts, policies=program.policies)


def compile_source(source: str, *, base_dir=".", output_paths=(), optimize=False, layout=None,
                   warnings_out=None) -> dict[str, np.ndarray]:
    """Rozwiązuj ścieżki modeli względem katalogu źródła, zanim powstaną pliki wynikowe."""
    program = Program(source, base_dir)
    program.check_outputs(output_paths)
    if layout not in (None, "dense", "sparse"):
        raise ValueError("compile_source obsługuje układy dense i sparse.")
    weights = compile_program(program, layout=layout)
    if warnings_out is not None:
        warnings_out.extend(program.warnings)
    if optimize:
        from .optimizer import optimize as optimize_weights

        weights = optimize_weights(weights)
    return weights
