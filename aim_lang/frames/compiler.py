"""Niezależne rekordy AIM. Parsowanie ramki, opis jawnych wag i eksport."""
import json
from pathlib import Path

import numpy as np

from aim_lang.core.contracts import KEY, encode, load_tensors, save_tensors
from .ir import (BOOL, MAX_BATCH, MAX_SIZE, REDUCTIONS, Plan, logits, prepare_frames, run_frames,
                      validate_frames)
from aim_lang.core.models import classifier_data, export_classifier, load_artifact
from aim_lang.core.network import CompileError
from aim_lang.core.syntax import ArrayType, Tokens, source_error, source_message, split_program


PRIORITY = {"||": 1, "&&": 2, "==": 3, "!=": 3, ">": 3, "<": 3, ">=": 3, "<=": 3,
            "+": 4, "-": 4, "*": 5, "/": 5, "%": 5}


def export_batch(layers, contract, n):
    """Sam klasyfikator, tak jak w train, z jawnym rozmiarem partii."""
    import onnx
    if n is not None and (type(n) is not int or not 1 <= n <= MAX_BATCH):
        raise ValueError(f"Wybierz rozmiar partii z zakresu 1…{MAX_BATCH}.")
    safe, raw = export_classifier(layers, contract)
    model = onnx.load_model_from_string(raw)
    for port in (model.graph.input[0], model.graph.output[0]):
        dim = port.type.tensor_type.shape.dim[0]
        if n is None:
            dim.dim_param = "B"
        else:
            dim.dim_value = n
    metadata = {"aim.kind": "classifier", "aim.batch": "B" if n is None else str(n)}
    for k, v in metadata.items():
        model.metadata_props.add(key=k, value=v)
    onnx.checker.check_model(model, full_check=True)
    return save_tensors(load_tensors(safe), metadata), model.SerializeToString()


def run_batch(tensors, batch):
    """Wykonaj dowolną partię wejść klasyfikatora SafeTensors."""
    layers, _ = classifier_data(tensors)
    width = layers[0][0].shape[1]
    if (not isinstance(batch, np.ndarray) or batch.dtype != np.float32 or batch.ndim != 2
            or batch.shape[1] != width or len(batch) > MAX_BATCH or not np.isfinite(batch).all()):
        raise ValueError(f"Oczekiwano skończonych wartości float32[B,{width}], B do {MAX_BATCH}.")
    return logits(layers, batch, "f32")


def _load_layers(path):
    model = load_artifact(path, classifier=True)
    if not isinstance(model, dict):
        # Obsługujemy także sieci o stałej partii > 1. Dla zatwierdzonego
        # łańcucha Gemm/ReLU żadna operacja nie łączy różnych wierszy.
        if len(model.graph.input) == len(model.graph.output) == 1:
            ports = [v.type.tensor_type.shape.dim for v in (model.graph.input[0], model.graph.output[0])]
            if all(len(d) == 2 for d in ports) and any(d[0].dim_value > 1 for d in ports):
                if ports[0][0].dim_value != ports[1][0].dim_value:
                    raise ValueError("Niezgodny rozmiar partii między portami ONNX.")
                for dims in ports:
                    dims[0].dim_param = "B"
    return classifier_data(model)


class Parser(Tokens):
    def __init__(self, source, script, sizes, precision, *, warn=None):
        super().__init__(source, script, warn=warn)
        self.sizes = sizes
        self.expect("frame")
        self.row = self.identifier()
        if self.row in sizes:
            self.error("Nazwa ramki jest już nazwą modelu.")
        self.expect(":")
        self.expect("[")
        self.expect("u8")
        self.expect(";")
        width = self.bounded_literal("Szerokość ramki", 1, MAX_SIZE)
        self.expect("]")
        self.expect("output")
        output = self.bounded_literal("Limit odpowiedzi", 1, MAX_SIZE)
        self.plan = Plan(width, output, sizes, precision)
        self.true = self.node("true")
        self.false = self.node("false")
        self.failure = self.false
        self.locals = {}

    def node(self, op, *args):
        try:
            return self.plan.node(op, *args)
        except ValueError as error:
            self.error(str(error))

    def const(self, n):
        return self.node("const", n)

    def negate(self, cond):
        if cond == self.true:
            return self.false
        if cond == self.false:
            return self.true
        return self.node("not", cond)

    def both(self, left, right):
        if left == self.true:
            return right
        if right == self.true:
            return left
        if left == self.false or right == self.false:
            return self.false
        return self.node("and", left, right)

    def select(self, cond, yes, no):
        if yes == no or cond == self.true:
            return yes
        if cond == self.false:
            return no
        return self.node("select", cond, yes, no)

    def call(self, active, depth):
        name, pos = self.token, self.pos
        if name not in self.sizes:
            self.error("Oczekiwano wywołania zdefiniowanego modelu ramki.")
        self.advance()
        self.expect("(")
        args = []
        if self.token == self.row and self.peek() == ")":
            self.advance()
        else:
            if self.token == ")":
                self.error("Podaj ramkę lub bajty wejściowe modelu.", pos)
            while True:
                if self.accept("."):
                    self.expect(".")
                    self.expect(".")
                    ref = self.expression(active, depth + 1)
                    view = self.plan.type(ref)
                    if view.kind != "vector" or not view.width:
                        self.error("Rozwiń niepustą tablicę bajtów lub wycinek.")
                    if self.plan.ops[ref][0] == "vector":
                        args.extend(self.node("field", view.low + i) for i in range(view.width))
                    else:
                        args.extend(self.node("at", ref, i) for i in range(view.width))
                else:
                    args.append(self.expression(active, depth + 1))
                if len(args) > self.sizes[name][0]:
                    self.error(f"Model wymaga {self.sizes[name][0]} argumentów z zakresu 0…255.")
                if not self.accept(","):
                    break
        self.expect(")")
        return self.node("call", name, *args)

    def view(self, offset, width):
        if not self.accept("["):
            return self.node("vector", offset, offset + width)
        first = self.bounded_literal("Początek wycinka lub indeks", 0, width)
        if self.accept(":"):
            end = self.bounded_literal("Koniec wycinka", first, width)
            self.expect("]")
            return self.node("vector", offset + first, offset + end)
        if first >= width:
            self.error("Indeks poza zakresem wektora.")
        self.expect("]")
        return self.node("field", offset + first)

    def reduction(self, active, depth):
        op = self.token
        self.advance()
        self.expect("(")
        if op in ("min", "max", "len") and self.token == self.row and self.peek() == ")":
            # Zachowaj graf dla dotychczasowych programów.
            self.advance()
            self.expect(")")
            return self.const(self.plan.width) if op == "len" else self.node(op)
        ref = self.expression(active, depth + 1)
        vector = self.plan.type(ref)
        if vector.kind != "vector":
            self.error(f"{op} wymaga ramki lub wycinka bajtów.")
        args = [ref]
        if self.accept(","):
            args.append(self.expression(active, depth + 1))
        self.expect(")")
        if op == "len":
            if len(args) != 1:
                self.error("len wymaga jednego wektora.")
            return self.const(vector.width)
        return self.node(op, *args)

    def _index_vector(self, x):
        if not isinstance(x, int) or self.token != "[":
            return x
        t = self.plan.type(x)
        if t.kind != "vector":
            return x
        if self.plan.ops[x][0] == "vector":
            return self.view(t.low, t.width)
        self.expect("[")
        first = self.bounded_literal("Indeks", 0, t.width)
        if first >= t.width or self.token == ":":
            self.error("Dla wyliczonego wektora podaj pojedynczy indeks w zakresie.")
        self.expect("]")
        return self.node("at", x, first)

    def atom(self, active, depth):
        if self.accept("("):
            x = self._expression(active, depth + 1)
            self.expect(")")
            return self._index_vector(x)
        if self.accept("!"):
            return self.node("not", self.expression(active, depth + 1, 6))
        if self.accept("-"):
            return self.node("-", self.const(0), self.expression(active, depth + 1, 6))
        if self.accept("true"):
            return self.true
        if self.accept("false"):
            return self.false
        if self.token.isdecimal():
            return self.const(self.bounded_literal("Liczba", 0, 2**31 - 1))
        if self.token == self.row and self.peek() != "(":
            self.advance()
            return self.view(0, self.plan.width)
        fns = getattr(self, "functions", ())
        if self.token == "margin" and self.peek() == "(" and "margin" not in self.sizes and "margin" not in fns:
            self.advance()
            self.expect("(")
            if self.token not in self.sizes:
                self.error("margin wymaga bezpośredniego wywołania modelu, np. margin(model(wektor)).")
            call = self.call(active, depth + 1)
            self.expect(")")
            return self.node("margin", call)
        if self.token == "ngrams" and self.peek() == "(" and "ngrams" not in self.sizes and "ngrams" not in fns:
            self.advance()
            self.expect("(")
            vec = self.expression(active, depth + 1)
            if self.plan.type(vec).kind != "vector":
                self.error("ngrams wymaga wektora bajtów.")
            self.expect(",")
            buckets = self.bounded_literal("Liczba kubełków ngrams", 8, MAX_SIZE)
            self.expect(")")
            return self._index_vector(self.node("ngrams", vec, buckets))
        if (self.token in ("overlap", "trim_prefix") and self.peek() == "("
                and self.token not in self.sizes and self.token not in fns):
            op = self.token
            self.advance()
            self.expect("(")
            a = self.expression(active, depth + 1)
            self.expect(",")
            b = self.expression(active, depth + 1)
            self.expect(")")
            if self.plan.type(a).kind != "vector" or self.plan.type(b).kind != "vector":
                self.error(f"{op} wymaga dwóch wektorów bajtów.")
            return self._index_vector(self.node(op, a, b))
        if self.token in self.sizes:
            return self.node("label", self.call(active, depth))
        if (self.token in REDUCTIONS or self.token == "len") and self.peek() == "(":
            return self.reduction(active, depth)
        if self.token in self.locals:
            x = self.locals[self.token]
            self.advance()
            return self._index_vector(x)
        self.error(f"Oczekiwano wyrażenia ramki. Nieznana nazwa lub symbol {self.token!r}.")

    def expression(self, active, depth=0, minimum=1):
        return self._expression(active, depth, minimum)

    def operands(self, op, left, right):
        return left, right

    def _expression(self, active, depth, minimum=1):
        # Nawias i prawa strona operatora mogą nieść typ pola record aż do
        # porównania. Dopiero całe expression musi dać gotowy węzeł IR.
        if depth > 64:
            self.error("Za głęboko zagnieżdżone wyrażenie ramki.")
        left = self.atom(active, depth)
        while PRIORITY.get(self.token, 0) >= minimum:
            op = self.token
            self.advance()
            guard = active
            if op in ("&&", "||"):
                self.boolean(left)
                guard = self.both(active, left if op == "&&" else self.negate(left))
            right = self._expression(guard, depth + 1, PRIORITY[op] + 1)
            left, right = self.operands(op, left, right)
            if op in ("/", "%"):
                zero = self.node("==", right, self.const(0))
                self.failure = self.node("or", self.failure, self.both(active, zero))
            left = self.node({"&&": "and", "||": "or"}.get(op, op), left, right)
        return left

    def boolean(self, ref):
        if self.plan.type(ref) != BOOL:
            self.error("Oczekiwano warunku bool w ramce.")

    def local(self):
        if self.token in self.locals or self.token == self.row or self.token in self.sizes:
            self.error(f"Zajęta nazwa {self.token!r} w ramce.")
        return self.identifier()

    def declare(self, active):
        if self.accept("("):
            name = self.local()
            self.expect(",")
            score = self.local()
            if score == name:
                self.error("Użyj różnych nazw dla klasy i oceny.")
            self.expect(")")
            self.expect("=")
            call = self.call(active, 0)
            self.locals[name] = self.node("label", call)
            self.locals[score] = self.node("score", call)
        else:
            name = self.local()
            target = None
            if self.accept(":"):
                target = self.array_type() if self.accept("[") else self.declared_type()
            self.expect("=")
            x = self.expression(active)
            t = self.plan.type(x)
            if isinstance(target, ArrayType):
                if target.element != (0, 255) or t.kind != "vector" or target.size != t.width:
                    self.error(f"Niezgodny typ lub długość wektora {name!r}.")
            elif target == "bool":
                self.boolean(x)
            elif target and (t.kind != "int" or t.low < target[0] or t.high > target[1]):
                self.error(f"Wartość nie mieści się w typie zmiennej {name!r}.")
            self.locals[name] = x

    def display(self, active):
        if self.token.startswith('"'):
            try:
                raw = json.loads(self.token).encode("utf-8")
            except ValueError:
                self.error("Niepoprawny napis UTF-8.")
            if len(raw) > self.plan.output:
                self.error(f"Tekst wymaga {len(raw)} bajtów. Zwiększ output.")
            self.advance()
            return [(self.const(b), self.true) for b in raw]
        x = self.expression(active)
        t = self.plan.type(x)
        if t.kind != "int":
            self.error("print wymaga napisu lub liczby.")
        sign = None
        if t.low < 0:
            sign = self.node("<", x, self.const(0))
            x = self.node("abs", x)
        digits = len(str(self.plan.type(x).high))
        result = []
        for exponent in range(digits - 1, -1, -1):
            live = self.true if not exponent else self.node(">=", x, self.const(10**exponent))
            result.append((self.node("digit", x, exponent), live))
        if sign is not None:
            minus = self.const(45)
            if len(str(-t.low)) < digits:
                # Np. −1…254 ma szerokość 3. Znak i pierwsza cyfra nie występują razem.
                digit, live = result[0]
                result[0] = (self.select(sign, minus, digit), self.node("or", sign, live))
            else:
                result.insert(0, (minus, sign))
        return result

    def extra_statement(self, active, depth):
        self.error(f"Instrukcja {self.token!r} jest niedozwolona w ramce. "
                   "Dla pętli, stanu i uczenia użyj programu sekwencyjnego.")

    def block(self, active, depth=0, *, single_if=False):
        if depth > 48:
            self.error("Zbyt głębokie zagnieżdżenie warunków ramki.")
        if not single_if:
            self.expect("{")
        outer = self.locals
        self.locals = outer.copy()
        slots = []
        while self.token and self.token != "}":
            start = self.pos
            if self.accept("let"):
                self.declare(active)
            elif self.accept("print"):
                slots.extend(self.display(active))
            elif self.accept("if"):
                cond = self.expression(active)
                self.boolean(cond)
                left = self.block(self.both(active, cond), depth + 1)
                right = []
                if self.accept("else"):
                    right = self.block(self.both(active, self.negate(cond)), depth + 1,
                                       single_if=self.token == "if")
                for i in range(max(len(left), len(right))):
                    a, b = left[i] if i < len(left) else (self.const(0), self.false)
                    c, d = right[i] if i < len(right) else (self.const(0), self.false)
                    slots.append((self.select(cond, a, c), self.select(cond, b, d)))
            else:
                slots.extend(self.extra_statement(active, depth))
            if len(slots) > self.plan.output:
                self.error(f"Możliwa odpowiedź wymaga {len(slots)} bajtów. Zwiększ output.", start)
            if single_if:
                break
            self.accept(";")
        if not single_if:
            self.expect("}")
        self.locals = outer
        return slots

    def parse(self):
        slots = self.block(self.true)
        self.accept(";")
        if self.token:
            self.error("Po deklaracji frame nie umieszczaj kolejnych instrukcji.")
        self.plan.finish(slots, self.failure)
        return self.plan


def _prepare(source, base_dir, precision, checking, *, trained=None, warnings=None):
    from aim_lang.core.training import fit, load_datasets

    def warn(pos, message):
        text = source_message(source, pos, f"Ostrzeżenie: {message}")
        if warnings is not None and text not in warnings:
            warnings.append(text)

    policies = {}
    funcs, script, declarations, groups, training = split_program(
        source, base_dir=base_dir, warn=warn, policies=policies)
    for fn in funcs.values():
        raise source_error(source, fn.position, "Ramki nie obsługują funkcji fn ani ukrytych efektów.")
    for _, pos in groups.values():
        raise source_error(source, pos, "W ramce użyj pojedynczych klasyfikatorów bez ensemble.")
    if len(declarations) > 64:
        raise CompileError("W ramce można użyć do 64 modeli.")
    base = Path(base_dir)
    sizes, networks, contracts = {}, {}, {}
    for name, (spec, pos) in declarations.items():
        if name in REDUCTIONS:
            warn(pos, f"Model {name!r} zasłania wbudowaną funkcję {name} ramki. Zmień jego nazwę.")
        if policies.get(name) == "adaptive":
            raise source_error(source, pos, "Deklaracja adaptive jest niedozwolona w ramce.")
        if isinstance(spec, tuple):
            if name not in training:
                raise source_error(source, pos, f"Brakuje bloku train dla modelu {name!r}.")
            sizes[name] = spec
        else:
            try:
                layers, contracts[name] = _load_layers(base / spec)
            except (OSError, ValueError) as error:
                raise source_error(source, pos, f"Model {name!r}: {error}") from error
            sizes[name] = (layers[0][0].shape[1], *(w.shape[0] for w, _ in layers))
            networks[name] = layers
    plan = Parser(source, script, sizes, precision, warn=warn).parse()
    plan.encode({})  # Limit opisu obowiązuje przy zapisie, zgłoś go przed treningiem.
    for name, config in training.items():
        if name not in sizes or name in networks:
            raise source_error(source, config.position, "Trening wymaga lokalnej deklaracji modelu.")
        path = base / config.data
        validation = base / config.validate if config.validate else None
        try:
            if checking:
                _, _, contracts[name] = load_datasets(path, sizes[name], validation, classes=config.classes,
                                                      text_ngrams=config.text_ngrams)
                continue
            result = fit(path, sizes[name], epochs=config.epochs, seed=config.seed,
                         learning_rate=config.learning_rate, validation=validation, classes=config.classes,
                         weights=config.weights, text_ngrams=config.text_ngrams)
            if trained is not None:
                trained[name] = result
            networks[name] = result.layers
            contracts[name] = result.contract
        except (OSError, ValueError) as error:
            raise source_error(source, config.position, f"Trening {name!r}: {error}") from error
    entries = []
    tensors = {}
    for i, name in enumerate(sizes):
        schema = contracts[name]
        entries.append({"name": name, "index": i, "policy": policies.get(name, "replaceable"),
                        "schema": schema.describe() if schema else None})
        if not checking:
            for j, (w, bias) in enumerate(networks[name]):
                tensors[f"model.{i}.layers.{j}.weight"] = np.ascontiguousarray(w)
                tensors[f"model.{i}.layers.{j}.bias"] = np.ascontiguousarray(bias)
    if entries:
        tensors[KEY] = encode(version=2, models=entries)
    info = plan.manifest({e["name"]: {k: v for k, v in e.items() if k != "name"} for e in entries})
    return plan, tensors, info


def frame_dependencies(source, base_dir="."):
    """Wykryj zależności także pośrednie przed zapisaniem pary modeli."""
    paths = set()
    _, _, declarations, _, training = split_program(source, base_dir=base_dir, dependencies=paths)
    base = Path(base_dir)
    for spec, _ in declarations.values():
        if isinstance(spec, str):
            paths.add((base / spec).resolve())
    for config in training.values():
        for spec in (config.data, config.validate):
            if spec:
                paths.add((base / spec).resolve())
    return paths


def check_frames(source, base_dir=".", *, precision="f64", warnings=None):
    """Sprawdź kod, parametry i dane treningowe bez uczenia ani zapisywania plików."""
    return json.loads(json.dumps(_prepare(source, base_dir, precision, True, warnings=warnings)[2]))


def compile_frames(source, base_dir=".", *, precision="f64", trained=None, warnings=None):
    """Skompiluj niezależne rekordy do dwóch samodzielnych modeli w pamięci."""
    from .onnx_graph import export

    plan, tensors, info = _prepare(source, base_dir, precision, False, trained=trained, warnings=warnings)
    plan.encode(tensors)
    metadata = {"aim.format": "4", "aim.kind": "frames",
                "aim.frames": json.dumps(info, ensure_ascii=False, separators=(",", ":"))}
    return save_tensors(tensors, metadata), export(plan, tensors, info, metadata)
