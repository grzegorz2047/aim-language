"""Acykliczny plan operacji ramek AIM i jego wykonawca NumPy, bez parsera."""
from dataclasses import dataclass
from functools import partial
import json

import numpy as np

from aim_lang.core.contracts import KEY, decode, program_entries
from aim_lang.core.runtime import read_layers


PLAN = "frame.plan"
MAX_SIZE = 256
MAX_BATCH = 65536
MAX_OPS = 4096
MAX_BYTES = 256 * 1024**2
LIMIT = 2**31 - 1
REDUCTIONS = {"min", "max", "argmin", "argmax", "sum", "count", "masked_sum"}
BINARY = {
    "+": np.add, "-": np.subtract, "*": np.multiply,
    "==": np.equal, "!=": np.not_equal, ">": np.greater, "<": np.less,
    ">=": np.greater_equal, "<=": np.less_equal,
    "and": np.logical_and, "or": np.logical_or,
}


def require(ok, message="Niepoprawne połączenie w planie ramki."):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Type:
    kind: str
    low: int
    high: int

    @property
    def width(self):
        # Dla niezmiennego widoku ramki przechowujemy zakres kolumn [low, high).
        require(self.kind == "vector", "Oczekiwano ramki lub wycinka bajtów.")
        return self.high - self.low


BOOL = Type("bool", 0, 1)
BYTE = Type("int", 0, 255)


def number(low, high):
    require(-LIMIT <= low <= high <= LIMIT, "Wynik wykracza poza zakres liczb ramki ±2147483647.")
    return Type("int", low, high)


def byte(t):
    return t.kind == "int" and 0 <= t.low <= t.high <= 255


class Plan:
    """Każdy węzeł ma jeden numer. Argumenty wskazują wyłącznie wstecz."""

    def __init__(self, width, output, sizes, precision, *, version=1):
        require(type(version) is int and version in (1, 2, 3))
        self.version = version
        for size, limit in ((width, 4096 if version >= 2 else MAX_SIZE), (output, MAX_SIZE)):
            require(type(size) is int and 1 <= size <= limit, f"Wymiar ramki musi wynosić 1…{limit}.")
        require(precision in ("f32", "f64"), "Wybierz precyzję f32 albo f64.")
        self.width = width
        self.output = output
        self.sizes = sizes
        self.precision = precision
        self.ops = []
        self.types = []
        self.cache = {}
        self.slots = []
        self.failure = None

    def type(self, ref):
        require(type(ref) is int and 0 <= ref < len(self.types))
        return self.types[ref]

    def _infer(self, op, args):
        if op == "const":
            require(len(args) == 1 and type(args[0]) is int)
            return number(args[0], args[0])
        if op in ("true", "false"):
            require(not args)
            return BOOL
        if op == "vector":
            require(len(args) == 2 and all(type(i) is int for i in args)
                    and 0 <= args[0] <= args[1] <= self.width, "Wycinek poza zakresem ramki.")
            return Type("vector", *args)
        if op in REDUCTIONS:
            if not args and op in ("min", "max"):
                return BYTE  # Skrócony zapis redukcji całej ramki w AIM 4.0.
            arity = {"masked_sum": (2,), "count": (1, 2)}.get(op, (1,))
            require(len(args) in arity, f"Niepoprawna liczba argumentów funkcji {op}.")
            width = self.type(args[0]).width
            if op == "masked_sum":
                require(self.type(args[1]).width == width, "Maska i dane muszą mieć równą długość.")
            if op == "count":
                require(len(args) == 1 or byte(self.type(args[1])), "count wymaga wartości 0…255.")
                return number(0, width)
            if op in ("sum", "masked_sum"):
                return number(0, 255 * width)
            if op in ("argmin", "argmax"):
                return number(0, width - 1) if width else number(-1, -1)
            return BYTE if width else number(0, 0)
        if op == "field":
            require(len(args) == 1 and type(args[0]) is int and 0 <= args[0] < self.width,
                    "Indeks poza szerokością ramki.")
            return BYTE
        if op == "call":
            require(args and isinstance(args[0], str) and args[0] in self.sizes,
                    "Nieznany klasyfikator w planie ramki.")
            sizes = self.sizes[args[0]]
            inputs = args[1:]
            if not inputs:
                require(sizes[0] == self.width, "Wektor ramki ma inną długość niż wejście modelu.")
            elif len(inputs) == 1 and self.type(inputs[0]).kind == "vector":
                require(self.type(inputs[0]).width == sizes[0],
                        "Wycinek ma inną długość niż wejście modelu.")
            else:
                require(len(inputs) == sizes[0] and all(byte(self.type(i)) for i in inputs),
                        f"Model wymaga {sizes[0]} argumentów z zakresu 0…255.")
            return Type("logits", 0, sizes[-1] - 1)
        if op in ("label", "score", "not", "abs"):
            require(len(args) == 1)
            a = self.type(args[0])
            if op in ("label", "score"):
                require(a.kind == "logits")
                return number(0, 100 if op == "score" else a.high)
            if op == "not":
                require(a == BOOL, "Negacja wymaga bool.")
                return BOOL
            require(a.kind == "int")
            return number(0, max(abs(a.low), abs(a.high)))
        if op == "select":
            require(len(args) == 3 and self.type(args[0]) == BOOL)
            a, b = map(self.type, args[1:])
            require(a.kind == b.kind and a.kind in ("int", "bool"))
            # Scalar min/max lower to an existing comparison and selection.
            # For instance min(u16, 255) is safe to emit as a byte.
            op_test, *operands = self.ops[args[0]]
            if tuple(operands) == args[1:] and op_test in ("<", ">"):
                choose = min if op_test == "<" else max
                return number(choose(a.low, b.low), choose(a.high, b.high))
            return BOOL if a == BOOL else number(min(a.low, b.low), max(a.high, b.high))
        if op == "bound":
            require(self.version == 3 and len(args) == 3)
            ref, low, high = args
            x = self.type(ref)
            require(x.kind == "int" and type(low) is int and type(high) is int
                    and x.low <= low <= high <= x.high, "Błędny zakres pola modelu.")
            return number(low, high)
        if op == "digit":
            require(len(args) == 2 and type(args[1]) is int and 0 <= args[1] <= 9)
            x = self.type(args[0])
            require(x.kind == "int" and x.low >= 0)
            return number(48, 57)
        require(len(args) == 2)
        a, b = map(self.type, args)
        if op in ("and", "or"):
            require(a == b == BOOL, "Warunek logiczny wymaga dwóch wartości bool.")
            return BOOL
        require(a.kind == b.kind == "int", "Działanie wymaga dwóch liczb.")
        if op == "+":
            return number(a.low + b.low, a.high + b.high)
        if op == "-":
            return number(a.low - b.high, a.high - b.low)
        if op in ("*", "/", "%"):
            if self.version >= 2:
                require(a.low >= 0 and b.low >= 0, f"Operator {op} wymaga nieujemnych liczb.")
            else:
                require(byte(a) and byte(b), f"Operator {op} wymaga argumentów z zakresu 0…255.")
            if op == "*":
                return number(a.low * b.low, a.high * b.high)
            if op == "/":
                return number(0, a.high // max(1, b.low))
            return number(0, min(a.high, max(0, b.high - 1)))
        require(op in ("==", "!=", ">", "<", ">=", "<="), "Nieznany operator ramki.")
        return BOOL

    def node(self, op, *args):
        key = (op, *args)
        if key in self.cache:
            return self.cache[key]
        require(len(self.ops) < MAX_OPS, "Ramka przekracza 4096 operacji.")
        result = self._infer(op, args)
        index = len(self.ops)
        self.types.append(result)
        self.ops.append(key)
        self.cache[key] = index
        return index

    def finish(self, slots, failure):
        require(isinstance(slots, list) and len(slots) <= self.output, "Przekroczono limit output.")
        for pair in slots:
            require(isinstance(pair, (list, tuple)) and len(pair) == 2)
            require(byte(self.type(pair[0])) and self.type(pair[1]) == BOOL)
        require(self.type(failure) == BOOL)
        self.slots, self.failure = slots, failure

    def max_batch(self):
        # Bufory wynikowe, kolumny DAG i górna granica rozmiaru warstw pośrednich.
        units = 16 + self.width + 10 * self.output + len(self.ops)
        for op, *args in self.ops:
            if op == "call":
                sizes = self.sizes[args[0]]
                units += sum(sizes) + 4 * max(sizes)
            elif op == "vector":
                units += args[1] - args[0]
            elif op in ("count", "masked_sum"):
                units += 2 * self.type(args[0]).width
        return min(MAX_BATCH, MAX_BYTES // (8 * units))

    def manifest(self, models):
        limit = self.max_batch()
        require(limit >= 1, "Przekroczono budżet pamięci nawet dla jednego wiersza.")
        return {"width": self.width, "output": self.output, "precision": self.precision,
                "max_batch": limit, "models": models}

    def encode(self, tensors):
        ops = []
        for i, step in enumerate(self.ops):
            if step[0] == "const":
                tensors[f"frame.c.{i}"] = np.array([step[1]], np.int64)
                step = ("const",)
            ops.append(step)
        spec = {"version": self.version, "width": self.width, "output": self.output, "ops": ops,
                "slots": self.slots, "failure": self.failure, "precision": self.precision}
        data = json.dumps(spec, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        require(len(data) <= 1024**2, "Opis ramki przekracza 1 MiB.")
        tensors[PLAN] = np.frombuffer(data, np.uint8)


def _networks(tensors, used):
    models, sizes, networks = {}, {}, {}
    if KEY in tensors:
        used.add(KEY)
        contract = tensors[KEY]
        require(contract.ndim == 1 and contract.dtype == np.uint8 and contract.size <= 8 * 1024**2)
        entries = program_entries(decode(contract))
        require(len(entries) <= 64, "Za wiele modeli w ramce.")
        for index, (name, (prefix, spec, policy)) in enumerate(entries.items()):
            require(prefix == f"model.{index}." and policy in ("immutable", "replaceable"),
                    "Niepoprawny indeks lub polityka modelu ramki.")
            params = {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}
            used.update(prefix + k for k in params)
            layers = read_layers(params)
            networks[name] = layers
            sizes[name] = (layers[0][0].shape[1], *(w.shape[0] for w, _ in layers))
            if spec:
                spec.check_shape(sizes[name][0], sizes[name][-1])
            models[name] = {"index": index, "policy": policy, "schema": spec.describe() if spec else None}
    return models, sizes, networks


def _unique(items):
    result = dict(items)
    require(len(items) == len(result), "Powtórzone pole w planie ramki.")
    return result


def decode_plan(tensors):
    """Przed wykonaniem jeszcze raz sprawdź typy, limity, adresy i dostępne parametry."""
    require(isinstance(tensors, dict) and PLAN in tensors and
            all(isinstance(k, str) and isinstance(v, np.ndarray) for k, v in tensors.items()),
            "Oczekiwano tensorów ramki AIM.")
    raw = tensors[PLAN]
    require(raw.ndim == 1 and raw.dtype == np.uint8 and raw.size <= 1024**2,
            "Niepoprawny zapis frame.plan.")
    try:
        spec = json.loads(raw.tobytes().decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as error:
        raise ValueError("Niepoprawny JSON ramki.") from error
    require(isinstance(spec, dict) and set(spec) ==
            {"version", "width", "output", "ops", "slots", "failure", "precision"}
            and type(spec["version"]) is int and spec["version"] in (1, 2, 3)
            and isinstance(spec["ops"], list) and len(spec["ops"]) <= MAX_OPS,
            "Nieznana wersja lub postać planu ramki.")
    used = {PLAN}
    models, sizes, networks = _networks(tensors, used)
    plan = Plan(spec["width"], spec["output"], sizes, spec["precision"], version=spec["version"])
    for i, row in enumerate(spec["ops"]):
        require(isinstance(row, list) and row and isinstance(row[0], str) and len(row) <= 258)
        op, *args = row
        if op == "const":
            key = f"frame.c.{i}"
            require(not args and key in tensors and tensors[key].shape == (1,)
                    and tensors[key].dtype == np.int64, "Błędny tensor stałej ramki.")
            args.append(int(tensors[key][0]))
            used.add(key)
        if op == "call":
            require(args and isinstance(args[0], str))
        require(all(type(x) is int for x in args[int(op == "call"):]))
        require(plan.node(op, *args) == i, "Powtórzona operacja ramki.")
    plan.finish(spec["slots"], spec["failure"])
    require(used == tensors.keys(), "Nadmiarowe tensory ramki.")
    return plan, networks, plan.manifest(models)


def validate_frames(tensors):
    """Odtwórz pola aim.frames z otwartych połączeń i wag."""
    return json.loads(json.dumps(decode_plan(tensors)[2]))


def logits(layers, values, precision):
    dtype = np.float64 if precision == "f64" else np.float32
    for i, (w, bias) in enumerate(layers):
        if i:
            values = np.maximum(0, values)
        # Zapis warstw jest zawsze float32, wybrana precyzja dotyczy akumulacji.
        values, w = values.astype(dtype, copy=False), w.astype(dtype, copy=False)
        if precision == "f32":
            # Wspólny iloczyn partii sumuje wiersze w kolejności zależnej od ich pozycji.
            # Osobny iloczyn W @ x daje te same bity logitów przy każdym podziale danych.
            total = np.matmul(w, values[:, :, None])[:, :, 0]
        else:
            total = values @ w.T
        values = (total + bias).astype(np.float32, copy=False)
    return values


def _reduce(op, x, other):
    if not x.shape[1]:
        missing = -1 if op in ("argmin", "argmax") else 0
        return np.full((len(x), 1), missing, np.int64)
    if op == "count":
        x = x != 0 if other is None else x == other
        op = "sum"
    elif op == "masked_sum":
        x = np.where(other != 0, x, 0)
        op = "sum"
    function = {"sum": np.sum, "min": np.min, "max": np.max,
                "argmin": np.argmin, "argmax": np.argmax}[op]
    return function(x, axis=1, keepdims=True).astype(np.int64, copy=False)


def execute(plan, networks, batch):
    require(isinstance(batch, np.ndarray) and batch.dtype == np.uint8 and
            batch.ndim == 2 and batch.shape[1] == plan.width,
            f"Podaj tablicę uint8 o kształcie [B,{plan.width}].")
    n = len(batch)
    require(n <= plan.max_batch(), "Za duża partia. Podziel ją zgodnie z max_batch.")
    values = []
    invalid = np.zeros(n, np.bool_) if plan.version == 3 else None
    for op, *args in plan.ops:
        if op in ("const", "true", "false"):
            value = args[0] if op == "const" else op == "true"
            value = np.full((n, 1), value, np.int64 if op == "const" else np.bool_)
        elif op == "field":
            value = batch[:, args[0]:args[0]+1].astype(np.int64)
        elif op == "vector":
            value = batch[:, args[0]:args[1]].astype(np.int64)
        elif op in REDUCTIONS:
            x = values[args[0]] if args else batch
            value = _reduce(op, x, values[args[1]] if len(args) == 2 else None)
        elif op == "call":
            x = np.concatenate([values[i] for i in args[1:]], axis=1) if args[1:] else batch
            value = logits(networks[args[0]], x, plan.precision)
        elif op == "label":
            value = np.argmax(values[args[0]], axis=1, keepdims=True).astype(np.int64)
        elif op == "score":
            x = values[args[0]].astype(np.float64)
            total = np.exp(x - x.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)
            value = np.floor((1 / total) * 100 + 0.5).astype(np.int64)
        elif op in BINARY:
            value = BINARY[op](values[args[0]], values[args[1]])
        elif op in ("/", "%"):
            func = np.floor_divide if op == "/" else np.remainder
            value = func(values[args[0]], np.maximum(values[args[1]], 1))
        elif op == "bound":
            ref, low, high = args
            x = values[ref]
            bad = (x < low) | (x > high)
            invalid |= bad[:, 0]
            # Dalsze operacje (np. indeks lub iloczyn) muszą widzieć liczbę w zakresie.
            value = np.where(bad, low, x)
        elif op == "digit":
            value = 48 + values[args[0]] // (10 ** args[1]) % 10
        elif op == "not":
            value = np.logical_not(values[args[0]])
        elif op == "abs":
            value = np.abs(values[args[0]])
        else:
            value = np.where(*(values[i] for i in args))
        values.append(value)

    status = 3 * values[plan.failure][:, 0].astype(np.int64)
    if invalid is not None:
        status[invalid] = 1
    output = np.zeros((n, plan.output), np.uint8)
    length = np.zeros(n, np.int64)
    for code, enabled in plan.slots:
        active = values[enabled][:, 0] & (status == 0)
        output[active, length[active]] = values[code][active, 0]
        length += active
    return output, length, status


def prepare_frames(tensors):
    """Sprawdź połączenia raz i zachowaj zweryfikowany plan dla kolejnych partii."""
    plan, networks, _ = decode_plan(tensors)
    return partial(execute, plan, networks)


def run_frames(tensors, batch):
    return prepare_frames(tensors)(batch)
