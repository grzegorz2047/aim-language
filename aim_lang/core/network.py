"""Zamiana kroków programu AIM na wagi komórki rekurencyjnej."""

from dataclasses import dataclass

import numpy as np


class CompileError(ValueError):
    pass


@dataclass(frozen=True)
class Test:
    kind: str
    value: int | tuple[int, ...] = 0
    invert: bool = False


@dataclass
class Op:
    kind: str
    arg: int = 0  # bajt, numer flagi lub adres skoku
    test: Test | None = None


@dataclass(frozen=True)
class LiteralByte:
    data: bytes
    index: tuple[Test, ...]
    dest: tuple[Test, ...]


@dataclass(frozen=True)
class EmitByte:
    bits: tuple[Test, ...]


@dataclass(frozen=True)
class AddBit:
    inputs: tuple[Test, Test, Test]
    target: int
    carry: int


@dataclass(frozen=True)
class ByteStart:
    slot: int
    left: tuple[Test, ...]
    right: tuple[Test, ...]
    divide: bool


@dataclass(frozen=True)
class Digit:
    slot: int
    shift: int
    target: int | None
    # Pusty dzielnik oznacza odczyt bitu akumulatora (dzielenie przez 1).
    divisor: tuple[Test, ...] = ()


@dataclass(frozen=True)
class SubtractDigit:
    slot: int
    shift: int
    divisor: tuple[Test, ...] = ()


@dataclass(frozen=True)
class DecimalStart:
    digits: tuple[int, ...]  # indeksy stanu od jedności do najwyższej pozycji
    bits: int


@dataclass(frozen=True)
class DecimalOutput:
    digits: tuple[int, ...]
    index: int


@dataclass(frozen=True)
class Access:
    index: tuple[Test, ...]
    cells: tuple[tuple[int, ...], ...]
    # Odczyt zapisuje bity do dest, a zapis pobiera je z source.
    dest: tuple[int, ...] = ()
    source: tuple[Test, ...] = ()


@dataclass(frozen=True)
class Predict:
    name: str
    members: tuple
    inputs: tuple[tuple[Test, ...], ...]
    dest: tuple[int, ...]
    confidence: bool
    target: tuple[Test, ...] = ()


@dataclass(frozen=True)
class LoopCounter:
    slot: int
    limit: int
    reset: bool


@dataclass(frozen=True)
class LoopBack:
    target: int
    guard: int
    limit: int


MAX_STATE = 8192
MAX_WIDTH = 32768
MAX_EDGES = 1_000_000
MAX_DENSE_BYTES = 32 * 1024**2
MAX_ROUTING_BYTES = 32 * 1024**2
LEGACY_WIDTH = 2048
MAX_STEPS_PER_TOKEN = 10_000_000


def step_budget(ops):
    """Górna granica kroków między przesunięciami kursora, także dla pętli zagnieżdżonych."""
    cost = [0]
    checked = False
    for op in ops:
        end = cost[-1] + 1
        if (isinstance(op, Access) or (isinstance(op, ByteStart) and op.divide)
                or isinstance(op, Op) and op.kind == "halt" and op.arg):
            checked = True
        elif isinstance(op, LoopBack):
            checked = True
            # Po K pełnych obrotach ostatnia próba obejmuje tylko warunek i strażnika.
            # Koszty pętli zagnieżdżonych są już uwzględnione w sumach prefiksowych.
            before = cost[op.target]
            iteration = end - before
            last_test = cost[op.guard + 1] - before
            end = before + op.limit * iteration + last_test
        cost.append(end)
    if cost[-1] > MAX_STEPS_PER_TOKEN:
        raise CompileError("Budżet pętli przekracza 10 000 000 kroków na bajt. Zmniejsz limit.")
    return cost[-1] if checked else None


def weights(ops, initial, models=None, *, check_only=False, layout=None, contracts=None,
            policies=None):
    # h = [jedna aktywna pozycja w programie, bity i cyfry robocze].
    n = len(ops)
    H = n + len(initial)
    if H > MAX_STATE:
        raise CompileError(f"Stan wymaga {H} miejsc, limit wynosi {MAX_STATE}.")
    if layout not in (None, "sparse", "dense", "auto"):
        raise CompileError("Wybierz układ dense, sparse lub auto.")
    budget = step_budget(ops)
    # Po jednym połączeniu na przeniesienie każdego elementu stanu przez ReLU.
    edge_count = H
    routing_bytes = 0

    def reserve(count):
        nonlocal edge_count
        edge_count += count
        if edge_count > MAX_EDGES:
            raise CompileError(f"Program przekracza limit {MAX_EDGES} połączeń W i V.")

    gates = []
    connections = []
    # Najpierw wywołania w kolejności programu, później wagi używane tylko w zespołach.
    # Przy wielu wywołaniach jednego modelu wystarczy jedna kopia warstw.
    calls = {op.name: op for op in ops if isinstance(op, Predict)}
    scored = {op.name for op in ops if isinstance(op, Predict) and op.confidence}
    teaching = {op.name: [] for op in ops if isinstance(op, Predict) and op.target}
    networks = dict.fromkeys(alias for op in calls.values() for alias in op.members)
    indices = {name: i for i, name in enumerate(dict.fromkeys([*calls, *networks]))}
    model_inputs, model_tensors = {}, {}
    if contracts or policies:
        from .contracts import KEY, encode

        policies = policies or {}
        protected = any(name in policies for name in indices)
        descriptions = []
        for name, i in indices.items():
            schema = (contracts or {}).get(name)
            if schema is None and name not in policies:
                continue
            entry = {"index": i, "name": name, "schema": schema.describe() if schema else None}
            if protected:
                entry["policy"] = policies.get(name, "replaceable")
            descriptions.append(entry)
        if descriptions:
            model_tensors[KEY] = encode(version=2 if protected else 1, models=descriptions)
    input_width = H + 9
    for name, index in indices.items():
        prefix = f"model.{index}."
        if name in networks:
            layers = () if check_only else models[name]
            for i, (w, bias) in enumerate(layers):
                model_tensors[f"{prefix}layers.{i}.weight"] = w
                model_tensors[f"{prefix}layers.{i}.bias"] = bias
        else:
            ids = [indices[alias] for alias in calls[name].members]
            model_tensors[prefix + "members"] = np.array(ids, dtype=np.int64)
        if name in calls:
            model_inputs[name] = (prefix, input_width, [], [])
            call = calls[name]
            input_width += len(call.dest) - (7 if call.confidence else 0)
            if name in scored:
                model_tensors[prefix + "percent"] = np.array(100.0, dtype=np.float64)
                input_width += 7

    def relu(steps, terms, bias=0, bound=1):
        # Poza wybranymi krokami odejmij maksymalną możliwą wartość.
        # Dzięki temu ten sam neuron może obsłużyć wiele kolejnych kroków.
        if H + len(gates) >= MAX_WIDTH:
            raise CompileError(f"Warstwa przekracza limit {MAX_WIDTH} neuronów.")
        row = [(p, bound) for p in steps]
        row.extend(terms)
        reserve(len(row))
        gates.append((row, bias - bound))
        return H + len(gates) - 1

    def gate(pc, test):
        if test.kind == "true":
            return pc
        if test.kind == "byte":
            terms = [(H + i, 1 if test.value & (1 << i) else -1) for i in range(8)]
            return relu([pc], terms, 1 - test.value.bit_count())
        elif test.kind == "flag":
            return relu([pc], [(n + test.value, 1)])
        elif test.kind == "eof":
            return relu([pc], [(H + 8, 1)])
        elif test.kind == "bit":
            return relu([pc], [(H + test.value, 1)])
        elif test.kind == "zero":
            return relu([pc], [(n + bit, -1) for bit in test.value], 1)
        else:
            raise AssertionError(test.kind)

    def connect(unit, output, weight=1):
        reserve(1)
        connections.append((unit, output, weight))

    def bit_address(wire):
        if wire.kind == "flag":
            return n + wire.value
        if wire.kind == "bit":
            return H + wire.value
        raise AssertionError(wire.kind)

    def feature_bit(wire):
        # Dwa ostatnie miejsca w źródle argumentów to stałe 0 i 1.
        if wire.kind == "true":
            return H + 9 + int(not wire.invert)
        return bit_address(wire)

    def predict(pc, op):
        nonlocal routing_bytes
        routing_bytes += 8 * (1 + 8 * len(op.inputs) + (9 if op.name in teaching else 0))
        if routing_bytes > MAX_ROUTING_BYTES:
            raise CompileError("Adresy wywołań klasyfikatorów przekraczają 32 MiB.")
        _, offset, steps, inputs = model_inputs[op.name]
        steps.append(pc)
        inputs.append([[feature_bit(bit) for bit in arg] for arg in op.inputs])
        if op.name in teaching:
            row = [1, *(feature_bit(bit) for bit in op.target)] if op.target else [0] * 9
            teaching[op.name].append(row)
        # Wynik klasyfikatora trafia do wskazanego rejestru tylko przy tym wywołaniu.
        for i, slot in enumerate(op.dest):
            connect(gate(pc, Test("flag", slot)), n + slot, -1)
            connect(relu([pc], [(offset + i, 1)]), n + slot)
        connect(pc, pc + 1)

    def access(pc, op):
        # Maska wybranej komórki = ReLU(pc - liczba niezgodnych bitów adresu).
        # Brak pasującej komórki zatrzymuje model z kodem 2.
        connect(pc, H + 10, 2)
        for dst in op.dest:
            connect(gate(pc, Test("flag", dst)), n + dst, -1)
        for j, cell in enumerate(op.cells):
            terms = [(bit_address(bit), 1 if j & (1 << i) else -1)
                     for i, bit in enumerate(op.index)]
            bias = 1 - j.bit_count()
            match = relu([pc], terms, bias)
            connect(match, H + 10, -2)
            connect(match, pc + 1)
            for i, slot in enumerate(cell):
                old = relu([pc], terms + [(n + slot, 1)], bias - 1)
                if op.dest:
                    connect(old, n + op.dest[i])
                    continue
                connect(old, n + slot, -1)
                bit = op.source[i]
                if bit.kind == "true":
                    if not bit.invert:
                        connect(match, n + slot)
                else:
                    new = relu([pc], terms + [(bit_address(bit), 1)], bias - 1)
                    connect(new, n + slot)

    def loop_counter(pc, op):
        counter = n + op.slot
        if op.reset:
            clear = relu([pc], [(counter, 1)], bound=op.limit)
            connect(clear, counter, -1)
        else:
            # Warunek jest prawdziwy. Wejdź do ciała co najwyżej limit razy.
            expired = relu([pc], [(counter, 1)], 1 - op.limit)
            connect(pc, counter)
            connect(expired, counter, -1)
            connect(expired, pc + 1, -1)
            connect(expired, H + 10, 3)
        connect(pc, pc + 1)

    def add_bit(pc, op):
        # s = a + b + przeniesienie. Dla s = 0..3 przeniesienie wyjściowe
        # to ReLU(s-1) - ReLU(s-2), a bit wyniku to s - 2*przeniesienie.
        terms = []
        bias = 0
        for wire in op.inputs:
            if wire.kind == "true":
                bias += int(not wire.invert)
            else:
                terms.append((bit_address(wire), -1 if wire.invert else 1))
                bias += int(wire.invert)
        for target in (op.target, op.carry):
            connect(gate(pc, Test("flag", target)), n + target, -1)
        connect(relu([pc], terms, bias, 3), n + op.target)
        for threshold, sign in ((1, 1), (2, -1)):
            unit = relu([pc], terms, bias - threshold, 3)
            connect(unit, n + op.carry, sign)
            connect(unit, n + op.target, -2 * sign)

    def byte_terms(bits):
        terms = []
        bias = 0
        for i, bit in enumerate(bits):
            if bit.kind == "true":
                if not bit.invert:
                    bias += 1 << i
            else:
                terms.append((bit_address(bit), 1 << i))
        return terms, bias

    def byte_start(pc, op):
        # Jeden rejestr na iloczyn lub dzielną. Wyczyść także przy powrocie pętli.
        dst = n + op.slot
        connect(relu([pc], [(dst, 1)], bound=255 if op.divide else 255 * 255), dst, -1)
        connect(pc, pc + 1)
        if op.divide:
            terms, bias = byte_terms(op.left)
            connect(relu([pc], terms, bias, 255), dst)
            terms, bias = byte_terms(op.right)
            zero = relu([pc], [(k, -w) for k, w in terms], 1 - bias)
            connect(zero, pc + 1, -1)
            connect(zero, H + 10, 4)  # status 3, dzielenie przez zero
        else:
            # Suma częściowych iloczynów bitów. Wynik mieści się w 0…65025.
            for i, a in enumerate(op.left):
                for j, b in enumerate(op.right):
                    if any(bit.kind == "true" and bit.invert for bit in (a, b)):
                        continue
                    terms = [(bit_address(bit), 1) for bit in (a, b) if bit.kind != "true"]
                    connect(relu([pc], terms, 1 - len(terms)), dst, 1 << (i + j))

    def digit(pc, op):
        # Dla całkowitego d różnica ReLU(d+1) - ReLU(d) wynosi 1, gdy d >= 0.
        # Przy dzieleniu porównaj resztę z przesuniętym dzielnikiem i pomiń
        # odejmowanie, jeśli dzielnik jest większy od reszty.
        place = 1 << op.shift
        divisor, literal = byte_terms(op.divisor) if op.divisor else ([], 1)
        terms = [(n + op.slot, 1)] + [(k, -w * place) for k, w in divisor]
        bias = -literal * place
        bound = 256 if op.divisor else 255 * 255 + 1 - place
        if op.target is not None:
            connect(gate(pc, Test("flag", op.target)), n + op.target, -1)
        connect(pc, pc + 2)
        for offset, sign in ((1, 1), (0, -1)):
            hit = relu([pc], terms, bias + offset, bound)
            if op.target is not None:
                connect(hit, n + op.target, sign)
            connect(hit, pc + 2, -sign)
            connect(hit, pc + 1, sign)

    def decimal_start(pc, op):
        # Wyzeruj cyfry, potem przy każdym bicie podwajaj wartość dziesiętną.
        # Dla cyfry d >= 5 przenieś 1 do kolejnej pozycji i odejmij 10.
        shifts = range(pc + 1, pc + 1 + op.bits)
        for i, index in enumerate(op.digits):
            dst = n + index
            digit = [(dst, 1)]
            connect(relu([pc], digit, bound=9), dst, -1)
            connect(relu(shifts, digit, bound=9), dst)
            for threshold, sign in ((4, 1), (5, -1)):
                unit = relu(shifts, digit, -threshold, 9)
                connect(unit, dst, -10 * sign)
                if i + 1 < len(op.digits):
                    connect(unit, n + op.digits[i + 1], sign)

    def decimal_output(pc, op):
        # Pomiń zera z lewej. Cyfrę jedności wypisz zawsze.
        if op.index:
            prefix = [(n + i, 1) for i in op.digits[op.index:]]
            emit = [(relu([pc], prefix, -k, 9 * len(prefix)), 1 - 2*k) for k in (0, 1)]
        else:
            emit = [(pc, 1)]
        for unit, sign in emit:
            for offset in (4, 5, 8):  # prefiks ASCII 0x30 i sygnał zapisu
                connect(unit, H + offset, sign)
        # Odcinkami liniowe odwzorowanie d=0..9 na cztery najmłodsze bity.
        digit = [(n + op.digits[op.index], 1)]
        for k in range(9):
            unit = relu([pc], digit, -k, 9)
            for i in range(4):
                prev = (max(0, k - 1) >> i) & 1
                here = (k >> i) & 1
                after = ((k + 1) >> i) & 1
                connect(unit, H + i, after - 2 * here + prev)

    # Pierwsze H neuronów przenosi stan przez ReLU. Rejestry zachowują wartość.
    for flag in range(n, H):
        connect(flag, flag)
    for pc, op in enumerate(ops):
        if isinstance(op, Predict):
            predict(pc, op)
        elif isinstance(op, LiteralByte):
            # Stałe są w połączeniach. Jeden aktywny neuron wybiera bajt,
            # więc długość napisu nie mnoży rozmiaru ciała pętli.
            connect(pc, pc + 1)
            for bit in op.dest:
                connect(gate(pc, bit), n + bit.value, -1)
            for j, byte in enumerate(op.data):
                terms = [(bit_address(bit), 1 if j & (1 << i) else -1)
                         for i, bit in enumerate(op.index)]
                match = relu([pc], terms, 1 - j.bit_count())
                for i, bit in enumerate(op.dest):
                    if byte & (1 << i):
                        connect(match, n + bit.value)
        elif isinstance(op, EmitByte):
            connect(pc, pc + 1)
            connect(pc, H + 8)
            for i, bit in enumerate(op.bits):
                connect(gate(pc, bit), H + i)
        elif isinstance(op, Access):
            access(pc, op)
        elif isinstance(op, LoopCounter):
            loop_counter(pc, op)
        elif isinstance(op, LoopBack):
            connect(pc, op.target)
        elif isinstance(op, AddBit):
            connect(pc, pc + 1)
            add_bit(pc, op)
        elif isinstance(op, ByteStart):
            byte_start(pc, op)
        elif isinstance(op, Digit):
            digit(pc, op)
        elif isinstance(op, SubtractDigit):
            # Oddzielny krok utrzymuje również sumy częściowe w precyzji float32.
            if op.divisor:
                terms, bias = byte_terms(op.divisor)
                unit = relu([pc], terms, bias, 255)
            else:
                unit = pc
            connect(unit, n + op.slot, -(1 << op.shift))
            connect(pc, pc + 1)
        elif isinstance(op, DecimalStart):
            connect(pc, pc + 1)
            decimal_start(pc, op)
        elif isinstance(op, DecimalOutput):
            connect(pc, pc + 1)
            decimal_output(pc, op)
        elif op.kind == "halt":
            connect(pc, H + 10, 1 + op.arg)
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
            if op.kind in ("set", "shift"):
                target = n + op.arg
                if op.kind == "set":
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
    # Do 2048 neuronów zachowaj domyślny układ 1.0, o ile mieści się w budżecie.
    dense_bytes = 4 * (H + R + R * (input_width + H + 11))
    if layout == "dense" and dense_bytes > MAX_DENSE_BYTES:
        raise CompileError("Gęste wagi przekraczają 32 MiB. Użyj --layout sparse.")
    sparse = (layout == "sparse" or
              (layout != "dense" and (R > LEGACY_WIDTH or dense_bytes > MAX_DENSE_BYTES)))
    if check_only:
        return H, R
    h0 = np.zeros(H, dtype=np.float32)
    h0[0] = 1
    h0[n:] = initial
    b = np.zeros(R, dtype=np.float32)
    for neuron, (_, bias) in enumerate(gates, H):
        b[neuron] = bias

    def input_edges():
        for i in range(H):
            yield i, i, 1
        for neuron, (row, _) in enumerate(gates, H):
            for index, coefficient in row:
                yield index, neuron, coefficient

    if sparse:
        from .sparse import from_edges
        tensors = {"h0": h0, "b": b}
        tensors.update(from_edges("W", input_edges()))
        tensors.update(from_edges("V", iter(connections)))
    else:
        W = np.zeros((input_width, R), dtype=np.float32)
        for index, neuron, coefficient in input_edges():
            W[index, neuron] += coefficient
        V = np.zeros((R, H + 11), dtype=np.float32)
        for neuron, output, weight in connections:
            V[neuron, output] += weight
        tensors = {"h0": h0, "W": W, "b": b, "V": V}
    for prefix, _, steps, inputs in model_inputs.values():
        model_tensors[prefix + "steps"] = np.asarray(steps, dtype=np.int64)
        model_tensors[prefix + "inputs"] = np.asarray(inputs, dtype=np.int64)
    for name, rows in teaching.items():
        model_tensors[model_inputs[name][0] + "teach"] = np.asarray(rows, dtype=np.int64)
    tensors.update(model_tensors)
    if budget is not None:
        tensors["steps_per_token"] = np.array(budget, dtype=np.int64)
    return tensors
