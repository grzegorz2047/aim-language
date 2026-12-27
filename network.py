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
class AddBit:
    inputs: tuple[Test, Test, Test]
    target: int
    carry: int


@dataclass(frozen=True)
class DecimalStart:
    digits: tuple[int, ...]  # indeksy stanu od jedności do najwyższej pozycji
    bits: int


@dataclass(frozen=True)
class DecimalOutput:
    digits: tuple[int, ...]
    index: int


MAX_WIDTH = 2048


def weights(ops, initial):
    # h = [jedna aktywna pozycja w programie, bity i cyfry robocze].
    n = len(ops)
    H = n + len(initial)
    gates = []
    connections = []

    def relu(steps, terms, bias=0, bound=1):
        # Poza wybranymi krokami odejmij maksymalną możliwą wartość.
        # Dzięki temu ten sam neuron może obsłużyć wiele kolejnych kroków.
        row = [(p, bound) for p in steps]
        row.extend(terms)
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
        connections.append((unit, output, weight))

    def add_bit(pc, op):
        # s = a + b + przeniesienie. Dla s = 0..3 przeniesienie wyjściowe
        # to ReLU(s-1) - ReLU(s-2), a bit wyniku to s - 2*przeniesienie.
        terms = []
        bias = 0
        for wire in op.inputs:
            if wire.kind == "true":
                bias += int(not wire.invert)
            else:
                address = n + wire.value if wire.kind == "flag" else H + wire.value
                terms.append((address, -1 if wire.invert else 1))
                bias += int(wire.invert)
        for target in (op.target, op.carry):
            connect(gate(pc, Test("flag", target)), n + target, -1)
        connect(relu([pc], terms, bias, 3), n + op.target)
        for threshold, sign in ((1, 1), (2, -1)):
            unit = relu([pc], terms, bias - threshold, 3)
            connect(unit, n + op.carry, sign)
            connect(unit, n + op.target, -2 * sign)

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
        if isinstance(op, AddBit):
            connect(pc, pc + 1)
            add_bit(pc, op)
        elif isinstance(op, DecimalStart):
            connect(pc, pc + 1)
            decimal_start(pc, op)
        elif isinstance(op, DecimalOutput):
            connect(pc, pc + 1)
            decimal_output(pc, op)
        elif op.kind == "halt":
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
    h0 = np.zeros(H, dtype=np.float32)
    h0[0] = 1
    h0[n:] = initial
    W = np.zeros((H + 9, R), dtype=np.float32)
    np.fill_diagonal(W[:H], 1)
    b = np.zeros(R, dtype=np.float32)
    for neuron, (row, bias) in enumerate(gates, H):
        b[neuron] = bias
        for index, weight in row:
            W[index, neuron] += weight
    V = np.zeros((R, H + 11), dtype=np.float32)
    for neuron, output, weight in connections:
        V[neuron, output] += weight
    return {"h0": h0, "W": W, "b": b, "V": V}
