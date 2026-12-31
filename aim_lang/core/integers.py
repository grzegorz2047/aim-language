"""Statyczne zakresy i kompilacja liczb całkowitych do kroków sieci AIM."""

from dataclasses import dataclass, replace

from .network import AddBit, ByteStart, DecimalOutput, DecimalStart, Digit, Op, SubtractDigit, Test


ZERO = Test("true", invert=True)
ONE = Test("true")


def width_for(low, high):
    if low >= 0:
        return max(1, high.bit_length())
    return 1 + max(1, (~low).bit_length(), max(high, 0).bit_length())


def bounds(width, signed):
    if signed:
        half = 1 << (width - 1)
        return -half, half - 1
    return 0, (1 << width) - 1


@dataclass(frozen=True)
class Value:
    # Bity w kolejności od najmłodszego. Zakres bywa węższy od pełnego typu.
    bits: tuple[Test, ...]
    low: int
    high: int

    def bit(self, i):
        if i < len(self.bits):
            return self.bits[i]
        return self.bits[-1] if self.low < 0 else ZERO

    @classmethod
    def literal(cls, value):
        bits = tuple(ONE if value & (1 << i) else ZERO
                     for i in range(width_for(value, value)))
        return cls(bits, value, value)


BYTE = Value(tuple(Test("bit", i) for i in range(8)), 0, 255)


class Integers:
    def __init__(self, ops, initial):
        self.ops = ops
        self.initial = initial

    def allocate(self, count):
        start = len(self.initial)
        self.initial.extend([0] * count)
        return tuple(range(start, start + count))

    def register(self, low, high):
        slots = self.allocate(width_for(low, high))
        return Value(tuple(Test("flag", i) for i in slots), low, high)

    def store(self, variable, value, *, first=False):
        for i, dest in enumerate(variable.bits):
            wire = value.bit(i)
            if first and wire.kind == "true":
                self.initial[dest.value] = int(not wire.invert)
            else:
                self.ops.append(Op("set", dest.value, wire))

    def calculate(self, left, operator, right):
        subtract = operator == "-"
        if subtract:
            low, high = left.low - right.high, left.high - right.low
        else:
            low, high = left.low + right.low, left.high + right.high
        out = self.register(low, high)
        self._adder(left, right, out, subtract)
        return out

    def byte_operation(self, left, operator, right):
        """Dokładne obliczenia bez znaku po sprawdzeniu obu zakresów 0…255."""
        if operator == "*":
            out = self.register(left.low * right.low, left.high * right.high)
        elif operator == "/":
            out = self.register(left.low // right.high if right.high else 0,
                                left.high // max(1, right.low))
        else:
            out = self.register(0, min(left.high, max(0, right.high - 1)))
        slot, = self.allocate(1)
        a = tuple(left.bit(i) for i in range(8))
        b = tuple(right.bit(i) for i in range(8))
        self.ops.append(ByteStart(slot, a, b, operator != "*"))
        if operator != "*":
            # Dzielenie pisemne od najstarszego bitu. Po ósmym kroku w rejestrze
            # zostaje reszta. Przy modulo nie potrzeba bitów ilorazu.
            for i in reversed(range(8)):
                dest = out.bits[i].value if operator == "/" and i < len(out.bits) else None
                self.ops.append(Digit(slot, i, dest, b))
                self.ops.append(SubtractDigit(slot, i, b))
        if operator != "/":
            for i in reversed(range(len(out.bits))):
                self.ops.append(Digit(slot, i, out.bits[i].value))
                self.ops.append(SubtractDigit(slot, i))
        return out

    def _adder(self, left, right, out, subtract):
        # A - B w kodzie uzupełnień do dwóch to A + (~B) + 1.
        carry, = self.allocate(1)
        incoming = ONE if subtract else ZERO
        for i, dest in enumerate(out.bits):
            b = right.bit(i)
            if subtract:
                b = replace(b, invert=not b.invert)
            self.ops.append(AddBit((left.bit(i), b, incoming), dest.value, carry))
            incoming = Test("flag", carry)

    def compare(self, left, operator, right):
        if operator in (">", "<="):
            left, right = right, left
        delta = self.calculate(left, "-", right)
        if operator in ("==", "!="):
            return Test("zero", tuple(b.value for b in delta.bits), operator == "!=")
        sign = delta.bits[-1] if delta.low < 0 else ZERO
        return replace(sign, invert=not sign.invert) if operator in ("<=", ">=") else sign

    def decimal(self, value):
        # Konwersja do cyfr jest częścią wag. Oba wykonawcy zwracają gotowe bajty.
        if value.low < 0:
            magnitude = self.register(*bounds(len(value.bits), False))
            positive = Op("branch", test=value.bits[-1])
            self.ops.append(positive)
            self.ops.append(Op("emit", ord("-")))
            self._adder(Value.literal(0), value, magnitude, True)
            done = Op("jump")
            self.ops.append(done)
            positive.arg = len(self.ops)
            self.store(magnitude, value)
            done.arg = len(self.ops)
            value = magnitude
        digits = self.allocate(len(str(value.high)))
        self.ops.append(DecimalStart(digits, len(value.bits)))
        for bit in reversed(value.bits):
            self.ops.append(Op("shift", digits[0], bit))
        for index in reversed(range(len(digits))):
            self.ops.append(DecimalOutput(digits, index))
