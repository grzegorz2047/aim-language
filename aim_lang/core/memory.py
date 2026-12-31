"""Tablice o stałej długości. Pamięć każdej komórki jest częścią stanu modelu."""

from .integers import Value, width_for
from .network import Access, CompileError, MAX_WIDTH, Op, Test


class Array:
    def __init__(self, math, element_type, size):
        self.math = math
        self.element_type = element_type
        self.width = 1 if element_type == "bool" else width_for(*element_type)
        if len(math.initial) + len(math.ops) + self.width * size >= MAX_WIDTH:
            raise CompileError(f"Tablica przekracza rozmiar modelu ({MAX_WIDTH} neuronów).")
        self.cells = tuple(math.allocate(self.width) for _ in range(size))

    def _value(self, slots):
        bits = tuple(Test("flag", i) for i in slots)
        if self.element_type == "bool":
            return bits[0]
        return Value(bits, *self.element_type)

    def _reachable(self, index):
        # Wąski indeks nie może wybierać dwóch komórek o tych samych młodszych
        # bitach. Dla typu ze znakiem wyklucz też kody liczb ujemnych.
        return self.cells[:max(0, index.high + 1)]

    def read(self, index):
        if isinstance(index, int):
            return self._value(self.cells[index])
        dest = self.math.allocate(self.width)
        self.math.ops.append(Access(index.bits, self._reachable(index), dest=dest))
        return self._value(dest)

    def write(self, index, value, *, first=False):
        if isinstance(index, int):
            target = self._value(self.cells[index])
            if self.element_type != "bool":
                self.math.store(target, value, first=first)
            elif first and value.kind == "true":
                self.math.initial[target.value] = int(not value.invert)
            else:
                self.math.ops.append(Op("set", target.value, value))
            return

        if self.element_type == "bool":
            # Złożony warunek oblicz raz przed wyborem komórki do zapisu.
            if value.kind != "true" and (value.kind != "flag" or value.invert):
                slot, = self.math.allocate(1)
                self.math.ops.append(Op("set", slot, value))
                value = Test("flag", slot)
            source = (value,)
        else:
            source = tuple(value.bit(i) for i in range(self.width))
        self.math.ops.append(Access(index.bits, self._reachable(index), source=source))
