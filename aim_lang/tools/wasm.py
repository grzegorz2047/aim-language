"""Plan ramki AIM → mały moduł WebAssembly, bez kompilatora C i zewnętrznych bibliotek.

Moduł nie ma importów. Eksportuje pamięć i run(). Wejście leży pod adresem 0, wyjście pod `at`.
run() zwraca status*65536 + długość. Gdy wynik mógłby zależeć od kolejności dodawania ułamków,
kompilacja kończy się odmową, dlatego przyjęty program daje te same bajty co wykonawca NumPy.
"""
from math import frexp
import struct

import numpy as np

from aim_lang.frames.ir import NORM_LUT, REDUCTIONS

I32, F32, F64 = 0x7F, 0x7D, 0x7C
COMPARE = {"==": 0x46, "!=": 0x47, "<": 0x48, ">": 0x4A, "<=": 0x4C, ">=": 0x4E}
SIMPLE = {"+": 0x6A, "-": 0x6B, "*": 0x6C, "and": 0x71, "or": 0x72, **COMPARE}


def uleb(n):
    out = bytearray()
    while True:
        n, low = n >> 7, n & 127
        out.append(low | (128 if n else 0))
        if not n:
            return bytes(out)


def sleb(n):
    out = bytearray()
    while True:
        low, n = n & 127, n >> 7
        done = (n == 0 and not low & 64) or (n == -1 and low & 64)
        out.append(low | (0 if done else 128))
        if done:
            return bytes(out)


def vec(items):
    return uleb(len(items)) + b"".join(items)


def section(code, body):
    return bytes([code]) + uleb(len(body)) + body


def quantum(a):
    """Najmniejszy wykładnik e, dla którego każda liczba jest wielokrotnością 2**e."""
    best = None
    for x in np.unique(np.abs(a[a != 0]).astype(np.float64)):
        m, e = frexp(float(x))
        n = int(m * 2**53)
        e = e - 53 + (n & -n).bit_length() - 1
        best = e if best is None else min(best, e)
    return 0 if best is None else best


def exact(layers, precision):
    """Czy każda suma iloczynów jest dokładna, a więc niezależna od kolejności i sprzętu?"""
    bits, tiny = (53, -1074) if precision == "f64" else (24, -149)
    step, low, high = 0, np.zeros(layers[0][0].shape[1]), np.full(layers[0][0].shape[1], 255.)
    for w, b in layers:
        w, b = w.astype(np.float64), b.astype(np.float64)
        unit = quantum(w) + step
        size = np.abs(w) @ np.maximum(np.abs(low), np.abs(high))
        # Poza sumą sprawdź oba końce zakresu: znikające iloczyny i przepełnienie float32.
        if (not np.isfinite(size).all() or unit < tiny or (size + np.abs(b)).max() >= 2.0**127
                or size.max() * 1.001 >= 2.0**(bits + unit)):
            return False
        up, down = np.maximum(w, 0), np.minimum(w, 0)
        # Mały zapas obejmuje zaokrąglenie po dodaniu przesunięcia.
        slack = 1e-6 * (size + np.abs(b))
        low, high = up @ low + down @ high + b - slack, up @ high + down @ low + b + slack
        low, high = np.maximum(low, 0), np.maximum(high, 0)
        step = min(unit, quantum(b))
    return True


class Code:
    """Jedna funkcja. Zmienne lokalne mają numery, adresy pamięci są stałe."""

    def __init__(self):
        self.code, self.kinds = bytearray(), []

    def local(self, kind=I32):
        self.kinds.append(kind)
        return len(self.kinds) - 1

    def raw(self, *data):
        self.code += bytes(data)

    def const(self, n):
        self.code += b"\x41" + sleb(n)

    def get(self, i):
        self.code += b"\x20" + uleb(i)

    def set(self, i):
        self.code += b"\x21" + uleb(i)

    def memory(self, op, offset=0):
        self.code += bytes([op, 0]) + uleb(offset)

    def count(self, i, n, body):
        """for (i = 0; i < n; i++), n > 0."""
        self.const(0); self.set(i)
        self.raw(0x03, 0x40)
        body()
        self.get(i); self.const(1); self.raw(0x6A); self.code += b"\x22" + uleb(i)
        self.const(n); self.raw(0x49, 0x0D, 0, 0x0B)


def compile_plan(plan, nets, *, ranker=None):
    """Zwróć moduł i opis pamięci. Argumenty pochodzą z frame_ir.decode_plan."""
    for name, layers in nets.items():
        if not exact(layers, plan.precision):
            raise ValueError(f"Model {name}: wynik mógłby zależeć od kolejności dodawania. Nie pakuję.")
    c, data, top = Code(), [], 0

    def reserve(size):
        nonlocal top
        start, top = top, (top + size + 7) // 8 * 8
        return start

    source, target = reserve(plan.width), reserve(plan.output)
    norm_addr = None
    if any(op in ("ngrams", "overlap", "trim_prefix") for op, *_ in plan.ops):
        norm_addr = reserve(256)
        data.append((norm_addr, NORM_LUT.astype(np.uint8).tobytes()))
    weights = {}
    for name, layers in nets.items():
        weights[name] = []
        for w, b in layers:
            scale_exp = quantum(w)
            if -126 <= scale_exp <= 126:
                w_scaled = w.astype(np.float64) * (2.0 ** (-scale_exp))
                small = bool(np.array_equal(w_scaled, np.rint(w_scaled)) and np.abs(w_scaled).max() <= 127)
            else:
                w_scaled = w
                small = False
            body = (w_scaled.astype(np.int8) if small else w.astype("<f4")).tobytes()
            at, bias = reserve(len(body)), reserve(4 * len(b))
            data += [(at, body), (bias, b.astype("<f4").tobytes())]
            weights[name].append((small, scale_exp if small else 0, at, bias, w.shape))

    i, j, p, best, acc, wide = c.local(), c.local(), c.local(), c.local(), c.local(), c.local(F64)
    t0 = t1 = t2 = t3 = t4 = None
    if norm_addr is not None:
        t0, t1, t2, t3, t4 = c.local(), c.local(), c.local(), c.local(), c.local()
    first_f = second_f = None
    if any(op == "margin" for op, *_ in plan.ops):
        first_f, second_f = c.local(F64), c.local(F64)
    top_score = c.local(F32)
    where = [None] * len(plan.ops)      # wycinek: adres i długość, inaczej numer zmiennej
    logits_at = {}

    def load(k):
        c.get(where[k])

    def load_norm(base, idx_local, delta=0):
        c.get(idx_local); c.memory(0x2D, base + delta); c.memory(0x2D, norm_addr)

    def bump_clamped(out_at, slot_local, delta):
        c.get(slot_local)
        c.const(64)
        c.get(slot_local); c.memory(0x2D, out_at); c.const(delta); c.raw(0x6A); c.code += b"\x22" + uleb(t4)
        c.get(t4); c.const(64); c.raw(0x4A, 0x1B)
        c.memory(0x3A, out_at)

    def emit_ngrams(vec_ref, buckets):
        in_at, w = where[vec_ref]
        out_at = reserve(buckets)
        c.count(i, buckets, lambda: (c.get(i), c.const(0), c.memory(0x3A, out_at)))
        if w >= 3:
            def step():
                load_norm(in_at, i, 0); c.set(t0)
                load_norm(in_at, i, 1); c.set(t1)
                load_norm(in_at, i, 2); c.set(t2)
                c.get(t0); c.const(0); c.raw(0x47)
                c.get(t1); c.const(0); c.raw(0x47, 0x71)
                c.get(t2); c.const(0); c.raw(0x47, 0x71)
                c.get(t0); c.const(32); c.raw(0x46); c.get(t1); c.const(32); c.raw(0x46, 0x71, 0x45, 0x71)
                c.raw(0x04, 0x40)
                c.get(t0); c.const(131); c.raw(0x6C); c.get(t1); c.raw(0x6A)
                c.const(131); c.raw(0x6C); c.get(t2); c.raw(0x6A); c.code += b"\x22" + uleb(t3)
                c.const(buckets); c.raw(0x70); c.set(p)
                bump_clamped(out_at, p, 4)
                if w >= 4:
                    c.get(i); c.const(w - 3); c.raw(0x48, 0x04, 0x40)
                    load_norm(in_at, i, 3); c.code += b"\x22" + uleb(t0)
                    c.const(0); c.raw(0x47, 0x04, 0x40)
                    c.get(t3); c.const(131); c.raw(0x6C); c.get(t0); c.raw(0x6A)
                    c.const(buckets); c.raw(0x70); c.set(p)
                    bump_clamped(out_at, p, 8)
                    c.raw(0x0B, 0x0B)
                c.raw(0x0B)
            c.count(i, w - 2, step)
        return out_at, buckets

    def emit_overlap(a_ref, b_ref):
        at_a, wa = where[a_ref]
        at_b, wb = where[b_ref]
        if wa < 4 or wb < 4:
            c.const(0)
            return
        c.const(0); c.set(acc)
        c.const(0); c.set(best)

        def step_i():
            load_norm(at_a, i, 0); c.set(t0)
            load_norm(at_a, i, 1); c.set(t1)
            load_norm(at_a, i, 2); c.set(t2)
            load_norm(at_a, i, 3); c.set(t3)
            c.get(t0); c.const(0); c.raw(0x47)
            c.get(t1); c.const(0); c.raw(0x47, 0x71)
            c.get(t2); c.const(0); c.raw(0x47, 0x71)
            c.get(t3); c.const(0); c.raw(0x47, 0x71)
            c.raw(0x04, 0x40)
            c.get(acc); c.const(1); c.raw(0x6A); c.set(acc)
            c.const(0); c.set(p)

            def step_j():
                load_norm(at_b, j, 0); c.get(t0); c.raw(0x46)
                load_norm(at_b, j, 1); c.get(t1); c.raw(0x46, 0x71)
                load_norm(at_b, j, 2); c.get(t2); c.raw(0x46, 0x71)
                load_norm(at_b, j, 3); c.get(t3); c.raw(0x46, 0x71)
                c.raw(0x04, 0x40); c.const(1); c.set(p); c.raw(0x0B)
            c.count(j, wb - 3, step_j)
            c.get(best); c.get(p); c.raw(0x6A); c.set(best)
            c.raw(0x0B)
        c.count(i, wa - 3, step_i)
        c.get(best); c.const(100); c.raw(0x6C)
        c.get(acc); c.const(1); c.get(acc); c.raw(0x1B)
        c.raw(0x6E)

    def emit_trim_prefix(a_ref, b_ref):
        at_a, wa = where[a_ref]
        at_b, wb = where[b_ref]
        out_at = reserve(wa)
        if wa < 4 or wb < 4:
            if wa > 0:
                c.count(i, wa, lambda: (c.get(i), c.get(i), c.memory(0x2D, at_a), c.memory(0x3A, out_at)))
            return out_at, wa
        c.const(0); c.set(best)
        c.const(0); c.memory(0x2D, at_a); c.memory(0x2D, norm_addr); c.code += b"\x22" + uleb(t0)
        c.const(0); c.raw(0x47); c.get(t0); c.const(32); c.raw(0x47, 0x71)
        c.raw(0x04, 0x40)
        c.const(1); c.set(acc)

        def step_l():
            load_norm(at_a, i, 0); c.const(0); c.raw(0x47); c.get(acc); c.raw(0x71); c.set(acc)
            # L = i + 1 -> t1
            c.get(i); c.const(1); c.raw(0x6A); c.set(t1)
            # a_right: t1 == wa || NORM[at_a + t1] == 0 || NORM[at_a + t1] == 32
            c.get(t1); c.const(wa); c.raw(0x46, 0x04, I32); c.const(1); c.raw(0x05)
            load_norm(at_a, t1, 0); c.code += b"\x22" + uleb(t2)
            c.const(0); c.raw(0x46); c.get(t2); c.const(32); c.raw(0x46, 0x72, 0x0B)
            c.get(acc); c.raw(0x71)
            c.get(t1); c.const(4); c.raw(0x4E, 0x71)
            c.raw(0x04, 0x40)
            c.const(0); c.set(p)

            def step_j():
                c.get(j); c.get(t1); c.raw(0x6A); c.code += b"\x22" + uleb(t3)
                c.const(wb); c.raw(0x4C, 0x04, 0x40)
                # b_left: j == 0 || NORM[at_b + j - 1] in (0, 32)
                c.get(j); c.raw(0x45, 0x04, I32); c.const(1); c.raw(0x05)
                c.get(j); c.const(1); c.raw(0x6B); c.memory(0x2D, at_b); c.memory(0x2D, norm_addr); c.code += b"\x22" + uleb(t2)
                c.const(0); c.raw(0x46); c.get(t2); c.const(32); c.raw(0x46, 0x72, 0x0B)
                # b_right: t3 == wb || NORM[at_b + t3] in (0, 32)
                c.get(t3); c.const(wb); c.raw(0x46, 0x04, I32); c.const(1); c.raw(0x05)
                load_norm(at_b, t3, 0); c.code += b"\x22" + uleb(t2)
                c.const(0); c.raw(0x46); c.get(t2); c.const(32); c.raw(0x46, 0x72, 0x0B)
                c.raw(0x71, 0x04, 0x40)
                # Check all t in 0..t1-1
                c.const(1); c.set(t4)
                c.const(0); c.set(t0)
                c.raw(0x03, 0x40)
                load_norm(at_a, t0, 0)
                c.get(j); c.get(t0); c.raw(0x6A); c.memory(0x2D, at_b); c.memory(0x2D, norm_addr)
                c.raw(0x46); c.get(t4); c.raw(0x71); c.set(t4)
                c.get(t0); c.const(1); c.raw(0x6A); c.code += b"\x22" + uleb(t0)
                c.get(t1); c.raw(0x48, 0x0D, 0, 0x0B)
                c.get(t4); c.raw(0x04, 0x40); c.const(1); c.set(p); c.raw(0x0B)
                c.raw(0x0B, 0x0B)
            c.count(j, wb, step_j)
            c.get(p); c.raw(0x04, 0x40); c.get(t1); c.set(best); c.raw(0x0B)
            c.raw(0x0B)
        c.count(i, wa, step_l)
        c.raw(0x0B)

        # shift = best + ((best > 0 && best < wa && NORM[at_a + best] == 32) ? 1 : 0)
        c.get(best); c.set(p)
        c.get(best); c.const(0); c.raw(0x4A); c.get(best); c.const(wa); c.raw(0x48, 0x71)
        c.raw(0x04, 0x40)
        load_norm(at_a, best, 0); c.const(32); c.raw(0x46, 0x04, 0x40)
        c.get(best); c.const(1); c.raw(0x6A); c.set(p)
        c.raw(0x0B, 0x0B)

        def copy_shifted():
            c.get(i)
            c.get(i); c.get(p); c.raw(0x6A); c.code += b"\x22" + uleb(t0)
            c.const(wa); c.raw(0x48, 0x04, I32)
            c.get(t0); c.memory(0x2D, at_a)
            c.raw(0x05); c.const(0); c.raw(0x0B)
            c.memory(0x3A, out_at)
        c.count(i, wa, copy_shifted)
        return out_at, wa

    def emit_margin(call_ref):
        out_at, rows = logits_at[call_ref]
        if rows < 2:
            c.const(0)
            return
        neg_inf = struct.pack("<d", float("-inf"))
        c.raw(0x44, *neg_inf); c.set(first_f)
        c.raw(0x44, *neg_inf); c.set(second_f)

        def step():
            c.get(i); c.const(2); c.raw(0x74); c.memory(0x2A, out_at); c.raw(0xBB); c.set(wide)
            c.get(wide); c.get(first_f); c.raw(0x64, 0x04, 0x40)
            c.get(first_f); c.set(second_f); c.get(wide); c.set(first_f)
            c.raw(0x05)
            c.get(wide); c.get(second_f); c.raw(0x64, 0x04, 0x40)
            c.get(wide); c.set(second_f)
            c.raw(0x0B, 0x0B)
        c.count(i, rows, step)
        c.raw(0x44, *struct.pack("<d", 100.0))
        c.get(first_f); c.get(second_f); c.raw(0xA1)
        c.raw(0x44, *struct.pack("<d", 100.0)); c.raw(0xA2)
        c.raw(0x44, *struct.pack("<d", 1.0))
        c.get(first_f); c.raw(0x99); c.get(second_f); c.raw(0x99); c.raw(0xA5, 0xA5)
        c.raw(0xA3, 0x9C, 0xA4, 0xAA)

    def reduce(op, args):
        at, size = where[args[0]] if args else (source, plan.width)
        if not size:
            return c.const(-1 if op.startswith("arg") else 0)
        c.const({"min": 255, "argmin": 256, "max": 0, "argmax": -1}.get(op, 0)); c.set(acc)
        c.const(0); c.set(best)

        def step():
            c.get(i); c.memory(0x2D, at); c.set(p)
            if op in ("sum", "count", "masked_sum"):
                c.get(acc); c.get(p)
                if op == "masked_sum":
                    c.const(0); c.get(i); c.memory(0x2D, where[args[1]][0]); c.raw(0x1B)
                elif op == "count":
                    load(args[1]) if len(args) == 2 else c.const(0)
                    c.raw(0x46 if len(args) == 2 else 0x47)
                c.raw(0x6A); c.set(acc)
            else:
                c.get(p); c.get(acc); c.raw(0x48 if op.endswith("min") else 0x4A, 0x04, 0x40)
                c.get(p); c.set(acc); c.get(i); c.set(best); c.raw(0x0B)
        c.count(i, size, step)
        c.get(best if op.startswith("arg") else acc)

    def call(name, args, start=0):
        at, real = source + start, False
        if len(args) == 1 and plan.types[args[0]].kind == "vector":
            at = where[args[0]][0]
        elif args:
            at = reserve(len(args))
            for k, arg in enumerate(args):
                c.const(0); load(arg); c.memory(0x3A, at + k)
        for n, (small, scale_exp, w, bias, (rows, cols)) in enumerate(weights[name]):
            out, last = reserve(4 * rows), n == len(weights[name]) - 1
            c.const(0); c.set(p)
            if last:
                c.const(0); c.set(best)

            def row():
                c.raw(0x44, *bytes(8)); c.set(wide)

                def cell():
                    c.get(wide); c.get(p)
                    if small:
                        c.memory(0x2C, w); c.raw(0xB7)
                    else:
                        c.memory(0x2A, w); c.raw(0xBB)
                    c.get(j)
                    if real:
                        c.const(2); c.raw(0x74); c.memory(0x2A, at); c.raw(0xBB)
                    else:
                        c.memory(0x2D, at); c.raw(0xB7)
                    c.raw(0xA2, 0xA0); c.set(wide)
                    c.get(p); c.const(1 if small else 4); c.raw(0x6A); c.set(p)
                c.count(j, cols, cell)
                if scale_exp:
                    c.get(wide)
                    c.raw(0x44, *struct.pack("<d", 2.0 ** scale_exp), 0xA2)
                    c.set(wide)
                c.get(i); c.const(2); c.raw(0x74)
                c.get(wide)
                if plan.precision == "f64":
                    c.get(i); c.const(2); c.raw(0x74); c.memory(0x2A, bias); c.raw(0xBB, 0xA0, 0xB6)
                else:
                    c.raw(0xB6); c.get(i); c.const(2); c.raw(0x74); c.memory(0x2A, bias); c.raw(0x92)
                if not last:            # max(0, x) przed następną warstwą
                    c.raw(0x43, 0, 0, 0, 0, 0x97)
                c.memory(0x38, out)
                if last:                # pierwsza największa wartość, jak np.argmax
                    c.get(i); c.const(2); c.raw(0x74); c.memory(0x2A, out)
                    c.get(top_score); c.raw(0x5E); c.get(i); c.raw(0x45, 0x72, 0x04, 0x40)
                    c.get(i); c.const(2); c.raw(0x74); c.memory(0x2A, out); c.set(top_score)
                    c.get(i); c.set(best); c.raw(0x0B)
            c.count(i, rows, row)
            at, real = out, True
        c.get(best)
        return at, rows

    ranking = {}
    if ranker:
        # A top-k proposal needs all logits, including tied classes, in stable order.
        if plan.precision != "f64":
            raise ValueError("Pakowanie top wymaga precyzji f64.")
        address, size = call(ranker["model"], [], ranker["offset"])
        c.raw(0x1A)  # discard argmax
        ranking = dict(scores=address, classes=size)

    def clear_output():
        for k in range(plan.output):
            c.const(0); c.const(0); c.memory(0x3A, target + k)

    if plan.version >= 3:
        clear_output()  # bound może zwrócić status przed obsługą dzielenia
    for k, (op, *args) in enumerate(plan.ops):
        if op == "vector":
            where[k] = source + args[0], args[1] - args[0]
            continue
        if op == "ngrams":
            where[k] = emit_ngrams(args[0], args[1])
            continue
        if op == "trim_prefix":
            where[k] = emit_trim_prefix(args[0], args[1])
            continue
        if op in ("const", "true", "false"):
            c.const(args[0] if op == "const" else int(op == "true"))
        elif op == "field":
            c.const(0); c.memory(0x2D, source + args[0])
        elif op == "at":
            c.const(0); c.memory(0x2D, where[args[0]][0] + args[1])
        elif op == "overlap":
            emit_overlap(args[0], args[1])
        elif op in REDUCTIONS:
            reduce(op, args)
        elif op == "call":
            logits_at[k] = call(args[0], args[1:])
        elif op == "label":
            load(args[0])
        elif op == "margin":
            emit_margin(args[0])
        elif op in SIMPLE:
            load(args[0]); load(args[1]); c.raw(SIMPLE[op])
        elif op in ("/", "%"):          # dzielnik 0 działa jak 1, tak samo jak w AIM
            load(args[0]); load(args[1]); c.const(1); load(args[1]); c.raw(0x1B)
            c.raw(0x6E if op == "/" else 0x70)
        elif op == "bound":
            load(args[0]); c.const(args[1]); c.raw(0x48)  # lt_s
            load(args[0]); c.const(args[2]); c.raw(0x4A, 0x72, 0x04, 0x40)  # gt_s, or, if
            c.const(1 << 16); c.raw(0x0F, 0x0B)
            load(args[0])
        elif op == "digit":
            c.const(48); load(args[0]); c.const(10**args[1]); c.raw(0x6E)
            c.const(10); c.raw(0x70, 0x6A)
        elif op == "not":
            load(args[0]); c.raw(0x45)
        elif op == "abs":
            c.const(0); load(args[0]); c.raw(0x6B); load(args[0])
            load(args[0]); c.const(0); c.raw(0x48, 0x1B)
        elif op == "select":
            load(args[1]); load(args[2]); load(args[0]); c.raw(0x1B)
        else:
            raise ValueError(f"Pakowanie do HTML nie obsługuje działania {op}.")
        where[k] = c.local()
        c.set(where[k])

    if plan.version < 3:
        clear_output()
    c.const(0); c.set(p)
    load(plan.failure); c.raw(0x04, 0x40); c.const(3 << 16); c.raw(0x0F, 0x0B)
    for value, enabled in plan.slots:
        load(enabled); c.raw(0x04, 0x40)
        c.get(p); load(value); c.memory(0x3A, target)
        c.get(p); c.const(1); c.raw(0x6A); c.set(p); c.raw(0x0B)
    c.get(p); c.raw(0x0B)

    body = vec([uleb(1) + bytes([kind]) for kind in c.kinds]) + bytes(c.code)
    if len(body) > 7_000_000:           # przeglądarki odrzucają funkcje większe niż ok. 7,6 MB
        raise ValueError("Program jest za duży na jeden moduł.")
    limit = uleb((top + 65535) // 65536)
    module = b"\0asm" + struct.pack("<I", 1) + b"".join([
        section(1, vec([bytes([0x60, 0, 1, I32])])), section(3, vec([b"\0"])),
        section(5, vec([b"\1" + limit + limit])),
        section(7, vec([b"\6memory\2\0", b"\3run\0\0"])),
        section(10, vec([uleb(len(body)) + body])),
        section(11, vec([b"\0\x41" + sleb(at) + b"\x0b" + uleb(len(x)) + x for at, x in data])),
    ])
    return module, {"input": plan.width, "at": target, "output": plan.output, **ranking}
