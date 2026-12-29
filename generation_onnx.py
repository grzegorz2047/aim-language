"""Samodzielny graf generowania. Pętla ONNX wybiera całe frazy z maską kosztu."""

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from onnx.numpy_helper import from_array

from generation import PARAMS


I = T.INT64


def port(name, dtype=I, shape=("B",)):
    return h.make_tensor_value_info(name, dtype, list(shape))


class Graph:
    def __init__(self):
        self.nodes = []
        self.params = []
        self.scalars = {}
        self.body = None

    def const(self, data, name=None):
        if self.body is not None:
            key = f"inner.{len(self.local)}"
            self.local.append(from_array(np.asarray(data, np.int64), key))
            return key
        if name is None and type(data) is int:
            if data not in self.scalars:
                self.scalars[data] = self.const(data, f"number.{data}")
            return self.scalars[data]
        key = name or f"const.{len(self.params)}"
        self.params.append(from_array(np.asarray(data, np.int64), key))
        return key

    def op(self, kind, *args, name=None, **attrs):
        dest = self.nodes if self.body is None else self.body
        out = name or ("node." if self.body is None else "step.") + str(len(dest))
        inputs = [v if isinstance(v, str) else self.const(v) for v in args]
        dest.append(h.make_node(kind, inputs, [out], **attrs))
        return out

    def column(self, x):
        return self.op("Unsqueeze", x, [1])

    def flat(self, x):
        return self.op("Squeeze", x, [1])

    def inputs(self, g):
        op = self.op
        data = op("Cast", "input", to=I)
        zeros = op("Mul", op("Gather", data, 0, axis=1), 0)
        valid = op("Equal", zeros, 0)
        fields, topic, seed, spare = {}, None, zeros, zeros
        for name, kind, start, size in g.offsets():
            if kind == "u8":
                seed = op("Gather", data, start, axis=1)
                continue
            if kind == "digits":
                digits = op("Gather", data, list(range(start, start + size)), axis=1)
                low = op("ReduceMin", digits, axes=[1], keepdims=0)
                high = op("ReduceMax", digits, axes=[1], keepdims=0)
                valid = op("And", valid, op("And", op("GreaterOrEqual", low, 48),
                                             op("LessOrEqual", high, 57)))
                length = op("Add", zeros, size)
            else:
                lo = op("Gather", data, start, axis=1)
                hi = op("Gather", data, start + 1, axis=1)
                value = op("Add", lo, op("Mul", hi, 256))
                if topic is None:
                    topic = zeros
                    for bound in (0, 60, 240):
                        topic = op("Add", topic, op("Cast", op("Greater", value, bound), to=I))
                places = op("Div", self.column(value), [10000, 1000, 100, 10, 1])
                digits = op("Add", op("Mod", places, 10), 48)
                length = op("Add", zeros, 1)
                for threshold in (10, 100, 1000, 10000):
                    test = op("GreaterOrEqual", value, threshold)
                    length = op("Add", length, op("Cast", test, to=I))
                size = 5
            # Dane w polach wyrównujemy do prawej. Zera w digits należą do numeru.
            fields[name] = digits, length, size
            spare = op("Sub", spare, length)
        return fields, valid, zeros, seed, topic or zeros, spare

    def choose(self, g, weights, zeros, seed, topic, spare):
        op = self.op
        ids, costs, lower = g.tables()
        variants = self.const(ids, "grammar.options")
        extras = self.const(costs, "grammar.costs")
        slack = op("Add", spare, g.limit - int(lower))
        params = []
        valid = op("Equal", zeros, 0)
        for key in PARAMS:
            w = self.const(weights[key], key)
            low = op("GreaterOrEqual", op("ReduceMin", w, keepdims=0), -127)
            high = op("LessOrEqual", op("ReduceMax", w, keepdims=0), 127)
            valid = op("And", valid, op("And", low, high))
            # Nawet odrzucone wagi nie mogą doprowadzić do przepełnienia w ciele pętli.
            params.append(op("Clip", w, -127, 127))
        embed, context, step, projection, bias = params
        intent = op("Gather", context, topic)
        # Jawne stany dla stałych odczytywanych w pętli pozwalają przenosić
        # graf przez onnx.compose.add_prefix bez utraty zależności zewnętrznych.
        values = [variants, extras, embed, step, projection, bias, intent]
        shapes = [ids.shape, costs.shape, *(weights[k].shape for k in PARAMS if k != PARAMS[1]),
                  ("B", weights[PARAMS[1]].shape[1])]
        carry = [f"fixed.{i}" for i in range(len(values))]
        variants, extras, embed, step, projection, bias, intent = carry
        self.body = []
        self.local = []
        options = op("Gather", variants, "i")
        extra = op("Gather", extras, "i")
        allowed = op("And", op("Greater", options, 0),
                     op("LessOrEqual", extra, self.column("spare")))
        hidden = op("Add", op("Gather", embed, "previous"), intent)
        hidden = op("Max", op("Add", hidden, op("Gather", step, "i")), 0)
        logits = op("Add", op("MatMul", hidden, projection), bias)
        scores = op("Gather", logits, options, axis=1)
        # ORT 1.24.4 CPU: ReduceMax INT64 dla co najmniej czterech kolumn
        # może wybrać −2**32 zamiast ujemnej oceny. Po Clip moduł oceny
        # nie przekracza 12 * 3 * 127**2 + 127. Dla pozostałych grafów
        # zachowujemy dotychczasowy zapis wymagany przez audyt writer.
        floor = -(1 << 30) if g.seed and ids.shape[1] >= 4 else -(1 << 32)
        masked = op("Where", allowed, scores, floor)
        if g.seed:
            state = op("Mod", op("Add", op("Mul", "state", 25173), 13849), 65536)
            peak = op("ReduceMax", masked, axes=[1], keepdims=1)
            raw = op("Add", op("Sub", masked, peak), 4096)
            mass = op("Where", allowed, op("Clip", raw, 128, 4096), 0)
            total = op("ReduceSum", mass, [1], keepdims=0)
            sample = op("Div", op("Mul", total, state), 65536)
            above = op("Greater", op("CumSum", mass, 1), self.column(sample))
            masked = op("Cast", above, to=I)
        else:
            state = op("Identity", "state")
        best = op("ArgMax", masked, axis=1, keepdims=0)
        tok = op("Gather", options, best)
        leftover = op("Sub", "spare", op("Gather", extra, best))
        seq = op("Identity", tok)
        live = op("Identity", "active")
        copies = [op("Identity", key) for key in carry]
        body = h.make_graph(self.body, "Bounded word choices",
                            [port("i", I, ()), port("active", T.BOOL, ()),
                             port("previous"), port("spare"), port("state"),
                             *(port(k, I, s) for k, s in zip(carry, shapes))],
                            [port(live, T.BOOL, ()), port(tok), port(leftover), port(state),
                             *(port(k, I, s) for k, s in zip(copies, shapes)), port(seq)],
                            initializer=self.local)
        self.body = None
        self.nodes.append(h.make_node(
            "Loop", [self.const(len(ids)), "", zeros, slack, seed, *values],
            ["last", "remaining", "random", *[f"final.{k}" for k in carry], "choices"], body=body))
        return op("And", valid, op("GreaterOrEqual", slack, 0)), valid

    def render(self, g, rules, fields, zeros):
        op = self.op
        pos = self.const(np.arange(g.limit))
        offset = zeros
        output = op("Mul", self.column(zeros), pos)
        step = 0
        for kind, *args in rules:
            if kind == "copy":
                chunk, length, width = fields[args[0]]
            elif kind == "literal":
                raw = args[0].encode()
                width = len(raw)
                length = op("Add", zeros, width)
                chunk = op("Add", self.column(zeros), list(raw))
            else:
                # Nieodwracalne skrócenie UTF-8 jest wykluczone przez rezerwację w Loop.
                width = max(len(word.encode()) for word in args)
                bank = np.zeros((len(g.words), width), np.int64)
                sizes = np.zeros(len(g.words), np.int64)
                for word in args:
                    k = g.words.index(word)
                    raw = word.encode()
                    bank[k, -len(raw):] = list(raw)
                    sizes[k] = len(raw)
                selected = op("Gather", "choices", step)
                chunk = op("Gather", bank, selected)
                length = op("Gather", sizes, selected)
                step += 1
            offset = op("Add", offset, length)
            relative = op("Sub", pos, self.column(offset))
            index = op("Add", relative, width)
            active = op("And", op("Less", relative, 0), op("GreaterOrEqual", op("Add", relative,
                                                                                 self.column(length)), 0))
            value = op("GatherElements", chunk, op("Clip", index, 0, width - 1), axis=1)
            output = op("Where", active, value, output)
        return output, offset

    def finish(self, g, weights):
        op = self.op
        fields, valid, zeros, seed, topic, spare = self.inputs(g)
        main, ok = self.choose(g, weights, zeros, seed, topic, spare)
        text, length = self.render(g, g.rules, fields, zeros)
        other, short = self.render(g, g.template, fields, zeros)
        fits = op("And", op("Greater", short, 0), op("LessOrEqual", short, g.limit))
        success = op("And", valid, op("Or", main, fits))
        picked = op("Where", self.column(main), text, other)
        op("Cast", op("Where", self.column(success), picked, 0), name="output", to=T.UINT8)
        op("Where", success, op("Where", main, length, short), 0, name="length")
        error = op("Where", valid, op("Where", ok, 2, 3), 1)
        op("Where", success, 0, error, name="status")
        op("Where", success, op("Where", main, 1, 2), 0, name="path")
        return h.make_graph(self.nodes, "AIM generator", [port("input", T.UINT8, ("B", g.width))],
                            [port("output", T.UINT8, ("B", g.limit)), port("length"), port("status"),
                             port("path")], initializer=self.params)


def export(g, weights, meta):
    graph = Graph().finish(g, weights)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    h.set_model_props(model, meta)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
