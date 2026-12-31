"""Eksperymentalny zapis net multi. Kod AIM zawiera wszystkie węzły grafu.

.aimdata zachowuje inicjalizatory, informacje o typach pośrednich i metadane.
Nie wykonujemy operatorów importowanego modelu. Równość grafu po ponownym
złożeniu i wynik niezależnego pomiaru na GPU to dwa odrębne warunki.
"""

from collections import Counter
from dataclasses import dataclass
import json
import math
import re
import struct
from typing import NamedTuple

from google.protobuf.message import DecodeError
import onnx
from onnx import AttributeProto as A, TensorProto as T, helper

from .syntax import MAX_DEPTH, _Parser, is_identifier
from .build import DTYPES, MAX_BYTES
from .convert import digest, read_limited
from .external import _BITS, MissingExternal, digest_external, external_range
from .modules import Modules


MAX_NODES = 65_536
MAX_EXTERNAL = 128 * 1024**3
TYPES = {**DTYPES, "bf16": T.BFLOAT16, "i4": T.INT4, "u4": T.UINT4}
TYPE_NAMES = {code: name for name, code in TYPES.items()}


def is_multi(source):
    parser = _Parser(source)
    if not parser.accept("opset"):
        return False
    parser.advance()
    if not parser.accept("ir"):
        return False
    parser.advance()
    return parser.token == "multi"


def load_proto(data, proto=onnx.ModelProto):
    try:
        return proto.FromString(data)
    except DecodeError as exc:
        raise ValueError(f"Niepoprawne dane {proto.__name__}.") from exc


def _imports(model):
    if model.ir_version > onnx.IR_VERSION:
        raise ValueError(f"Wersja IR {model.ir_version} przekracza zakres lokalnego ONNX.")
    imports = {i.domain: i.version for i in model.opset_import}
    if ("" not in imports or len(imports) != len(model.opset_import)
            or set(imports) - {"", "com.microsoft", "aim.iq"} or min(imports.values()) < 1
            or len(imports) > 2 or imports.get("aim.iq", 1) != 1
            or model.ir_version < 1):
        raise ValueError("multi wymaga dodatnich wersji IR i opset ONNX oraz opcjonalnie com.microsoft lub aim.iq 1.")
    return imports


def _ranges(model, path):
    g = model.graph
    if (not model.HasField("graph") or model.functions or model.training_info
            or g.sparse_initializer or len(g.node) > MAX_NODES or len(g.initializer) > MAX_NODES):
        raise ValueError("multi wymaga pojedynczego grafu z gęstymi wagami w granicach limitu.")
    parts = {}
    total = 0
    names = set()
    for tensor in g.initializer:
        if not tensor.name or tensor.name in names:
            raise ValueError(f"Pusta lub powtórzona nazwa wagi {tensor.name!r}.")
        names.add(tensor.name)
        if tensor.external_data or tensor.data_location == T.EXTERNAL:
            part = external_range(tensor, model_path=path)
            total += part.length
            if total > MAX_EXTERNAL:
                raise ValueError("Suma zakresów wag przekracza limit 128 GiB.")
            parts[tensor.name] = part
    return parts


def _name(value):
    return value if is_identifier(value) else json.dumps(value)


def _type(dtype, shape):
    if dtype not in TYPE_NAMES:
        raise ValueError(f"Nieobsługiwany typ ONNX {dtype}.")
    dims = ""
    if shape is None:
        dims = "; *"
    elif shape:
        dims = "; " + ", ".join("?" if d is None else json.dumps(d) for d in shape)
    return f"[{TYPE_NAMES[dtype]}{dims}]"


def _port_type(port):
    t = port.type.tensor_type
    shape = None
    if t.HasField("shape"):
        shape = [d.dim_value if d.HasField("dim_value") else d.dim_param or None for d in t.shape.dim]
    return _type(t.elem_type, shape)


def _attr(attr):
    if attr.type == A.TENSOR:
        t = attr.t
        if t.external_data or t.data_location == T.EXTERNAL:
            raise ValueError("Zewnętrzne dane są dozwolone tylko w deklaracjach wag.")
        # Pokaż osie, zakresy i stałe arytmetyczne bez ukrywania ich w ciągu bajtów.
        values = t.int64_data if t.data_type == T.INT64 else t.float_data
        if (t.data_type in (T.INT64, T.FLOAT) and t.HasField("name") and not t.name
                and len(t.dims) <= 1 and not t.HasField("raw_data") and 0 < len(values) <= 128
                and all(math.isfinite(x) for x in values)):
            numbers = list(values)
            value = f"{TYPE_NAMES[t.data_type]} " + json.dumps(
                numbers if t.dims else numbers[0], allow_nan=False)
        else:
            value = "tensor " + json.dumps(t.SerializeToString().hex())
    elif attr.type == A.FLOAT and not math.isfinite(attr.f):
        # Zachowaj też ładunek NaN. Pole f w protobuf to fixed32 little endian.
        field = A()
        field.CopyFrom(attr)
        field.ClearField("name")
        field.ClearField("type")
        raw = field.SerializeToString()
        if len(raw) != 5 or raw[0] != 0x15:
            raise ValueError("Niejednoznaczne pole FLOAT w atrybucie ONNX.")
        value = "f32bits " + json.dumps(raw[1:][::-1].hex())
    elif attr.type in (A.INT, A.FLOAT, A.STRING, A.INTS):
        v = helper.get_attribute_value(attr)
        value = json.dumps(v.decode("utf-8") if isinstance(v, bytes) else v, allow_nan=False)
    else:
        raise ValueError(f"Nieobsługiwany atrybut multi {attr.name!r}.")
    return f"{_name(attr.name)}={value}"


def _slot(value):
    return _name(value) if value else "?"


def _node(node):
    out = ", ".join(map(_slot, node.output))
    if len(node.output) != 1:
        out = "(" + out + ")"
    args = [*map(_slot, node.input), *map(_attr, node.attribute)]
    prefix = (node.domain or "onnx") + "." if node.HasField("domain") else ""
    label = " @ " + json.dumps(node.name) if node.HasField("name") else ""
    return f"    let {out} = {prefix}{node.op_type}({', '.join(args)}){label}"


def _format(model, asset, hashes):
    g = model.graph
    imports = _imports(model)
    # Nie zachowuj kopii obliczeń ani sygnatury w pliku pomocniczym.
    data = onnx.ModelProto()
    data.CopyFrom(model)
    for field in ("input", "output", "node"):
        data.graph.ClearField(field)
    raw = data.SerializeToString()
    lines = [f"opset {imports['']} ir {model.ir_version} multi"]
    if "com.microsoft" in imports:
        lines.append(f'domain "com.microsoft" {imports["com.microsoft"]}')
    if "aim.iq" in imports:
        lines.append('domain "aim.iq" 1')
    lines.append(f"weights {json.dumps(asset)} sha256 {json.dumps(digest(raw))}")
    for w in g.initializer:
        line = f"weight {_name(w.name)}: {_type(w.data_type, w.dims)}"
        if w.name in hashes:
            line += " sha256 " + (json.dumps(hashes[w.name]) if hashes[w.name] else "?")
        lines.append(line)
    lines += ["", f"net {_name(g.name)}("]
    lines.append(",\n".join(f"    {_name(p.name)}: {_port_type(p)}" for p in g.input))
    lines += [") -> (", ",\n".join("    " + _port_type(p) for p in g.output), ") {"]
    lines.extend(map(_node, g.node))
    lines += ["    return (" + ", ".join(_name(p.name) for p in g.output) + ")", "}", ""]
    source = "\n".join(lines)
    if len(source.encode()) > MAX_BYTES or len(raw) > MAX_BYTES:
        raise ValueError("Plik źródłowy lub dane multi przekraczają 64 MiB.")
    return source, raw


@dataclass(frozen=True)
class _Function:
    name: str
    inputs: tuple  # ValueInfoProto z nazwami parametrów
    results: tuple[str, ...]
    outputs: tuple  # Pary (typ, kształt) w kolejności results
    nodes: tuple  # NodeProto albo _Call
    domains: tuple[str, ...]  # Domeny działań, także z funkcji wołanych wewnątrz
    size: int  # Liczba działań po rozwinięciu
    calls: int  # Liczba wywołań po rozwinięciu, razem z tym jednym
    depth: int


class _Call(NamedTuple):
    """Wywołanie funkcji. Nazwy pól są takie jak w NodeProto."""
    op_type: str
    fn: _Function
    input: tuple[str, ...]
    output: tuple[str, ...]


class _Multi(_Parser):
    def __init__(self, source, modules=None):
        super().__init__(source, modules)
        self.imports = {}  # Wersje domen. Moduł ich nie zna, sprawdza je wywołanie.
        self.functions = {}
        self.in_function = False
        self.calls = []  # Granice rozwiniętych wywołań: (nazwa, funkcja, argumenty, wyniki)

    def check_callable(self, name, pos):
        # Operatory ONNX zaczynają się wielką literą, więc nie da się ich przesłonić.
        if name[0].isupper() or name in ("com", "onnx", "aim"):
            self.pos = pos
            self.error("Nazwa funkcji i alias w multi zaczynają się małą literą lub _ "
                       "i są inne niż com, onnx i aim.")

    def check_order(self, functions, names):
        """Kolejność sprawdza node(), bo zna tylko funkcje zapisane wyżej."""

    def function(self, used):
        pos = self.pos
        name = self.name(fresh=used)
        self.check_callable(name, pos)
        used.add(name)
        self.defined, self.in_function = set(), True
        inputs = tuple(self.sequence(self.port))
        self.expect("->")
        outputs = tuple(self.sequence(self.tensor_type) if self.token == "(" else [self.tensor_type()])
        self.expect("{")
        nodes = []
        while self.accept("let"):
            nodes.append(self.node())
        self.expect("return")
        pos = self.pos
        results = tuple(self.sequence(self.identifier) if self.token == "(" else [self.identifier()])
        made = {out for node in nodes for out in node.output if out}
        if (not results or len(results) != len(outputs) or len(set(results)) != len(results)
                or not made.issuperset(results)):
            self.pos = pos
            self.error(f"Funkcja {name!r} musi zwracać różne wyniki swoich działań, "
                       "tyle samo co typów po ->.")
        used_values = {arg for node in nodes for arg in node.input}
        unused = [p.name for p in inputs if p.name not in used_values]
        if not inputs or unused:
            self.error(f"Funkcja {name!r} wymaga parametrów i musi użyć każdego z nich.")
        for node in nodes:
            if used_values.union(results).isdisjoint(filter(None, node.output)):
                self.error(f"Działanie {node.op_type!r} nie wpływa na wynik funkcji {name!r}.")
        self.expect("}")
        self.in_function = False
        inner = [node.fn for node in nodes if isinstance(node, _Call)]
        plain = [node for node in nodes if not isinstance(node, _Call)]
        depth = 1 + max((fn.depth for fn in inner), default=0)
        if depth > MAX_DEPTH:
            self.error(f"Funkcja {name!r} przekracza limit {MAX_DEPTH} poziomów wywołań fn.")
        domains = dict.fromkeys([*(node.domain for node in plain), *(d for fn in inner for d in fn.domains)])
        fn = _Function(name, inputs, results, outputs, tuple(nodes), tuple(domains),
                       len(plain) + sum(fn.size for fn in inner),
                       1 + sum(fn.calls for fn in inner), depth)
        self.functions[name] = fn  # Od teraz mogą ją wołać funkcje zapisane niżej.
        return fn

    def call(self, outputs):
        """Zapamiętaj wywołanie. Rozwinięcie czeka na wszystkie nazwy programu."""
        start = self.pos
        name = self.name()
        if name in self.functions and self.token != ".":
            fn = self.functions[name]
        else:
            self.expect(".")
            alias, name = name, self.imported(name)
            fn = self.aliases[alias][name.partition(".")[2]]
        args = self.sequence(self.slot)
        unknown = [arg for arg in args if arg and arg not in self.defined]
        if unknown:
            self.pos = start
            self.error(f"Nieznana wartość {unknown[0]!r}.")
        if (len(args) != len(fn.inputs) or len(outputs) != len(fn.results)
                or not all(args) or not all(outputs)):
            self.pos = start
            self.error(f"Funkcja {name!r} wymaga {len(fn.inputs)} argumentów "
                       f"i daje {len(fn.results)} wyników. Podaj nazwy ich wszystkich.")
        # Moduł nie zna domen programu. Sprawdzi je dopiero wywołanie w net.
        for domain in () if self.in_function else fn.domains:
            if domain not in self.imports:
                self.pos = start
                if domain == "aim.iq":
                    self.error(f"Funkcja {name!r} używa działań aim.iq. "
                               "Działają tylko w programie utworzonym przez aim gguf bind-iq.")
                self.error(f"Brak wersji domeny {domain!r}, której używa funkcja {name!r}.")
        for out in outputs:
            self.declare(out, start)
        return _Call(name, fn, tuple(args), tuple(outputs))

    def expand(self, nodes, graph):
        """Wstaw treść funkcji w miejsce wywołań. Wartości lokalne dostają nazwę wynik.lokalna."""
        budget = MAX_BYTES
        # Opisy typów w .aimdata też mają nazwy. Obcy opis nie może trafić na wartość lokalną.
        taken = self.defined.union((v.name for v in graph.value_info),
                                   (q.tensor_name for q in graph.quantization_annotation))
        if sum(item.fn.size if isinstance(item, _Call) else 1 for item in nodes) > MAX_NODES:
            raise ValueError("Przekroczono limit liczby operacji multi po rozwinięciu funkcji.")
        if sum(item.fn.calls for item in nodes if isinstance(item, _Call)) > MAX_NODES:
            raise ValueError("Przekroczono limit liczby wywołań funkcji multi po rozwinięciu.")

        def expand_call(name, fn, args, outputs):
            nonlocal budget
            self.calls.append((name, fn, args, outputs))
            names = {"": "", **{p.name: arg for p, arg in zip(fn.inputs, args, strict=True)},
                     **dict(zip(fn.results, outputs, strict=True))}
            for old in fn.nodes:
                for out in old.output:
                    if out not in names:
                        value = f"{outputs[0]}.{out}"
                        while value in taken:
                            value += "_"
                        taken.add(value)
                        names[out] = value
                        budget -= len(value.encode())
                        if budget < 0:
                            raise ValueError("Rozwinięte funkcje multi przekraczają 64 MiB.")
                # Długie nazwy i stałe powielone w wielu wywołaniach nie mogą zająć całej pamięci.
                size = sum(len(names[n].encode()) for n in (*old.input, *old.output))
                budget -= size + (0 if isinstance(old, _Call) else old.ByteSize())
                if budget < 0:
                    raise ValueError("Rozwinięte funkcje multi przekraczają 64 MiB.")
                inputs, results = [names[n] for n in old.input], [names[n] for n in old.output]
                if isinstance(old, _Call):
                    # Funkcja z modułu woła funkcje tego samego modułu, w raporcie z tym samym aliasem.
                    alias, dot, _ = name.rpartition(".")
                    yield from expand_call(alias + dot + old.op_type, old.fn, inputs, results)
                    continue
                node = onnx.NodeProto()
                node.CopyFrom(old)
                node.input[:], node.output[:] = inputs, results
                yield node

        for item in nodes:
            if isinstance(item, _Call):
                yield from expand_call(*item)
            else:
                yield item

    def identifier(self):
        return self.string() if self.token.startswith('"') else self.name()

    def tensor_type(self):
        self.expect("[")
        dtype = TYPES.get(self.token)
        if dtype is None:
            self.error("Nieznany typ tensora multi.")
        self.advance()
        shape = []
        if self.accept(";"):
            if self.accept("*"):
                self.expect("]")
                return dtype, None
            while True:
                if self.accept("?"):
                    dim = None
                elif self.token.startswith('"'):
                    dim = self.string()
                    if not dim:
                        self.error("Pusta nazwa wymiaru.")
                else:
                    dim = self.number(integer=True)
                    if dim < 0:
                        self.error("Ujemny wymiar tensora.")
                shape.append(dim)
                if not self.accept(","):
                    break
        self.expect("]")
        return dtype, shape

    def sequence(self, item, left="(", right=")"):
        self.expect(left)
        values = []
        if not self.accept(right):
            while True:
                values.append(item())
                if not self.accept(","):
                    break
            self.expect(right)
        return values

    def slot(self):
        if self.accept("?"):
            return ""
        value = self.identifier()
        if not value:
            self.error("Pusty argument zapisz jako ?.")
        return value

    def declare(self, name, pos=None):
        if not name or name in self.defined:
            # Po odczytaniu całego działania parser stoi już w następnym wierszu.
            self.pos = self.pos if pos is None else pos
            self.error(f"Pusta lub powtórzona nazwa wartości {name!r}.")
        self.defined.add(name)

    def checked_float(self, value):
        if isinstance(value, float):
            try:
                struct.pack("<f", value)
            except OverflowError:
                self.error("Liczba poza zakresem f32.")
        return value

    def attribute(self):
        if self.token == "[":
            return self.sequence(lambda: self.number(integer=True), "[", "]")
        if self.accept("tensor"):
            val = load_proto(bytes.fromhex(self.string()), T)
            if val.external_data or val.data_location == T.EXTERNAL:
                self.error("Zewnętrzne dane są dozwolone tylko w deklaracjach wag.")
            return val
        if self.token in ("i64", "f32"):
            dtype = TYPES[self.token]
            self.advance()
            is_vector = self.accept("[")
            values = []
            while True:
                v = self.number(integer=dtype == T.INT64, floating=dtype == T.FLOAT)
                values.append(self.checked_float(v))
                if not is_vector or not self.accept(","):
                    break
            if is_vector:
                self.expect("]")
            return helper.make_tensor("", dtype, [len(values)] if is_vector else [], values)
        return self.checked_float(super().attribute())

    def port(self):
        name = self.identifier()
        self.declare(name)
        self.expect(":")
        return helper.make_tensor_value_info(name, *self.tensor_type())

    def node(self):
        start = self.pos
        outputs = self.sequence(self.slot) if self.token == "(" else [self.slot()]
        if not any(outputs):
            self.error("Działanie wymaga wyniku.")
        self.expect("=")
        if self.token in self.functions or self.token in self.aliases:
            return self.call(outputs)
        node = onnx.NodeProto()
        if self.accept("com"):
            self.expect(".")
            self.expect("microsoft")
            self.expect(".")
            node.domain = "com.microsoft"
        elif ("aim.iq" in self.imports or self.in_function) and self.accept("aim"):
            self.expect(".")
            self.expect("iq")
            self.expect(".")
            node.domain = "aim.iq"
        elif self.accept("onnx"):
            self.expect(".")
            node.domain = ""
        if not self.in_function and node.domain not in self.imports:
            self.error(f"Brak wersji domeny {node.domain!r}.")
        node.op_type = self.name()
        if self.in_function and not node.domain and not node.op_type[0].isupper():
            self.error(f"Nieznany operator lub funkcja {node.op_type!r}. "
                       "Funkcja może wywoływać tylko funkcje zapisane wyżej.")
        attrs = set()

        def argument():
            name = self.slot()
            if name and self.accept("="):
                if name in attrs:
                    self.error(f"Powtórzony atrybut {name!r}.")
                attrs.add(name)
                if self.accept("f32bits"):
                    bits = self.string()
                    if not re.fullmatch("[0-9a-fA-F]{8}", bits):
                        self.error("f32bits wymaga dokładnie ośmiu cyfr szesnastkowych.")
                    attr = A.FromString(b"\x15" + bytes.fromhex(bits)[::-1])
                    attr.name, attr.type = name, A.FLOAT
                    node.attribute.append(attr)
                    return
                value = self.attribute()
                # Pusta lista nie daje helperowi przykładu do ustalenia typu.
                kind = A.INTS if isinstance(value, list) else None
                node.attribute.append(helper.make_attribute(name, value, attr_type=kind))
            else:
                if attrs or name and name not in self.defined:
                    self.error(f"Nieznana lub źle umieszczona wartość {name!r}.")
                node.input.append(name)

        self.sequence(argument)
        for out in outputs:
            if out:
                self.declare(out, start)
        node.output.extend(outputs)
        if self.accept("@"):
            if self.in_function:
                self.error("Etykieta @ byłaby powtórzona w każdym wywołaniu funkcji.")
            node.name = self.string()
        return node

    def parse(self, read_asset, path):
        self.expect("opset")
        opset = self.number(integer=True, positive=True)
        self.expect("ir")
        ir = self.number(integer=True, positive=True)
        self.expect("multi")
        self.imports = {"": opset}
        if self.accept("domain"):
            domain = self.string()
            if domain not in ("com.microsoft", "aim.iq"):
                self.error("Nieobsługiwana domena operatorów.")
            self.imports[domain] = self.number(integer=True, positive=True)
        self.import_modules()
        self.expect("weights")
        filename, checksum = self.asset(".aimdata")
        raw = read_asset(filename)
        if digest(raw) != checksum:
            self.error("Niezgodny skrót pliku .aimdata.")
        model = load_proto(raw)
        g = model.graph
        extra = {"com.microsoft"} & self.imports.keys() - _imports(model).keys()
        if extra:
            # Jawny wiersz domain wystarcza, gdy operator com.microsoft dopisano w kodzie po konwersji.
            model.opset_import.extend(helper.make_opsetid(name, self.imports[name]) for name in extra)
        if g.input or g.output or g.node or ir != model.ir_version or self.imports != _imports(model):
            self.error("Niezgodne dane lub ukryty kod w .aimdata.")
        ranges = _ranges(model, path)
        self.defined = set()
        pins = {}
        for w in g.initializer:
            self.expect("weight")
            name = self.identifier()
            self.declare(name)
            self.expect(":")
            if name != w.name or self.tensor_type() != (w.data_type, list(w.dims)):
                self.error(f"Niezgodna deklaracja wagi {name!r}.")
            if name in ranges:
                self.expect("sha256")
                pin = None if self.accept("?") else self.string()
                if pin is not None and not re.fullmatch("[0-9a-f]{64}", pin):
                    self.error("Nieprawidłowy skrót zakresu wagi.")
                pins[name] = pin
        weights, used = self.defined, set()
        while self.accept("fn"):
            self.function(used)
        self.defined = weights
        self.expect("net")
        g.name = self.identifier()
        g.input.extend(self.sequence(self.port))
        self.expect("->")
        output_types = self.sequence(self.tensor_type)
        self.expect("{")
        nodes = []
        while self.accept("let"):
            if len(nodes) >= MAX_NODES:
                self.error("Przekroczono limit liczby operacji multi.")
            nodes.append(self.node())
        self.expect("return")
        outputs = self.sequence(self.identifier)
        if (len(outputs) != len(output_types) or not outputs or len(set(outputs)) != len(outputs)
                or not self.defined.issuperset(outputs)):
            self.error("Niezgodna liczba, powtórzone lub nieznane wyniki net.")
        for name, spec in zip(outputs, output_types):
            g.output.append(helper.make_tensor_value_info(name, *spec))
        self.expect("}")
        if self.token:
            self.error("Nadmiarowy tekst po net.")
        self.check_aliases()
        g.node.extend(self.expand(nodes, g))
        called = {name for name, *_ in self.calls}
        unused = [name for name in self.functions if name not in called]
        if unused:
            raise ValueError(f"Nieużywana funkcja fn {unused[-1]!r}.")
        return model, ranges, pins


def _pins(path, ranges):
    found, missing = {}, set()
    for name, part in ranges.items():
        try:
            if part.location not in missing:
                found[name] = digest_external(path, part)
                continue
        except MissingExternal:
            missing.add(part.location)
        found[name] = None
    return found


def _counts(model):
    return Counter(f"{n.domain}.{n.op_type}" if n.domain else n.op_type for n in model.graph.node)


def _boundaries(original, model, operators):
    """Wyznacz granice rozwinięć. Poza nimi wymagaj tych samych węzłów i wag."""
    for field in ("input", "output", "initializer", "value_info"):
        if getattr(original.graph, field) != getattr(model.graph, field):
            raise ValueError(f"Rozwinięcie zmieniło pole grafu {field}.")
    nodes = model.graph.node
    spans = []
    pos = 0
    for index, old in enumerate(original.graph.node):
        if pos < len(nodes) and old.SerializeToString() == nodes[pos].SerializeToString():
            pos += 1
            continue
        if old.domain != "com.microsoft" or old.op_type not in operators:
            raise ValueError(f"Zmieniono węzeł {index} poza rozwinięciem.")
        start = pos
        available = set(old.input) - {""}
        pending = set(old.output) - {""}
        while pending:
            if pos == len(nodes):
                raise ValueError(f"Nie odtworzono wyjść węzła {index}.")
            step = nodes[pos]
            if step.domain or any(name and name not in available for name in step.input):
                raise ValueError(f"Obca operacja lub wejście w rozwinięciu węzła {index}.")
            available.update(step.output)
            pending.difference_update(step.output)
            pos += 1
        spans.append(dict(node=index, operator=old.op_type, start=start, count=pos-start))
    if pos != len(nodes):
        raise ValueError("Nadmiarowe instrukcje po rozwinięciu grafu.")
    return spans


def _summary(model, ranges, pins):
    opsets = {domain or "ai.onnx": version for domain, version in _imports(model).items()}
    return dict(kind="net multi", name=model.graph.name, opsets=opsets,
                inputs=len(model.graph.input), outputs=len(model.graph.output),
                nodes=len(model.graph.node), operators=dict(_counts(model)),
                external_tensors=len(ranges), external_bytes=sum(p.length for p in ranges.values()),
                unpinned_files=sorted({p.location for k, p in ranges.items() if not pins[k]}),
                inference_verified=False, optimization_enabled=False)


def _check_simplified(graph, positions, inferred):
    """Schemat ORT SimplifiedLayerNormalization v1 w domenie domyślnej."""
    specs = {w.name: (w.data_type, tuple(w.dims)) for w in graph.initializer}
    for port in (*graph.input, *graph.value_info, *graph.output):
        t = port.type.tensor_type
        specs[port.name] = (t.elem_type, _shape(t))
    specs.update(inferred)
    kinds = {"axis": A.INT, "epsilon": A.FLOAT, "stash_type": A.INT}
    floats = (T.FLOAT16, T.FLOAT, T.DOUBLE, T.BFLOAT16)
    for i in positions:
        node = graph.node[i]
        if (len(node.input) != 2 or not all(node.input)
                or not 1 <= len(node.output) <= 2 or not node.output[0]):
            raise ValueError("SimplifiedLayerNormalization wymaga dwóch wejść i 1–2 wyjść.")
        attrs = {a.name: a for a in node.attribute}
        if any(kinds.get(a.name) != a.type for a in node.attribute):
            raise ValueError("Niewłaściwy atrybut SimplifiedLayerNormalization.")
        axis = attrs["axis"].i if "axis" in attrs else -1
        stash = attrs["stash_type"].i if "stash_type" in attrs else T.FLOAT
        x, scale, y = (specs.get(name, (None, None)) for name in (*node.input, node.output[0]))
        inv = specs.get(node.output[1], (None, None)) if len(node.output) == 2 else (None, None)
        if (any(t is not None and t not in floats for t in (x[0], scale[0], y[0]))
                or scale[0] and y[0] and scale[0] != y[0]
                or stash not in (T.FLOAT, T.DOUBLE) or inv[0] not in (None, stash)):
            raise ValueError("Niewłaściwy typ portu lub stash_type SimplifiedLayerNormalization.")
        if x[1] is not None:
            rank = len(x[1])
            if not -rank <= axis < rank:
                raise ValueError("Oś SimplifiedLayerNormalization poza rangą wejścia.")
            if y[1] is not None and (len(y[1]) != rank or any(
                    a != b for a, b in zip(x[1], y[1]) if a is not None and b is not None)):
                raise ValueError("Niezgodne wymiary wyjścia SimplifiedLayerNormalization.")


def _check_inline(t):
    """Checker protobuf nie sprawdza długości raw_data względem wymiarów."""
    if (t.external_data or t.data_location != T.DEFAULT or t.HasField("segment")
            or len(t.dims) > 64 or any(d < 0 for d in t.dims)):
        raise ValueError(f"Niepoprawny osadzony tensor {t.name!r}.")
    count = math.prod(t.dims)
    bits = _BITS.get(t.data_type)
    if t.HasField("raw_data"):
        if bits is None or len(t.raw_data) != (count * bits + 7) // 8:
            raise ValueError(f"Niepoprawna długość raw_data tensora {t.name!r}.")
    elif bits is not None or t.data_type == T.STRING:
        # W polach typowanych INT2/4 i FLOAT4 są pakowane, FP6 ma po jednym
        # kodzie na int32, a liczby zespolone są parami składowych.
        if bits in (2, 4):
            count = (count * bits + 7) // 8
        if t.data_type in (T.COMPLEX64, T.COMPLEX128):
            count *= 2
        if len(getattr(t, helper.tensor_dtype_to_field(t.data_type))) != count:
            raise ValueError(f"Niezgodna liczba elementów tensora {t.name!r}.")


def _shape(t):
    if t.HasField("shape"):
        return tuple(d.dim_value if d.HasField("dim_value") and d.dim_value >= 0 else None
                     for d in t.shape.dim)
    return None


def _uncertain_axes(node, version, values):
    """Osie, dla których inferencja ONNX może podać inny rozmiar niż ORT."""
    if node.op_type not in ("Resize", "MaxPool", "AveragePool", "LpPool", "ConvTranspose"):
        return ()
    attrs = {a.name: a for a in node.attribute}
    if node.op_type == "Resize":
        pos = 1 if version == 10 else 2
        scales = values.get(node.input[pos]) if len(node.input) > pos else None
        if scales is not None and scales.data_type == T.FLOAT and len(scales.dims) == 1:
            # ONNX mnoży w double, a ORT w float. Np. 10 * float(1.3) po
            # zaokrągleniu w dół daje odpowiednio 12 i 13.
            if scales.dims[0] > 64:
                raise ValueError("Zbyt wiele osi Resize.")
            data = (struct.unpack(f"<{scales.dims[0]}f", scales.raw_data)
                    if scales.HasField("raw_data") else scales.float_data)
            axes = attrs["axes"].ints if "axes" in attrs else range(len(data))
            return [axis for axis, scale in zip(axes, data) if not scale.is_integer()]
    elif node.op_type in ("MaxPool", "AveragePool", "LpPool") and version < 22:
        # Starsze schematy nie odejmują ostatniego okna zaczynającego się w paddingu.
        if "ceil_mode" in attrs and attrs["ceil_mode"].i and "strides" in attrs:
            return (i + 2 for i, stride in enumerate(attrs["strides"].ints) if stride > 1)
    elif (node.op_type == "ConvTranspose" and "auto_pad" in attrs
          and attrs["auto_pad"].s in (b"SAME_UPPER", b"SAME_LOWER")
          and "output_padding" in attrs and "output_shape" not in attrs):
        return (i + 2 for i, pad in enumerate(attrs["output_padding"].ints) if pad)
    return ()


def _inference_graph(original, checked):
    """Wyodrębnij podgrafy ONNX na kopii bez podpowiedzi dla zwykłych węzłów."""
    g = checked.graph
    version = next(i.version for i in checked.opset_import if not i.domain)
    declared = {p.name: p for p in (*original.value_info, *original.output)}
    g.ClearField("value_info")
    g.ClearField("output")
    values = {w.name: w for w in g.initializer}
    used = set(values) | set(declared) | {v.name for v in g.input} | {k for n in g.node for k in n.output}
    counter = 0

    def fresh():
        nonlocal counter
        while True:
            counter += 1
            name = f"__aim_check_{counter}"
            if name not in used:
                return name

    # Nieznany schemat wycisza w ONNX kolejne błędy nawet w niezależnej
    # gałęzi. Tylko dla wyjść bez schematu wolno użyć deklaracji jako granicy.
    missing, nodes = set(), []
    index = None
    added = 0
    for node in g.node:
        if node.domain:
            outputs = node.output
            if (node.domain == "aim.ort" and version >= 15 and len(node.input) == 2
                    and all(node.input) and outputs and outputs[0]):
                # SimplifiedLayerNormalization ma kształt X i typ Scale.
                nodes.append(helper.make_node("CastLike", node.input, [outputs[0]]))
                outputs = outputs[1:]
            for name in outputs:
                if name and name in declared and declared[name].type.tensor_type.elem_type:
                    g.input.append(declared[name])
                elif name:
                    missing.add(name)
            continue
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value" and a.type == A.TENSOR:
                    values[node.output[0]] = a.t
        for axis in _uncertain_axes(node, version, values):
            # Gather po wektorze nieznanej długości usuwa tylko jeden wymiar
            # liczbowy. Ranga, typ i pozostałe osie są nadal sprawdzane także
            # w kolejnych operacjach. Taki węzeł nie trafia do wyniku.
            added += 1
            if added > MAX_NODES:
                raise ValueError("Zbyt duży graf kontrolny ONNX.")
            if index is None:
                index = fresh()
                g.input.append(helper.make_tensor_value_info(index, T.INT64, [None]))
            output = fresh()
            nodes.append(helper.make_node("Gather", [node.input[0], index], [output], axis=axis))
            node.input[0] = output
        nodes.append(node)
    del g.node[:]
    g.node.extend(nodes)
    for v in g.input:
        for d in v.type.tensor_type.shape.dim:
            if d.HasField("dim_value") and d.dim_value < 0:
                d.ClearField("dim_value")
    if missing:
        # Brak typu na granicy (np. tlwu bez value_info). Odzyskaj niezależnie
        # wyznaczalne typy, np. po Cast. Właściwa kontrola poniżej jest ścisła.
        partial = onnx.shape_inference.infer_shapes(checked, check_type=True)
        inferred = {v.name: v for v in partial.graph.value_info if v.type.tensor_type.elem_type}
        keep = []
        for node in g.node:
            if missing.isdisjoint(node.input):
                keep.append(node)
                continue
            for name in node.output:
                if name in inferred:
                    g.input.append(inferred[name])
                elif name:
                    missing.add(name)
        del g.node[:]
        g.node.extend(keep)


def _check_calls(calls, actual):
    """Porównaj granice funkcji z typami wyznaczonymi przez ONNX. Nieznane wymiary pomijamy."""
    for call, fn, args, outputs in calls:
        sizes = {}
        ports = [(arg, p.name, p.type.tensor_type.elem_type, _dims(p.type.tensor_type))
                 for arg, p in zip(args, fn.inputs, strict=True)]
        ports += [(out, name, dtype, shape) for out, name, (dtype, shape)
                  in zip(outputs, fn.results, fn.outputs, strict=True)]
        for value, name, dtype, shape in ports:
            found, dims = actual.get(value, (None, None))
            if found and found != dtype:
                raise ValueError(f"Niezgodny typ {name!r} w wywołaniu funkcji {call!r} "
                                 f"dla wartości {value!r}.")
            if dims is None or shape is None:
                continue
            # Ta sama nazwa wymiaru oznacza w jednym wywołaniu jedną liczbę.
            if len(dims) != len(shape) or any(
                    size is not None and dim is not None
                    and size != (sizes.setdefault(dim, size) if isinstance(dim, str) else dim)
                    for size, dim in zip(dims, shape)):
                raise ValueError(f"Niezgodny kształt {name!r} w wywołaniu funkcji {call!r} "
                                 f"dla wartości {value!r}.")


def _dims(t):
    if not t.HasField("shape"):
        return None
    return [d.dim_value if d.HasField("dim_value") else d.dim_param or None for d in t.shape.dim]


def _check_inferred(original, checked, special, calls):
    _inference_graph(original, checked)
    derived = onnx.shape_inference.infer_shapes(checked, check_type=True, strict_mode=True)
    actual = {v.name: (v.type.tensor_type.elem_type, _shape(v.type.tensor_type))
              for v in (*derived.graph.input, *derived.graph.value_info)}
    for w in derived.graph.initializer:
        actual[w.name] = (w.data_type, tuple(w.dims))
    if special:
        _check_simplified(original, special, actual)
    _check_calls(calls, actual)
    constants = {n.output[0] for n in original.node if not n.domain and n.op_type == "Constant"}
    outputs = {v.name for v in original.output}
    annotations = []
    for v in (*original.value_info, *original.output):
        if v.name not in actual or not v.type.HasField("tensor_type"):
            continue
        dtype, shape = actual[v.name]
        declared = v.type.tensor_type
        if dtype and declared.elem_type and declared.elem_type != dtype:
            raise ValueError(f"Niezgodny typ tensora {v.name!r} w deklaracji i grafie ONNX.")
        expected = _shape(declared)
        if shape is None or expected is None:
            continue
        # Eksportery oznaczają czasem pomocnicze wektory osi i wymiarów
        # jako skalary. Zachowaj adnotację i zgłoś ją, nigdy na wyjściu.
        if (v.name in constants and v.name not in outputs and dtype in (T.INT32, T.INT64)
                and expected == () and len(shape) == 1):
            annotations.append(v.name)
            continue
        if len(shape) != len(expected) or any(
                a != b for a, b in zip(shape, expected) if a is not None and b is not None):
            raise ValueError(f"Niezgodny kształt tensora {v.name!r} w deklaracji i grafie ONNX.")
    return annotations


def _unknown_operator(calls, version):
    """Po odmowie ONNX wskaż funkcję. Sam brak schematu nie wystarcza do odrzucenia operatora."""
    for name, fn, _, _ in calls:
        for node in fn.nodes:
            if (not isinstance(node, _Call) and not node.domain and node.op_type != "SimplifiedLayerNormalization"
                    and not onnx.defs.has(node.op_type, version, "")):
                return f"Nieznany operator {node.op_type!r} w funkcji {name!r} dla opset {version}. "
    return ""


def _has_iq(model):
    return any(i.domain == "aim.iq" for i in model.opset_import)


def _verified_pins(path, model, ranges):
    if _has_iq(model):
        from aim_lang.weights.iq import checked_pins
        return checked_pins(path, model, ranges)
    return _pins(path, ranges)


def _check_graph(model, ranges, calls=()):
    if _has_iq(model):
        from aim_lang.weights.iq import check_binding
        check_binding(model, ranges)
    # Nie przekazuj checkerowi ani inferencji ścieżek do plików. Zastąp
    # zewnętrzne inicjalizatory na kopii wyłącznie ich typami i kształtami.
    checked = onnx.ModelProto()
    checked.CopyFrom(model)
    g = checked.graph
    inline = []
    for w in g.initializer:
        if w.name in ranges:
            g.input.append(helper.make_tensor_value_info(w.name, w.data_type, list(w.dims)))
        else:
            _check_inline(w)
            inline.append(w)
    if ranges:
        g.ClearField("initializer")
        g.initializer.extend(inline)
    for node in g.node:
        for attr in node.attribute:
            if attr.type == A.TENSOR:
                _check_inline(attr.t)
    special = [i for i, n in enumerate(model.graph.node)
               if not n.domain and n.op_type == "SimplifiedLayerNormalization"]
    if special:
        checked.opset_import.append(helper.make_opsetid("aim.ort", 1))
        for i in special:
            g.node[i].domain = "aim.ort"
    # check_model wymaga obecności shape. Wypełnij pole jedynie na czas
    # kontroli struktury. Nie wolno podać skalaru zamiast nieznanej rangi
    # w niezależnej inferencji ani w zapisywanym modelu.
    unranked = [p.type.tensor_type for p in (*g.input, *g.output)
                if not p.type.tensor_type.HasField("shape")]
    for t in unranked:
        t.shape.SetInParent()
    try:
        onnx.checker.check_model(checked)
        for t in unranked:
            t.ClearField("shape")
        return _check_inferred(model.graph, checked, special, calls)
    except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as exc:
        hint = _unknown_operator(calls, _imports(model)[""])
        raise ValueError(f"{hint}Błąd struktury ONNX: {exc}") from exc


def translate_multi(path, dest, operators=(), blocks=False):
    """Odtwórz graf wyłącznie z kodu AIM i danych bez węzłów. Nie uruchamiaj go."""
    if path.suffix.lower() != ".onnx" or dest.suffix.lower() != ".aim" or not dest.parent.is_dir():
        raise ValueError("multi wymaga pliku .onnx i celu .aim w istniejącym katalogu.")
    via_link = path.is_symlink()
    path = path.resolve(strict=True)
    raw = read_limited(path)
    original = load_proto(raw)
    _imports(original)
    ranges = _ranges(original, path)
    if via_link and ranges:
        raise ValueError("Dla wag zewnętrznych podaj bezpośrednią ścieżkę modelu ONNX "
                         "zamiast dowiązania symbolicznego. Wagi są względne wobec tego pliku.")
    model = original
    lowered = {}
    spans = []
    if operators:
        from .ops import lower_model
        model = lower_model(original, operators=operators)
        spans = _boundaries(original, model, operators)
        counts = Counter(span["operator"] for span in spans)
        for op in operators:
            key = "com.microsoft." + op
            if not counts[op]:
                raise ValueError(f"Nie rozwinięto żadnego wystąpienia {key}.")
            lowered[key] = counts[op]
    targets = {dest.name.casefold(), *(dest.with_suffix(ext).name.casefold()
                                      for ext in (".aimdata", ".report.json", ".onnx"))}
    if any(part.location.casefold() in targets for part in ranges.values()):
        raise ValueError("Ścieżka wagi koliduje z plikiem wynikowym.")
    pins = _verified_pins(path, model, ranges)
    asset = dest.with_suffix(".aimdata")
    source, data = _format(model, asset.name, pins)
    rebuilt, checked, declared = _Multi(source).parse({asset.name: data}.__getitem__, dest)
    rebuilt_bytes = rebuilt.SerializeToString()
    if (rebuilt_bytes != model.SerializeToString()
            or checked != ranges or declared != pins):
        raise ValueError("Nie odtworzono dokładnie grafu ONNX z kodu AIM i danych.")
    report = _summary(rebuilt, ranges, pins)
    report["constant_scalar_annotations"] = _check_graph(rebuilt, ranges)
    report.update(reference_sha256=digest(raw), rebuilt_sha256=digest(rebuilt_bytes),
                  source_bytes_exact=raw == rebuilt_bytes, weights_verified=not report["unpinned_files"],
                  roundtrip_exact=True, original_graph_exact=original == rebuilt,
                  lowered=lowered, expansion_spans=spans, source_bytes=len(source.encode()),
                  data_bytes=len(data))
    if blocks:
        from .blocks import find_blocks
        report["blocks"] = find_blocks(rebuilt)
        split = find_blocks(rebuilt, unfused=True)
        if split.get("split_nodes"):
            report["blocks_unfused"] = split
    return {dest: source.encode(), asset: data}, report


def blocks_without_code(path, error):
    """Raport bloków dla grafu, którego --multi nie odtwarza (na przykład If): bez kodu AIM."""
    path = path.resolve(strict=True)
    raw = read_limited(path)
    model = load_proto(raw)
    from .blocks import find_blocks
    report = {"multi_error": error, "reference_sha256": digest(raw), "code_written": False,
              "blocks": find_blocks(model)}
    split = find_blocks(model, unfused=True)
    if split.get("split_nodes"):
        report["blocks_unfused"] = split
    return report


def read_multi(source, path, *, inspect=False):
    path = path.resolve(strict=True)

    def asset(name):
        target = (path.parent / name).resolve(strict=True)
        if target.parent != path.parent:
            raise ValueError("Plik .aimdata poza katalogiem programu.")
        return read_limited(target)

    parser = _Multi(source, Modules(path))
    model, ranges, pins = parser.parse(asset, path.with_suffix(".onnx"))
    if _has_iq(model):
        from aim_lang.weights.iq import check_binding
        check_binding(model, ranges, pins)
    report = _summary(model, ranges, pins)
    if parser.calls:
        # Funkcje znikają z ONNX, więc raport zachowuje ich nazwy i liczbę wywołań.
        report["functions"] = dict(Counter(name for name, *_ in parser.calls))
    report["weights_verified"] = not inspect
    if not inspect:
        if report["unpinned_files"]:
            raise ValueError("Brak skrótów wag. Uzupełnij pliki i ponów konwersję --multi.")
        report["constant_scalar_annotations"] = _check_graph(model, ranges, parser.calls)
        if _verified_pins(path, model, ranges) != pins:
            raise ValueError("Zewnętrzne wagi są niedostępne lub zmieniły się po konwersji.")
    return model, report
