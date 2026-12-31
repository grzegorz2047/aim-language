"""Ogólny kompilator i wykonawca rastra AIM 7 (uint8[N-2] -> uint8[H, W])."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np

from aim_lang.frames.program import metadata as read_metadata, ort_session
from aim_lang.core.network import CompileError
from aim_lang.core.syntax import TOKEN, Tokens


RASTER_PLAN = "raster.plan"
RASTER_FORMAT = "7"
RASTER_KIND = "raster"

MAX_WIDTH = 512
MAX_HEIGHT = 512
MAX_PIXELS = 262_144
MAX_FIELDS = 64
MAX_OPS = 4096
MAX_BLOCK_DEPTH = 48
MAX_EXPR_DEPTH = 64
MAX_MEMORY_BYTES = 128 * 1024**2
INT32_LIMIT = 2**31 - 1

PRIORITY = {
    "||": 1,
    "&&": 2,
    "==": 3, "!=": 3, ">": 3, "<": 3, ">=": 3, "<=": 3,
    "+": 4, "-": 4,
    "*": 5, "/": 5, "%": 5,
}
ONNX_OPS = {
    "+": "Add", "-": "Sub", "*": "Mul", "/": "Div", "%": "Mod",
    "==": "Equal", ">": "Greater", "<": "Less",
    ">=": "GreaterOrEqual", "<=": "LessOrEqual",
    "and": "And", "or": "Or", "not": "Not", "abs": "Abs",
}
NUMPY_BINARY = {
    "+": np.add, "-": np.subtract, "*": np.multiply,
    "==": np.equal, "!=": np.not_equal,
    ">": np.greater, "<": np.less, ">=": np.greater_equal, "<=": np.less_equal,
    "and": np.logical_and, "or": np.logical_or,
}


def _require(ok: bool, message: str = "Niepoprawny opis rastra AIM.") -> None:
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Interval:
    """Przedział liczbowy albo typ logiczny dla węzła DAG."""

    kind: str  # "int" lub "bool"
    low: int
    high: int


BOOL_TYPE = Interval("bool", 0, 1)


def _int_type(low: int, high: int) -> Interval:
    _require(
        -INT32_LIMIT <= low <= high <= INT32_LIMIT,
        "Wynik wykracza poza zakres liczb rastra ±2147483647.",
    )
    return Interval("int", low, high)


def _mul_bounds(a: Interval, b: Interval) -> tuple[int, int]:
    products = (a.low * b.low, a.low * b.high, a.high * b.low, a.high * b.high)
    return min(products), max(products)


def _infer_op(
    op: str,
    args: tuple[Any, ...],
    types: list[Interval],
    *,
    width: int,
    height: int,
    fields: int,
) -> Interval:
    if op == "const":
        _require(len(args) == 1 and type(args[0]) is int, "Stała wymaga liczby całkowitej.")
        return _int_type(args[0], args[0])
    if op in ("true", "false"):
        _require(not args, "Stała logiczna nie przyjmuje argumentów.")
        return BOOL_TYPE
    if op == "field":
        _require(
            len(args) == 1 and type(args[0]) is int and 0 <= args[0] < fields,
            "Indeks pola poza zakresem rastra.",
        )
        idx = args[0]
        if idx == 0:
            return _int_type(0, width - 1)
        if idx == 1:
            return _int_type(0, height - 1)
        return _int_type(0, 255)

    def get(ref: Any) -> Interval:
        _require(type(ref) is int and 0 <= ref < len(types), "Niepoprawne odwołanie wstecz w planie rastra.")
        return types[ref]

    if op == "not":
        _require(len(args) == 1 and get(args[0]) == BOOL_TYPE, "Negacja wymaga wartości bool.")
        return BOOL_TYPE
    if op == "abs":
        _require(len(args) == 1 and get(args[0]).kind == "int", "abs wymaga liczby całkowitej.")
        a = get(args[0])
        return _int_type(0, max(abs(a.low), abs(a.high)))
    if op == "select":
        _require(len(args) == 3 and get(args[0]) == BOOL_TYPE, "select wymaga warunku bool i dwóch gałęzi.")
        a, b = get(args[1]), get(args[2])
        _require(a.kind == b.kind and a.kind in ("int", "bool"), "Niezgodne typy gałęzi select.")
        return BOOL_TYPE if a.kind == "bool" else _int_type(min(a.low, b.low), max(a.high, b.high))

    _require(len(args) == 2, f"Niepoprawna liczba argumentów dla operacji {op!r}.")
    a, b = get(args[0]), get(args[1])
    if op in ("and", "or"):
        _require(a == BOOL_TYPE and b == BOOL_TYPE, "Operator logiczny wymaga dwóch wartości bool.")
        return BOOL_TYPE
    _require(a.kind == "int" and b.kind == "int", f"Operator {op!r} wymaga dwóch liczb.")
    if op == "+":
        return _int_type(a.low + b.low, a.high + b.high)
    if op == "-":
        return _int_type(a.low - b.high, a.high - b.low)
    if op == "*":
        low, high = _mul_bounds(a, b)
        return _int_type(low, high)
    if op in ("/", "%"):
        _require(a.low >= 0, f"Operator {op!r} wymaga nieujemnej dzielnej (otrzymano min {a.low}).")
        _require(b.low >= 1, f"Dzielnik w operatorze {op!r} musi być zawsze dodatni (nawet w pominiętej gałęzi).")
        if op == "/":
            return _int_type(a.low // b.high, a.high // b.low)
        return _int_type(0, min(a.high, b.high - 1))
    _require(op in ("==", "!=", ">", "<", ">=", "<="), f"Nieznany operator rastra: {op!r}.")
    return BOOL_TYPE


class RasterPlan:
    """Acykliczny plan obliczeń jednego piksela z automatycznym dzieleniem osi."""

    def __init__(self, width: int, height: int, fields: int) -> None:
        _require(type(width) is int and 1 <= width <= MAX_WIDTH, f"Szerokość musi należeć do 1…{MAX_WIDTH}.")
        _require(type(height) is int and 1 <= height <= MAX_HEIGHT, f"Wysokość musi należeć do 1…{MAX_HEIGHT}.")
        _require(width * height <= MAX_PIXELS, f"Liczba pikseli przekracza limit {MAX_PIXELS}.")
        _require(type(fields) is int and 2 <= fields <= MAX_FIELDS, f"Szerokość rekordu musi należeć do 2…{MAX_FIELDS}.")
        self.width = width
        self.height = height
        self.fields = fields
        self.ops: list[tuple[Any, ...]] = []
        self.types: list[Interval] = []
        self.cache: dict[tuple[Any, ...], int] = {}
        self.result: int | None = None

    @property
    def params(self) -> int:
        return self.fields - 2

    def node(self, op: str, *args: Any) -> int:
        key = (op, *args)
        if key in self.cache:
            return self.cache[key]
        _require(len(self.ops) < MAX_OPS, f"Raster przekracza limit {MAX_OPS} operacji.")
        inferred = _infer_op(
            op, args, self.types,
            width=self.width, height=self.height, fields=self.fields,
        )
        index = len(self.ops)
        self.ops.append(key)
        self.types.append(inferred)
        self.cache[key] = index
        return index

    def type(self, ref: int) -> Interval:
        _require(type(ref) is int and 0 <= ref < len(self.types), "Niepoprawny indeks węzła rastra.")
        return self.types[ref]

    def finish(self, result: int) -> None:
        t = self.type(result)
        _require(
            t.kind == "int" and 0 <= t.low and t.high <= 255,
            f"Wyrażenie emit musi zawsze mieścić się w 0…255 (wykryto {t.low}…{t.high}).",
        )
        self.result = result

    def check_memory(self) -> int:
        """Oszacuj szczytowy koszt roboczych tablic [H, W] w bajtach (iteracyjnie)."""
        _require(self.result is not None, "Plan rastra nie ma wyjścia emit.")
        shapes = _infer_shapes(self.ops, self.width, self.height)
        est_bytes = self.width * self.height
        # Bezpieczne oszacowanie: pełne bufory żywe w czasie jednej ewaluacji.
        for s in shapes:
            elems = 1
            for dim in s:
                elems *= dim
            est_bytes += elems * 4
        _require(
            est_bytes <= MAX_MEMORY_BYTES,
            f"Raster przekracza budżet pamięci ({est_bytes} B > {MAX_MEMORY_BYTES} B).",
        )
        return est_bytes

    def prune(self) -> RasterPlan:
        """Zachowaj wyłącznie węzły osiągalne z emit (traversal w pełni iteracyjny)."""
        _require(self.result is not None, "Brak węzła wynikowego emit.")
        reachable = [False] * len(self.ops)
        stack = [self.result]
        while stack:
            cur = stack.pop()
            if reachable[cur]:
                continue
            reachable[cur] = True
            op, *args = self.ops[cur]
            if op in ("const", "true", "false", "field"):
                continue
            for arg in args:
                if not reachable[arg]:
                    stack.append(arg)
        pruned = RasterPlan(self.width, self.height, self.fields)
        remap: dict[int, int] = {}
        for idx, keep in enumerate(reachable):
            if not keep:
                continue
            op, *args = self.ops[idx]
            if op in ("const", "true", "false", "field"):
                remap[idx] = pruned.node(op, *args)
            else:
                remap[idx] = pruned.node(op, *(remap[a] for a in args))
        pruned.finish(remap[self.result])
        return pruned

    def manifest(self, source_sha256: str | None = None) -> dict[str, Any]:
        info: dict[str, Any] = {
            "width": self.width,
            "height": self.height,
            "fields": self.fields,
            "params": self.params,
            "ops": len(self.ops),
        }
        if source_sha256 is not None:
            info["source_sha256"] = source_sha256
        return info

    def encode_safetensors(self, source_sha256: str) -> bytes:
        from aim_lang.core.contracts import save_tensors as save

        compact = self.prune()
        compact.check_memory()
        tensors: dict[str, np.ndarray] = {}
        ops_payload: list[list[Any]] = []
        for idx, step in enumerate(compact.ops):
            if step[0] == "const":
                tensors[f"raster.c.{idx}"] = np.array([step[1]], dtype=np.int64)
                ops_payload.append(["const"])
            else:
                ops_payload.append(list(step))
        spec = {
            "version": 1,
            "width": compact.width,
            "height": compact.height,
            "fields": compact.fields,
            "ops": ops_payload,
            "result": compact.result,
        }
        raw_spec = json.dumps(spec, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        _require(len(raw_spec) <= 1024**2, "Opis planu rastra przekracza 1 MiB.")
        tensors[RASTER_PLAN] = np.frombuffer(raw_spec, dtype=np.uint8)
        meta = {
            "aim.kind": RASTER_KIND,
            "aim.format": RASTER_FORMAT,
            "aim.raster": json.dumps(compact.manifest(source_sha256), separators=(",", ":"), ensure_ascii=False),
            "source.sha256": source_sha256,
        }
        return save(tensors, metadata=meta)


def _broadcast_shape(shapes: list[tuple[int, ...]]) -> tuple[int, ...]:
    if not shapes:
        return ()
    ndim = max(len(s) for s in shapes)
    out = [1] * ndim
    for s in shapes:
        pad = (1,) * (ndim - len(s)) + s
        for i, dim in enumerate(pad):
            if dim == 1:
                continue
            if out[i] == 1:
                out[i] = dim
            elif out[i] != dim:
                raise ValueError("Niezgodne kształty broadcasting w planie rastra.")
    return tuple(out)


def _infer_shapes(ops: list[tuple[Any, ...]], width: int, height: int) -> list[tuple[int, ...]]:
    """Iteracyjnie wylicz kształty węzłów ([], [1, W], [H, 1], [H, W])."""
    shapes: list[tuple[int, ...]] = []
    for op, *args in ops:
        if op == "field":
            idx = args[0]
            if idx == 0:
                shapes.append((1, width))
            elif idx == 1:
                shapes.append((height, 1))
            else:
                shapes.append(())
        elif op in ("const", "true", "false"):
            shapes.append(())
        else:
            shapes.append(_broadcast_shape([shapes[a] for a in args]))
    return shapes


def _raster_tokens(source: str):
    return (
        (m.group(), m.start())
        for m in TOKEN.finditer(source)
        if not m.group().isspace() and not m.group().startswith("#")
    )


def _merge_branch(
    plan: RasterPlan,
    cond: int,
    then_val: int,
    else_val: int,
) -> int:
    if then_val == else_val or cond == plan.cache.get(("true",)):
        return then_val
    if cond == plan.cache.get(("false",)):
        return else_val
    return plan.node("select", cond, then_val, else_val)


class _RasterParser(Tokens):
    def __init__(self, source: str) -> None:
        super().__init__(source, _raster_tokens(source))
        self.expect("raster")
        self.row = self.identifier()
        self.expect(":")
        self.expect("[")
        self.expect("u8")
        self.expect(";")
        fields = self.bounded_literal("Liczba pól rekordu", 2, MAX_FIELDS)
        self.expect("]")
        self.expect("size")
        width = self.bounded_literal("Szerokość rastra", 1, MAX_WIDTH)
        height = self.bounded_literal("Wysokość rastra", 1, MAX_HEIGHT)
        if width * height > MAX_PIXELS:
            self.error(f"Liczba pikseli {width * height} przekracza limit {MAX_PIXELS}.")
        self.plan = RasterPlan(width, height, fields)
        self.true = self.node("true")
        self.false = self.node("false")
        self.locals: dict[str, int] = {}
        self.declared_types: dict[str, Any] = {}

    def node(self, op: str, *args: Any) -> int:
        try:
            return self.plan.node(op, *args)
        except ValueError as error:
            self.error(str(error))

    def const(self, value: int) -> int:
        return self.node("const", value)

    def negate(self, cond: int) -> int:
        if cond == self.true:
            return self.false
        if cond == self.false:
            return self.true
        return self.node("not", cond)

    def require_bool(self, ref: int) -> None:
        if self.plan.type(ref) != BOOL_TYPE:
            self.error("Oczekiwano warunku bool.")

    def atom(self, depth: int) -> int:
        if depth > MAX_EXPR_DEPTH:
            self.error(f"Za głęboko zagnieżdżone wyrażenie rastra (limit {MAX_EXPR_DEPTH}).")
        if self.accept("("):
            value = self.expression(depth + 1)
            self.expect(")")
            return value
        if self.accept("!"):
            return self.node("not", self.expression(depth + 1, 6))
        if self.accept("-"):
            return self.node("-", self.const(0), self.expression(depth + 1, 6))
        if self.accept("true"):
            return self.true
        if self.accept("false"):
            return self.false
        if self.token == "abs" and self.peek() == "(":
            self.advance()
            self.expect("(")
            inner = self.expression(depth + 1)
            self.expect(")")
            return self.node("abs", inner)
        if self.token.isdecimal():
            return self.const(self.bounded_literal("Liczba", 0, INT32_LIMIT))
        if self.token == self.row:
            self.advance()
            self.expect("[")
            idx = self.bounded_literal("Indeks pola", 0, self.plan.fields - 1)
            self.expect("]")
            return self.node("field", idx)
        if self.token in self.locals:
            name = self.token
            self.advance()
            return self.locals[name]
        self.error(f"Nieznana nazwa lub symbol {self.token!r} w wyrażeniu rastra.")

    def expression(self, depth: int = 0, minimum: int = 1) -> int:
        if depth > MAX_EXPR_DEPTH:
            self.error(f"Za głęboko zagnieżdżone wyrażenie rastra (limit {MAX_EXPR_DEPTH}).")
        left = self.atom(depth)
        while PRIORITY.get(self.token, 0) >= minimum:
            op = self.token
            self.advance()
            right = self.expression(depth + 1, PRIORITY[op] + 1)
            mapped = {"&&": "and", "||": "or"}.get(op, op)
            left = self.node(mapped, left, right)
        return left

    def block(self, depth: int = 0) -> tuple[int | None, bool]:
        """Zwróć (węzeł_emit lub None, czy_każda_ścieżka_wyemitowała)."""
        if depth > MAX_BLOCK_DEPTH:
            self.error(f"Zbyt głębokie zagnieżdżenie warunków rastra (limit {MAX_BLOCK_DEPTH}).")
        self.expect("{")
        outer_names = set(self.locals)
        outer_values = self.locals.copy()
        emitted_value: int | None = None
        always_emitted = False

        while self.token and self.token != "}":
            pos = self.pos
            if always_emitted:
                self.error("Niedostępny kod po instrukcji emit.", pos)
            if self.accept("let"):
                name = self.identifier()
                if name == self.row or name in self.locals:
                    self.error(f"Zajęta nazwa zmiennej {name!r}.", pos)
                target = None
                if self.accept(":"):
                    target = self.declared_type()
                self.expect("=")
                value = self.expression()
                t = self.plan.type(value)
                if target == "bool":
                    self.require_bool(value)
                elif target is not None and (t.kind != "int" or t.low < target[0] or t.high > target[1]):
                    self.error(f"Wartość {t.low}…{t.high} nie mieści się w typie zmiennej {name!r}.", pos)
                self.locals[name] = value
                if target is not None:
                    self.declared_types[name] = target
            elif self.accept("emit"):
                if emitted_value is not None or always_emitted:
                    self.error("Dozwolone jest tylko jedno emit na ścieżce wykonania.", pos)
                value = self.expression()
                t = self.plan.type(value)
                if t.kind != "int" or t.low < 0 or t.high > 255:
                    self.error(
                        f"emit wymaga wartości całkowitej w zakresie 0…255 (wykryto {t.low}…{t.high}).",
                        pos,
                    )
                emitted_value = value
                always_emitted = True
            elif self.accept("if"):
                cond = self.expression()
                self.require_bool(cond)
                before = self.locals.copy()
                # Gałąź then
                then_emit, then_done = self.block(depth + 1)
                then_locals = self.locals
                # Gałąź else
                self.locals = before.copy()
                if self.accept("else"):
                    else_emit, else_done = self.block(depth + 1)
                    else_locals = self.locals
                else:
                    else_emit, else_done = None, False
                    else_locals = before
                # Połącz zmienne istniejące przed if
                merged_locals: dict[str, int] = {}
                for key, old_val in before.items():
                    t_val = then_locals.get(key, old_val)
                    e_val = else_locals.get(key, old_val)
                    if then_done and not else_done:
                        merged_locals[key] = e_val
                    elif else_done and not then_done:
                        merged_locals[key] = t_val
                    else:
                        merged_locals[key] = _merge_branch(self.plan, cond, t_val, e_val)
                self.locals = merged_locals

                if then_done and else_done:
                    if emitted_value is not None or always_emitted:
                        self.error("Powtórzone emit na ścieżce wykonania.", pos)
                    assert then_emit is not None and else_emit is not None
                    emitted_value = _merge_branch(self.plan, cond, then_emit, else_emit)
                    always_emitted = True
                elif then_done != else_done:
                    self.error("Każda gałąź warunku musi albo kończyć się emit, albo żadna.", pos)
            elif self.token in self.locals:
                name = self.token
                self.advance()
                self.expect("=")
                value = self.expression()
                old_t = self.plan.type(self.locals[name])
                new_t = self.plan.type(value)
                if old_t.kind != new_t.kind:
                    self.error(f"Nie można zmienić rodzaju zmiennej {name!r}.", pos)
                target = self.declared_types.get(name)
                if target == "bool":
                    self.require_bool(value)
                elif target is not None and (new_t.kind != "int" or new_t.low < target[0] or new_t.high > target[1]):
                    self.error(f"Wartość {new_t.low}…{new_t.high} nie mieści się w typie zmiennej {name!r}.", pos)
                self.locals[name] = value
            else:
                self.error(
                    f"Instrukcja {self.token!r} jest niedozwolona w rastrze. "
                    "Dozwolone: let, przypisanie, if/else oraz emit.",
                    pos,
                )
            self.accept(";")
        self.expect("}")

        # Ogranicz zasięg lokalnych zmiennych utworzonych w bloku.
        self.locals = {k: v for k, v in self.locals.items() if k in outer_names}
        self.declared_types = {k: v for k, v in self.declared_types.items() if k in outer_names}
        # Jeśli blok niczego nie zmienił dla zmiennych spoza, nie szkodzi.
        _ = outer_values
        return emitted_value, always_emitted

    def parse(self) -> RasterPlan:
        emitted, done = self.block()
        self.accept(";")
        if self.token:
            self.error("Po deklaracji raster nie umieszczaj kolejnych instrukcji.")
        if not done or emitted is None:
            self.error("Program raster musi kończyć się instrukcją emit na każdej ścieżce wykonania.")
        self.plan.finish(emitted)
        return self.plan


def _export_onnx(plan: RasterPlan, source_sha256: str) -> bytes:
    """Wyeksportuj iteracyjnie plan rastra do samodzielnego grafu ONNX (opset 17)."""
    import onnx
    from onnx import TensorProto as T, helper as h
    from aim_lang.core.onnx_safety import protect_division
    from onnx.numpy_helper import from_array

    compact = plan.prune()
    compact.check_memory()
    nodes = []
    params: dict[str, np.ndarray] = {}
    const_cache: dict[tuple[str, tuple[int, ...], bytes], str] = {}
    names: list[str] = []

    def constant(value: Any, dtype: Any = np.int32) -> str:
        arr = np.asarray(value, dtype=dtype)
        key = (arr.dtype.str, arr.shape, arr.tobytes())
        if key not in const_cache:
            alias = f"c{len(const_cache)}"
            const_cache[key] = alias
            params[alias] = arr
        return const_cache[key]

    def emit_node(kind: str, inputs: list[str], out_name: str | None = None, **attrs: Any) -> str:
        target = out_name or f"v{len(nodes)}"
        nodes.append(h.make_node(kind, inputs, [target], **attrs))
        return target

    for op, *args in compact.ops:
        if op == "const":
            names.append(constant(args[0], np.int32))
        elif op in ("true", "false"):
            names.append(constant(op == "true", np.bool_))
        elif op == "field":
            idx = args[0]
            if idx == 0:
                names.append(constant(np.arange(compact.width, dtype=np.int32)[None, :], np.int32))
            elif idx == 1:
                names.append(constant(np.arange(compact.height, dtype=np.int32)[:, None], np.int32))
            else:
                scalar = emit_node("Gather", ["input", constant(idx - 2, np.int64)], axis=0)
                names.append(emit_node("Cast", [scalar], to=T.INT32))
        elif op == "!=":
            eq = emit_node("Equal", [names[args[0]], names[args[1]]])
            names.append(emit_node("Not", [eq]))
        elif op == "select":
            names.append(emit_node("Where", [names[args[0]], names[args[1]], names[args[2]]]))
        else:
            names.append(emit_node(ONNX_OPS[op], [names[a] for a in args]))

    assert compact.result is not None
    expanded = emit_node("Expand", [names[compact.result], constant([compact.height, compact.width], np.int64)])
    emit_node("Cast", [expanded], out_name="output", to=T.UINT8)

    graph = h.make_graph(
        nodes,
        "AIM Raster",
        [h.make_tensor_value_info("input", T.UINT8, [compact.params])],
        [h.make_tensor_value_info("output", T.UINT8, [compact.height, compact.width])],
        initializer=[from_array(v, k) for k, v in params.items()],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    h.set_model_props(
        model,
        {
            "aim.kind": RASTER_KIND,
            "aim.format": RASTER_FORMAT,
            "aim.raster": json.dumps(compact.manifest(source_sha256), separators=(",", ":"), ensure_ascii=False),
            "source.sha256": source_sha256,
        },
    )
    protect_division(model)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def _source_digest(source: str) -> str:
    return sha256(source.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def check_raster(source: str) -> dict[str, Any]:
    """Sprawdź poprawność źródła rastra i zwróć jego manifest bez zapisu plików."""
    plan = _RasterParser(source).parse().prune()
    plan.check_memory()
    return plan.manifest(_source_digest(source))


def compile_raster(source: str) -> tuple[bytes, bytes]:
    """Skompiluj źródło rastra do pary (SafeTensors, ONNX)."""
    digest = _source_digest(source)
    plan = _RasterParser(source).parse().prune()
    plan.check_memory()
    return plan.encode_safetensors(digest), _export_onnx(plan, digest)


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    _require(len(result) == len(items), "Powtórzone pole w planie rastra.")
    return result


def decode_raster(tensors: dict[str, np.ndarray]) -> RasterPlan:
    """Zweryfikuj strukturę, typy, zakresy i brak dzielenia przez zero przed wykonaniem."""
    _require(
        isinstance(tensors, dict)
        and RASTER_PLAN in tensors
        and all(isinstance(k, str) and isinstance(v, np.ndarray) for k, v in tensors.items()),
        "Oczekiwano słownika tensorów rastra AIM.",
    )
    raw_plan = tensors[RASTER_PLAN]
    _require(
        raw_plan.dtype == np.uint8 and raw_plan.ndim == 1 and raw_plan.size <= 1024**2,
        "Nieprawidłowy tensor opisu raster.plan.",
    )
    try:
        spec = json.loads(raw_plan.tobytes().decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Uszkodzony JSON opisu raster.plan.") from exc
    _require(
        isinstance(spec, dict)
        and set(spec) == {"version", "width", "height", "fields", "ops", "result"}
        and spec["version"] == 1,
        "Nieobsługiwana wersja lub pola raster.plan.",
    )
    plan = RasterPlan(spec["width"], spec["height"], spec["fields"])
    ops = spec["ops"]
    _require(isinstance(ops, list) and 1 <= len(ops) <= MAX_OPS, "Niepoprawna liczba operacji w raster.plan.")
    used = {RASTER_PLAN}
    for idx, entry in enumerate(ops):
        _require(isinstance(entry, list) and entry, "Niepoprawny zapis operacji w raster.plan.")
        op, *args = entry
        _require(isinstance(op, str), "Nazwa operacji musi być napisem.")
        if op == "const":
            _require(not args, "Stała w raster.plan nie powinna mieć wartości w JSON.")
            key = f"raster.c.{idx}"
            _require(key in tensors, f"Brak tensora stałej {key}.")
            t = tensors[key]
            _require(t.dtype == np.int64 and t.shape == (1,), f"Nieprawidłowy kształt/typ stałej {key}.")
            used.add(key)
            plan.node("const", int(t[0]))
        else:
            plan.node(op, *args)
    _require(set(tensors) == used, "Wykryto nieznane lub nadmiarowe tensory w pliku rastra.")
    plan.finish(spec["result"])
    plan.check_memory()
    return plan


def execute_raster_numpy(plan: RasterPlan, params: np.ndarray) -> np.ndarray:
    """Iteracyjnie wykonaj plan rastra w NumPy z opóźnionym broadcastingiem."""
    _require(plan.result is not None, "Plan rastra nie ma wyjścia emit.")
    values: list[np.ndarray] = []
    for op, *args in plan.ops:
        if op == "const":
            values.append(np.int32(args[0]))
        elif op in ("true", "false"):
            values.append(np.bool_(op == "true"))
        elif op == "field":
            idx = args[0]
            if idx == 0:
                values.append(np.arange(plan.width, dtype=np.int32)[None, :])
            elif idx == 1:
                values.append(np.arange(plan.height, dtype=np.int32)[:, None])
            else:
                values.append(np.int32(params[idx - 2]))
        elif op == "not":
            values.append(np.logical_not(values[args[0]]))
        elif op == "abs":
            values.append(np.abs(values[args[0]]))
        elif op == "select":
            values.append(np.where(values[args[0]], values[args[1]], values[args[2]]))
        elif op == "/":
            values.append(np.floor_divide(values[args[0]], values[args[1]]))
        elif op == "%":
            values.append(np.remainder(values[args[0]], values[args[1]]))
        else:
            values.append(NUMPY_BINARY[op](values[args[0]], values[args[1]]))
    out = np.broadcast_to(values[plan.result], (plan.height, plan.width))
    return np.ascontiguousarray(out, dtype=np.uint8)


class RasterProgram:
    """Uruchamia skompilowany raster SafeTensors lub ONNX."""

    def __init__(self, raw: bytes, suffix: str) -> None:
        meta = read_metadata(raw, suffix)
        _require(
            meta.get("aim.kind") == RASTER_KIND and meta.get("aim.format") == RASTER_FORMAT,
            "Oczekiwano pliku rastra AIM 7.",
        )
        try:
            spec = json.loads(meta.get("aim.raster", "null"))
        except json.JSONDecodeError as exc:
            raise ValueError("Uszkodzone metadane aim.raster.") from exc
        _require(isinstance(spec, dict), "Brak opisu aim.raster.")
        for key, limit in (("width", MAX_WIDTH), ("height", MAX_HEIGHT)):
            _require(type(spec.get(key)) is int and 1 <= spec[key] <= limit, f"Błędny wymiar {key}.")
        _require(spec["width"] * spec["height"] <= MAX_PIXELS, "Przekroczony limit pikseli.")
        _require(type(spec.get("params")) is int and 0 <= spec["params"] <= MAX_FIELDS - 2, "Błędna liczba parametrów.")
        self.spec = spec
        self.width: int = spec["width"]
        self.height: int = spec["height"]
        self.params: int = spec["params"]
        self.plan: RasterPlan | None = None
        self.session = None

        if suffix == ".onnx":
            self.session = ort_session(raw)
            inputs = self.session.get_inputs()
            outputs = self.session.get_outputs()
            _require(
                len(inputs) == 1
                and inputs[0].name == "input"
                and inputs[0].type == "tensor(uint8)"
                and inputs[0].shape == [self.params],
                "Niepoprawny port wejściowy rastra ONNX.",
            )
            _require(
                len(outputs) == 1
                and outputs[0].name == "output"
                and outputs[0].type == "tensor(uint8)"
                and outputs[0].shape == [self.height, self.width],
                "Niepoprawny port wyjściowy rastra ONNX.",
            )
        elif suffix == ".safetensors":
            from safetensors import SafetensorError
            from safetensors.numpy import load

            try:
                tensors = load(raw)
            except SafetensorError as exc:
                raise ValueError("Nieprawidłowy plik SafeTensors rastra.") from exc
            self.plan = decode_raster(tensors)
            _require(
                self.plan.width == self.width
                and self.plan.height == self.height
                and self.plan.params == self.params,
                "Metadane aim.raster nie zgadzają się z planem SafeTensors.",
            )
        else:
            raise ValueError("Obsługiwane formaty rastra to .safetensors i .onnx.")

    @classmethod
    def open(cls, path: str | Path) -> RasterProgram:
        p = Path(path)
        return cls(p.read_bytes(), p.suffix.lower())

    def run(self, params: bytes | bytearray | list[int] | tuple[int, ...] | np.ndarray = b"") -> np.ndarray:
        if isinstance(params, (bytes, bytearray)):
            data = np.frombuffer(params, dtype=np.uint8)
        elif isinstance(params, (list, tuple)):
            _require(
                all(type(v) is int and 0 <= v <= 255 for v in params),
                "Parametry rastra muszą być liczbami całkowitymi 0…255.",
            )
            data = np.array(params, dtype=np.uint8)
        elif isinstance(params, np.ndarray):
            _require(params.dtype == np.uint8 and params.ndim == 1, "Parametry rastra muszą być uint8[N].")
            data = params
        else:
            raise ValueError("Podaj parametry jako bytes, listę int lub uint8[N].")
        _require(
            data.shape == (self.params,),
            f"Oczekiwano {self.params} bajtów parametrów, otrzymano {data.size}.",
        )
        if self.session is None:
            assert self.plan is not None
            out = execute_raster_numpy(self.plan, data)
        else:
            (out,) = self.session.run(["output"], {"input": np.ascontiguousarray(data, dtype=np.uint8)})
        _require(
            out.dtype == np.uint8 and out.shape == (self.height, self.width),
            "Niepoprawny kształt lub typ obrazu wyjściowego.",
        )
        return out


def raster_source(path: str | Path) -> bool:
    """Wykryj nagłówek `raster nazwa: [u8; N] size W H {`."""
    tokens = [
        m.group()
        for m in TOKEN.finditer(Path(path).read_text(encoding="utf-8-sig"))
        if not m.group().isspace() and not m.group().startswith("#")
    ]
    return (
        len(tokens) >= 12
        and tokens[0] == "raster"
        and tokens[1].isidentifier()
        and tokens[2] == ":"
        and tokens[3] == "["
        and tokens[4] == "u8"
        and tokens[5] == ";"
    )
