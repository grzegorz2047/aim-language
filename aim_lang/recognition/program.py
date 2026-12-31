"""AIM 6.0. Deklaracja recognize, kompilacja, kontrola grafu i wykonanie."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load
from aim_lang.core.contracts import save_tensors as save

from .runtime import (PORTS, STATUS, PREFIX, CLASSES, PIXELS, Spec, checked_rows,
                                 constants, execute, require)
from aim_lang.core.runtime import read_layers
from aim_lang.core.syntax import TOKEN, Tokens


def _parse(source, base_dir):
    tokens = ((m[0], m.start()) for m in TOKEN.finditer(source)
              if not m[0].isspace() and not m[0].startswith("#"))
    s = Tokens(source, tokens)
    s.expect("recognize")
    name = s.identifier()
    s.expect("{")
    s.expect("fields")
    fields = s.bounded_literal("fields", 1, 8)
    s.accept(";")
    s.expect("model")
    model = s.model_name()
    s.expect("from")
    path = Path(base_dir) / s.path()
    s.accept(";")
    s.expect("top")
    s.expect("(")
    s.expect(model)
    s.expect(",")
    top = s.bounded_literal("top", 1, CLASSES)
    s.expect(")")
    s.expect("scale")
    scale = s.bounded_literal("scale", 1, 1024)
    s.accept(";")
    limit = 1
    if s.accept("propose"):
        s.expect("limit")
        limit = s.bounded_literal("limit", 1, 8)
        s.accept(";")
    tables = {"identity": tuple(range(CLASSES))}
    while s.accept("table"):
        key = s.identifier()
        if key in tables or key == model or len(tables) > fields:
            s.error(f"Powtórzona, zajęta lub nadmiarowa tabela {key!r}.")
        s.expect("=")
        s.expect("[")
        row = []
        for i in range(CLASSES):
            if i:
                s.expect(",")
            row.append(s.bounded_literal("Pozycja tabeli", 0, 65535))
        s.expect("]")
        s.accept(";")
        tables[key] = tuple(row)
    s.expect("check")
    s.expect("sum")
    s.expect("(")
    rules = []
    for i in range(fields):
        if i:
            s.expect(",")
        if s.token not in tables:
            s.error(f"Użyj tabeli dla pozycji {i}. W check dozwolone są wyłącznie nazwy tabel.")
        rules.append(tables[s.identifier()])
    s.expect(")")
    s.expect("%")
    modulus = s.bounded_literal("Moduł", 2, 65535)
    s.expect("==")
    remainder = s.bounded_literal("Reszta", 0, modulus - 1)
    s.accept(";")
    s.expect("threshold")
    threshold = s.bounded_literal("Próg w milionowych", 0, 1_000_000)
    s.accept(";")
    s.expect("}")
    s.accept(";")
    if s.token:
        s.error("Po deklaracji recognize nie umieszczaj innych instrukcji.")
    try:
        return Spec(name, model, fields, top, scale, limit, modulus, remainder,
                    threshold, tuple(rules)), path
    except ValueError as exc:
        s.error(str(exc))


def recognition_dependencies(source, base_dir="."):
    return {_parse(source, base_dir)[1].resolve()}


def _reader(path):
    from aim_lang.frames.compiler import _load_layers
    layers, contract = _load_layers(path)
    require(layers[0][0].shape[1] == PIXELS and layers[-1][0].shape[0] == CLASSES,
            "Wymagany czytnik 64 pikseli i dziesięciu klas.")
    if contract is not None:
        require(contract.classes == tuple(map(str, range(CLASSES))) and
                contract.features == tuple(f"r{i}c{j}" for i in range(8) for j in range(8)),
                "Wymagana kolejność cech r0c0…r7c7 i klas 0…9.")
    return layers


def check_recognition(source, base_dir="."):
    spec, path = _parse(source, base_dir)
    _reader(path)
    return spec.describe()


def _metadata(spec):
    return {"aim.kind": "recognize", "aim.format": "6",
            "aim.recognize": json.dumps(spec.describe(), ensure_ascii=False, separators=(",", ":"))}


def _parameters(spec, layers):
    params = constants(spec)
    for i, (w, bias) in enumerate(layers):
        params[f"{PREFIX}layers.{i}.weight"] = np.ascontiguousarray(w)
        params[f"{PREFIX}layers.{i}.bias"] = np.ascontiguousarray(bias)
    return params


def _encode(spec, layers, suffix):
    params = _parameters(spec, layers)
    if suffix == ".safetensors":
        return save(params, metadata=_metadata(spec))
    from .graph import export
    return export(spec, params, _metadata(spec))


def compile_recognition(source, base_dir="."):
    """Sprawdź źródło, wczytaj czytnik i skompiluj oba formaty bez zapisu."""
    spec, path = _parse(source, base_dir)
    layers = _reader(path)
    return _encode(spec, layers, ".safetensors"), _encode(spec, layers, ".onnx")


def _spec(metadata):
    try:
        body = json.loads(metadata["aim.recognize"])
        fields = {k: body[k] for k in Spec.__dataclass_fields__}
        fields["tables"] = tuple(tuple(row) for row in fields["tables"])
        spec = Spec(**fields)
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise ValueError("Niepoprawny opis czytnika.") from exc
    require(_metadata(spec) == metadata, "Niezgodne metadane czytnika.")
    return spec


def _decode(raw, suffix):
    from aim_lang.frames.program import metadata

    require(suffix in (".safetensors", ".onnx") and 0 < len(raw) <= 8 * 1024**2,
            "Wskaż model czytnika ONNX lub SafeTensors do 8 MiB.")
    spec = _spec(metadata(raw, suffix))
    if suffix == ".onnx":
        import onnx
        from aim_lang.core.replacement import _require_inline_tensors
        model = onnx.load_model_from_string(raw)
        _require_inline_tensors(model)
        params = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer
                  if t.name.startswith(PREFIX)}
    else:
        try:
            params = load(raw)
        except SafetensorError as exc:
            raise ValueError("Niepoprawne tensory czytnika.") from exc
        fixed = {k: v for k, v in params.items() if not k.startswith(PREFIX)}
        expected = constants(spec)
        require(fixed.keys() == expected.keys() and all(
            fixed[k].dtype == v.dtype and np.array_equal(fixed[k], v) for k, v in expected.items()),
            "Niezgodna reguła, stałe rankingu lub progi.")
    layers = read_layers({k[len(PREFIX):]: v for k, v in params.items() if k.startswith(PREFIX)})
    require(layers[0][0].shape[1] == PIXELS and layers[-1][0].shape[0] == CLASSES,
            "Błędne wymiary sieci.")
    if suffix == ".onnx":
        require(model.SerializeToString(deterministic=True) == _encode(spec, layers, suffix),
                "Zmieniony graf, reguła wyboru lub progi czytnika.")
    return spec, layers


def inspect_recognition(raw, suffix):
    spec, layers = _decode(raw, suffix)
    return {"kind": "recognize", "format_version": "6", "file_bytes": len(raw), **spec.describe(),
            "weights": sum(w.size + b.size for w, b in layers), "ports": list(PORTS),
            "statuses": list(STATUS)}


def run_recognition(safe, rows):
    """Uruchom samodzielny program SafeTensors na uint8[B,64*fields]."""
    spec, layers = _decode(safe, ".safetensors")
    return execute(spec, layers, rows)


@dataclass
class Reader:
    """Przygotuj raz i używaj dla kolejnych partii."""

    spec: Spec
    layers: tuple
    session: object = None

    @classmethod
    def from_bytes(cls, raw, suffix):
        spec, layers = _decode(raw, suffix)
        if suffix == ".safetensors":
            return cls(spec, layers)
        from aim_lang.frames.program import ort_session
        return cls(spec, layers, ort_session(raw))

    @classmethod
    def open(cls, path):
        p = Path(path)
        if p.suffix.lower() == ".aim":
            safe, _ = compile_recognition(p.read_text("utf-8-sig"), p.parent)
            return cls.from_bytes(safe, ".safetensors")
        return cls.from_bytes(p.read_bytes(), p.suffix.lower())

    def run(self, rows):
        checked_rows(self.spec, rows)
        # TopK przy B=0 może przerwać proces w ORT 1.24.4 CPU. Wykonawca
        # referencyjny zachowuje kształty i typy wszystkich pustych portów.
        if self.session is None or len(rows) == 0:
            return execute(self.spec, self.layers, rows)
        return tuple(self.session.run(list(PORTS), {"input": rows}))


def reader_cli(argv):
    from .report import main
    return main(argv)
