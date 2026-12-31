"""Kodowanie jednego rekordu z opisu zapisanego w modelu, bez pliku źródłowego."""

import json
from math import prod
from pathlib import Path
import sys

from .source import FIELD_BYTES, Field
from .schema import Question, RecordLayout, decode
from aim_lang.frames.program import metadata


MAX_JSON_BYTES = 1 << 20


def read_json(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Nie znaleziono pliku JSON {path}.")
    with path.open("rb") as stream:
        raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError(f"Plik {path} przekracza limit {MAX_JSON_BYTES} B.")
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    try:
        return decode(raw.decode(encoding))
    except ValueError as error:
        raise ValueError(f"Niepoprawny JSON w {path}. {error}") from error


def record_layout(meta, *, units=None):
    """Odtwórz pola w kolejności offsetów. Nazwy i szerokość pochodzą z tych samych wag."""
    kind = meta.get("aim.kind")
    if kind not in ("record", "decide") or "aim.layout" not in meta:
        raise ValueError("Dane po nazwach wymagają modelu record lub decide z aim.layout.")
    width_key = "aim.decide" if kind == "decide" else "aim.frames"
    desc = decode(meta.get(width_key, "null"))
    width = desc.get("width") if isinstance(desc, dict) else None
    if type(width) is not int or not 1 <= width <= 4096:
        raise ValueError(f"Niepoprawna szerokość rekordu w {width_key}.")
    layout = decode(meta["aim.layout"])
    if not isinstance(layout, dict) or not layout:
        raise ValueError("Oczekiwano niepustego opisu pól w aim.layout.")
    measures = None
    if meta.get("aim.format") == "18":
        measures = decode(meta.get("aim.measures", "null"))
        if (kind != "record" or "aim.action" in meta
                or not isinstance(measures, dict) or not measures):
            raise ValueError("Format 18 wymaga zwykłego rekordu i niepustego opisu aim.measures.")
    elif "aim.measures" in meta:
        raise ValueError("Opis aim.measures wymaga formatu 18.")
    domains = decode(meta.get("aim.resolve", "{}"))
    if ("aim.resolve" in meta and kind != "decide" or not isinstance(domains, dict)
            or domains.keys() - layout.keys()):
        raise ValueError("Niespójny opis dziedzin aim.resolve.")
    fields = {}
    for name, spec in layout.items():
        if not name.isidentifier() or not isinstance(spec, dict):
            raise ValueError(f"Niepoprawne pole {name!r} w aim.layout.")
        offset, size = spec.get("offset"), spec.get("size")
        element, shape = spec.get("element"), spec.get("shape")
        if (type(offset) is not int or not 0 <= offset < width
                or type(size) is not int or not 1 <= size <= width
                or not isinstance(element, str) or element not in FIELD_BYTES
                or not isinstance(shape, list) or len(shape) > 4
                or any(type(n) is not int or not 1 <= n <= width for n in shape)
                or size != prod(shape) * FIELD_BYTES[element]):
            raise ValueError(f"Niepoprawny rozmiar, kształt lub typ pola {name!r} w aim.layout.")
        if name in domains:
            d = domains[name]
            if (shape or element == "i16le" or not isinstance(d, list) or len(d) != 2
                    or any(type(n) is not int for n in d) or not 0 <= d[0] < d[1] <= 256**size):
                raise ValueError(f"Niepoprawna dziedzina pola {name!r} w aim.resolve.")
        fields[name] = Field(offset, size, element, tuple(shape))
    ordered = dict(sorted(fields.items(), key=lambda pair: pair[1].offset))
    cursor = 0
    for name, field in ordered.items():
        if field.offset != cursor:
            raise ValueError(f"Nieciągły układ aim.layout przy polu {name!r}.")
        cursor += field.size
    if cursor != width:
        raise ValueError(f"Rozmiar aim.layout nie zgadza się z {width_key}.width.")
    return RecordLayout(ordered, width, domains, units=units, measures=measures)


def run_values(args):
    from .extensions import Artifact, render

    suffix = args.model.suffix.lower()
    raw = args.model.read_bytes()
    meta = metadata(raw, suffix)
    units = read_json(args.units) if args.units else None
    if args.units and not isinstance(units, dict):
        raise ValueError("Opis jednostek musi być obiektem JSON.")
    layout = record_layout(meta, units=units)
    model = Artifact(raw, suffix)
    if model.width != layout.width:
        raise ValueError("Model wymaga innej szerokości niż aim.layout.")
    text = args.values
    if len(text.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError(f"Argument --values przekracza limit {MAX_JSON_BYTES} B.")
    values = read_json(text[1:]) if text.startswith("@") else decode(text)
    try:
        data = layout.encode(values)
    except Question as exc:
        if args.json or args.rows_json:
            print(json.dumps(dict(status="ASK", field=exc.field, question=str(exc)), ensure_ascii=False))
        else:
            print(f"ASK ({exc.field}): {exc}", file=sys.stderr)
        return 3
    render([model], args, data)
    return 0
