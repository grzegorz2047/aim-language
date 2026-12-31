"""Porównaj gotowe programy AIM. Dozwolona jest wymiana wartości jednej sieci."""

import json
from pathlib import Path

import numpy as np

from .contracts import policy_for
from .evaluation import embedded
from .replacement import check_graph, load_onnx_program, load_safe_program


def _allowed(artifact, name):
    _, network, _ = embedded(artifact, name)
    policy = policy_for(artifact, name)
    if policy == "immutable":
        return set()
    start = len(network.layers) - 1 if policy == "adaptive" else 0
    # Pełne nazwy, bez dopasowania prefiksów. Lista warstw przeszła przez read_layers.
    return {f"{network.prefix}layers.{i}.{field}" for i in range(start, len(network.layers))
            for field in ("weight", "bias")}


def _difference(key, allowed, before, after):
    if before == after:
        return 0
    if key not in allowed:
        raise ValueError(f"Zmieniono tensor spoza wskazanego klasyfikatora: {key}.")
    # Porównujemy każde cztery bajty float32, również przy zmianie +0 na -0.
    return int(np.count_nonzero(np.frombuffer(before, "<u4") != np.frombuffer(after, "<u4")))


def _safe(before, after, name):
    left, metadata = load_safe_program(before)
    right, other_metadata = load_safe_program(after)
    if (metadata or {}) != (other_metadata or {}):
        raise ValueError("Różne metadane plików SafeTensors.")
    if left.keys() != right.keys():
        raise ValueError("Różne zestawy tensorów SafeTensors.")
    allowed = _allowed(left, name)
    changes = {}
    for key in sorted(left):
        a, b = left[key], right[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"Zmieniono kształt lub typ tensora {key}.")
        count = _difference(key, allowed, a.tobytes(), b.tobytes())
        if count:
            changes[key] = count
    # Wczytaj też opis modelu po zmianie. Wymiary muszą pasować do cech i klas.
    _allowed(right, name)
    return len(left), allowed, changes


def _proto(message):
    return message.SerializeToString(deterministic=True)


def _onnx(before, after, name):
    left = load_onnx_program(before)
    right = load_onnx_program(after)
    for model in (left, right):
        check_graph(model)
    allowed = _allowed(left, name)
    if _allowed(right, name) != allowed:
        raise ValueError("Zmieniono przypisanie lub liczbę warstw klasyfikatora.")
    first, second = left.graph.initializer, right.graph.initializer
    if [t.name for t in first] != [t.name for t in second]:
        raise ValueError("Zmieniono nazwy, liczbę lub kolejność tensorów ONNX.")
    changes = {}
    for a, b in zip(first, second, strict=True):
        key = a.name
        if key in allowed:
            if a.data_type != b.data_type or a.dims != b.dims:
                raise ValueError(f"Zmieniono kształt lub typ tensora {key}.")
            # AIM przechowuje warstwy float32 w raw_data głównego grafu.
            if not a.HasField("raw_data") or not b.HasField("raw_data"):
                raise ValueError(f"Tensor {key} wymaga zapisu raw_data z eksportera AIM.")
            if len(a.raw_data) != len(b.raw_data):
                raise ValueError(f"Zmieniono długość danych tensora {key}.")
            count = _difference(key, allowed, a.raw_data, b.raw_data)
            if count:
                changes[key] = count
            a.ClearField("raw_data")
            b.ClearField("raw_data")
        if _proto(a) != _proto(b):
            raise ValueError(f"Zmieniono niedozwolone dane tensora ONNX: {key}.")
    checked = len(first)
    # Zestaw, kolejność i zawartość głównych inicjalizatorów porównano wyżej.
    # Pozostała część obejmuje również struktury wewnątrz Loop oraz If.
    for model in (left, right):
        model.graph.ClearField("initializer")
    if _proto(left) != _proto(right):
        raise ValueError("Zmieniono graf, podgrafy, porty lub metadane ONNX.")
    return checked, allowed, changes


def audit(before, after, *, name, require_change=False):
    """Pracuj na dwóch plikach w pamięci, bez wykonywania ani zapisu modelu."""
    before, after = Path(before), Path(after)
    suffix = before.suffix.lower()
    result = {"ok": False, "model": name}
    try:
        if suffix not in (".safetensors", ".onnx") or suffix != after.suffix.lower():
            raise ValueError("Porównaj dwa programy tego samego formatu ONNX lub SafeTensors.")
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("Podaj nazwę klasyfikatora z deklaracji model.")
        result["format"] = suffix[1:]
        from aim_lang.frames.program import kind
        if kind(before) == "plan" or kind(after) == "plan":
            from aim_lang.planning.planner import compare
        else:
            compare = _safe if suffix == ".safetensors" else _onnx
        n, allowed, changes = compare(before, after, name)
        if require_change and not changes:
            raise ValueError("Nie zmieniono żadnej wartości wskazanego klasyfikatora.")
    except (OSError, ValueError, KeyError) as error:
        return {**result, "error": str(error)}
    return {**result, "ok": True, "checked_tensors": n, "allowed_tensors": sorted(allowed),
            "changed_tensors": sorted(changes), "changed_values": sum(changes.values())}


def format_report(report, *, as_json=False):
    if as_json:
        return json.dumps(report, ensure_ascii=False, indent=2)
    if not report["ok"]:
        return f"aim audit: {report['error']}"
    lines = [f"OK: {report['model']} ({report['format']}), "
             f"porównano {report['checked_tensors']} tensorów."]
    if report["changed_tensors"]:
        lines.append(f"Liczba zmienionych wartości float32: {report['changed_values']}.")
        lines.extend(report["changed_tensors"])
    else:
        lines.append("Brak zmian w wagach.")
    return "\n".join(lines)
