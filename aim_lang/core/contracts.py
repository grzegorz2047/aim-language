"""Jawny opis kolejności cech wejściowych i klas w plikach AIM."""

from dataclasses import dataclass
import json

import numpy as np


KEY = "aim.contract"


def save_tensors(tensors, metadata=None):
    """Zapisz SafeTensors tak, by te same dane dawały zawsze te same bajty.

    Biblioteka zapisuje pola metadanych w losowej kolejności, a od bajtów pliku
    zależy skrót SHA-256 programu, do którego przypięty jest zapis stanu.
    """
    from safetensors.numpy import save

    raw = save(tensors, metadata=metadata)
    if not metadata:
        return raw
    end = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:end])
    header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
    text = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)
    return len(text).to_bytes(8, "little") + text + raw[end:]


def load_tensors(raw):
    """Odczytaj SafeTensors. Typ nieznany NumPy zgłoś jako błąd pliku."""
    from safetensors.numpy import load

    try:
        return load(raw)
    except KeyError as error:
        raise ValueError(f"Nieobsługiwany typ danych {error.args[0]} w pliku SafeTensors.") from error


def _names(values, kind, low):
    if (not isinstance(values, (tuple, list)) or not low <= len(values) <= 256
            or not all(isinstance(s, str) and s and s == s.strip() and s.isprintable()
                       and len(s) <= 128 for s in values) or len(set(values)) != len(values)):
        raise ValueError(f"Nazwy {kind} muszą być unikalne, niepuste i mieć do 128 znaków "
                         "bez znaków sterujących i skrajnych spacji.")
    return tuple(values)


@dataclass(frozen=True)
class Contract:
    features: tuple[str, ...]
    classes: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "features", _names(self.features, "cech", 1))
        object.__setattr__(self, "classes", _names(self.classes, "klas", 2))
        if "label" in self.features:
            raise ValueError("Nazwa label jest zarezerwowana dla numeru klasy w CSV.")

    def check_shape(self, inputs, outputs):
        if (len(self.features), len(self.classes)) != (inputs, outputs):
            raise ValueError(f"Opis musi zawierać nazwy {inputs} cech i {outputs} klas.")

    def describe(self):
        return {"input": "u8", "features": self.features, "classes": self.classes}

    @classmethod
    def parse(cls, schema):
        if (not isinstance(schema, dict) or set(schema) != {"input", "features", "classes"}
                or schema["input"] != "u8"):
            raise ValueError("Niepoprawny opis klasyfikatora. AIM wymaga wejść u8.")
        return cls(schema["features"], schema["classes"])


def encode(*, version=1, **fields):
    text = json.dumps({"version": version, **fields}, ensure_ascii=False, separators=(",", ":"))
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8)


def _unique_pairs(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Powtórzone pole opisu AIM.")
    return result


def decode(raw):
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.dtype != np.uint8:
            raise ValueError(f"Pole {KEY} wymaga wektora bajtów.")
        raw = raw.tobytes().decode("utf-8")
    try:
        data = json.loads(raw, object_pairs_hook=_unique_pairs)
    except (ValueError, RecursionError) as error:
        raise ValueError(f"Niepoprawny JSON w polu {KEY}.") from error
    if (not isinstance(data, dict) or type(data.get("version")) is not int
            or data["version"] not in (1, 2) or len(data) != 2
            or data["version"] == 2 and "models" not in data):
        raise ValueError(f"Nieznana wersja lub forma opisu {KEY}.")
    return data


def write_onnx_contract(model, tensor):
    model.metadata_props.add(key=KEY, value=tensor.tobytes().decode("utf-8"))


def read_onnx_contract(model):
    items = [p.value for p in model.metadata_props if p.key == KEY]
    if len(items) > 1:
        raise ValueError(f"Powtórzone pole {KEY} w modelu ONNX.")
    return items[0] if items else None


def program_entries(data):
    """Przypisz nazwom z kodu indeksy tensorów model.i.* i opis wejść/wyjść."""
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Brakuje nazwanych klasyfikatorów w programie AIM.")
    result = {}
    seen = set()
    fields = {"index", "name", "schema"}
    if data["version"] == 2:
        fields.add("policy")
    for entry in models:
        if not isinstance(entry, dict) or set(entry) != fields:
            raise ValueError("Niepoprawny wpis w wykazie modeli AIM.")
        index, name = entry["index"], entry["name"]
        if (type(index) is not int or index < 0 or index in seen
                or not isinstance(name, str) or not name.isidentifier() or name in result):
            raise ValueError("Niepoprawna lub powtórzona nazwa albo numer modelu AIM.")
        seen.add(index)
        policy = entry.get("policy", "replaceable")
        if policy not in ("immutable", "adaptive", "replaceable"):
            raise ValueError(f"Nieznana polityka zmiany wag modelu {name!r}.")
        schema = entry["schema"]
        if schema is not None or data["version"] == 1:
            schema = Contract.parse(schema)
        result[name] = (f"model.{index}.", schema, policy)
    return result


def program_models(data):
    return {name: (p, schema) for name, (p, schema, _) in program_entries(data).items()
            if schema is not None}


def policy_for(artifact, name):
    raw = artifact.get(KEY) if isinstance(artifact, dict) else read_onnx_contract(artifact)
    if raw is None:
        return "replaceable"
    entries = program_entries(decode(raw))
    return entries[name][2] if name in entries else "replaceable"


def format_version(weights):
    from .runtime import FORMAT_VERSION
    if any(k.endswith(".teach") for k in weights):
        return "3"
    if KEY in weights and decode(weights[KEY])["version"] == 2:
        return "3"
    return FORMAT_VERSION
