"""Przenieś do kopii programu ostatnią warstwę wyuczoną w jednym strumieniu."""

import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .audit import audit
from .contracts import policy_for
from .evaluation import embedded, evaluate
from .models import export_classifier
from .replacement import _publish, check_graph, load_onnx_program, load_safe_program, replace
from .runtime import classifiers, learned_heads
from .streaming import Stream


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _classifier(program, state, name):
    if program.suffix.lower() == ".onnx":
        from onnx.numpy_helper import to_array

        artifact = load_onnx_program(program)
        check_graph(artifact)
        # Tablice etykiet i zera do nieaktywnych wywołań dodaje wyłącznie eksporter ONNX.
        weights = {t.name: to_array(t) for t in artifact.graph.initializer
                   if t.name == "h0" or (t.name.startswith("model.")
                                         and not t.name.endswith((".labels", ".idle")))}
    else:
        artifact, _ = load_safe_program(program)
        weights = artifact
    if policy_for(artifact, name) != "adaptive":
        raise ValueError(f"Wskaż nazwę modelu adaptive. Wybrano {name!r}.")
    _, network, contract = embedded(artifact, name)
    stream = Stream.open(program)
    stream.load_state(state)
    # Pomiń całą pamięć sterowania, w tym pozycję w ramce i licznik instrukcji.
    tail = stream._snapshot_state()[weights["h0"].size:]
    models = classifiers(weights)
    heads = learned_heads(models, tail)
    if network.prefix not in heads:
        raise ValueError(f"Model {name!r} nie ma pamięci uczenia. Sprawdź instrukcje learn.")
    layers = (*network.layers[:-1], heads[network.prefix])
    groups = [m.prefix + "members" for m in models if len(m.members) > 1
              and any(n.prefix == network.prefix for n in m.members)]
    return export_classifier(layers, contract)[0], groups


def _summary(program, data, name, threshold):
    result = evaluate(program, data, name=name, threshold=threshold)
    summary = {k: result[k] for k in ("rows", "correct", "accepted", "accepted_correct", "rejected")}
    summary["accepted_errors"] = result["accepted"] - result["accepted_correct"]
    summary["per_class"] = result["per_class"]
    return summary


def _validate(csv, snapshot, original, candidate, name, threshold, per_class):
    # Obie sieci muszą otrzymać identyczne dane również podczas długiej walidacji.
    shutil.copyfile(csv, snapshot)
    try:
        before = _summary(original, snapshot, name, threshold)
        after = _summary(candidate, snapshot, name, threshold)
    except ValueError as error:
        raise ValueError(f"Walidacja {csv}: {str(error).replace(str(snapshot), str(csv))}") from error
    if not after["accepted"]:
        raise ValueError(f"Walidacja {csv}: po zmianie nie przyjęto żadnej próbki.")
    for key, label in (("correct", "trafne ogółem"), ("accepted_correct", "trafne przyjęte"),
                       ("accepted_errors", "błędne przyjęte")):
        old, new = before[key], after[key]
        if (new > old if key == "accepted_errors" else new < old):
            raise ValueError(f"Walidacja {csv}: pogorszenie wyniku ({label} {old} → {new}).")
    if per_class:
        for old, new in zip(before["per_class"], after["per_class"], strict=True):
            if old["support"] == 0:
                raise ValueError(f"Walidacja {csv}: brak przykładów klasy {old['label']!r}.")
            if new["correct"] < old["correct"]:
                raise ValueError(f"Walidacja {csv}: spadek trafień klasy {old['label']!r} "
                                 f"({old['correct']} → {new['correct']}).")
    return {"csv": str(csv), "sha256": _digest(snapshot), "before": before, "after": after}


def promote(program, state, *, name, validation, threshold=0, per_class=False, output=None):
    """Opublikuj nową kopię tylko po audycie i sprawdzeniu wszystkich zestawów CSV."""
    program = Path(program)
    if program.suffix.lower() not in (".safetensors", ".onnx"):
        raise ValueError("Podaj gotowy program .safetensors lub .onnx.")
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("Podaj nazwę modelu adaptive.")
    if type(threshold) is not int or not 0 <= threshold <= 100:
        raise ValueError("Próg --threshold musi być liczbą całkowitą od 0 do 100.")
    if isinstance(validation, (str, Path)):
        validation = [validation]
    files = [Path(path) for path in validation] if validation is not None else []
    if not files:
        raise ValueError("Wymagany jest co najmniej jeden zbiór --validate.")
    dest = Path(output) if output is not None else program.with_suffix(".learned" + program.suffix)
    if dest.suffix.lower() != program.suffix.lower():
        raise ValueError("Rozszerzenie kopii musi być takie samo jak rozszerzenie programu.")
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"Plik {dest} już istnieje. Podaj nową nazwę przez --output.")

    with TemporaryDirectory(dir=dest.parent, prefix=".aim-promote-") as directory:
        root = Path(directory)
        original = root / ("base" + program.suffix)
        # Ten sam obraz programu wyznacza skrót stanu, układ wag i punkt odniesienia audytu.
        shutil.copyfile(program, original)
        saved = root / "state"
        shutil.copyfile(state, saved)
        network = root / "head.safetensors"
        data, groups = _classifier(original, saved, name)
        network.write_bytes(data)
        candidate = replace(original, name, network)
        check = audit(original, candidate, name=name, require_change=True)
        if not check["ok"]:
            raise ValueError(f"Audyt modelu {name!r}: {check['error']}")
        results = [_validate(csv, root / "data.csv", original, candidate, name, threshold, per_class)
                   for csv in files]
        hashes = {"program": _digest(original), "state": _digest(saved), "output": _digest(candidate)}
        _publish(candidate, dest)
    return {"ok": True, "model": name, "output": str(dest), "threshold": threshold,
            "per_class": per_class, "ensembles": groups, "sha256": hashes,
            "audit": check, "validation": results}
