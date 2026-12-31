"""Ocena klasyfikatora lub nazwanej sieci osadzonej w programie AIM."""

import json
from pathlib import Path

import numpy as np

from .contracts import KEY, decode, program_models, read_onnx_contract
from .models import classifier_data, load_artifact
from .runtime import Network, read_layers, softmax
from .training import _read_csv


def _tensor_names(artifact):
    if isinstance(artifact, dict):
        return artifact.keys()
    return (t.name for t in artifact.graph.initializer)


def _program_index(artifact):
    raw = artifact.get(KEY) if isinstance(artifact, dict) else read_onnx_contract(artifact)
    if raw is None:
        raise ValueError("Program nie ma opisów klas. Dodaj classes w train i przebuduj program.")
    return program_models(decode(raw))


def embedded(artifact, name=None):
    """Czytaj jedynie warstwy wybranej sieci, bez wykonywania grafu programu."""
    index = _program_index(artifact)
    if name is None and len(index) == 1:
        name = next(iter(index))
    if name not in index:
        raise ValueError("Wybierz klasyfikator z programu. Dostępne nazwy: " + ", ".join(index))
    prefix, contract = index[name]
    if isinstance(artifact, dict):
        params = {k[len(prefix):]: v for k, v in artifact.items() if k.startswith(prefix + "layers.")}
    else:
        import onnx

        params = {}
        for tensor in artifact.graph.initializer:
            if tensor.data_location != onnx.TensorProto.DEFAULT or tensor.external_data:
                raise ValueError("Dane zewnętrzne ONNX nie są obsługiwane.")
            if tensor.name.startswith(prefix + "layers."):
                key = tensor.name[len(prefix):]
                if key in params or tensor.data_type != onnx.TensorProto.FLOAT:
                    raise ValueError("Wymagane są unikalne tensory warstw float32.")
                try:
                    params[key] = onnx.numpy_helper.to_array(tensor)
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError(f"Niepoprawny tensor ONNX {tensor.name}.") from error
    layers = read_layers(params)
    contract.check_shape(layers[0][0].shape[1], layers[-1][0].shape[0])
    return name, Network(prefix, layers), contract


def _ratio(count, total):
    return count / total if total else None


def evaluate(path, csv, *, name=None, threshold=0):
    """Macierz obejmuje wszystkie predykcje. Próg dotyczy podsumowania akceptacji."""
    if type(threshold) is not int or not 0 <= threshold <= 100:
        raise ValueError("Próg --threshold musi być liczbą całkowitą od 0 do 100.")
    path = Path(path)
    artifact = load_artifact(path)
    if any(k == "h0" or k.startswith("model.") and ".layers." in k
           for k in _tensor_names(artifact)):
        name, network, contract = embedded(artifact, name)
    else:
        if name is not None:
            raise ValueError("--model dotyczy wyłącznie klasyfikatora osadzonego w programie.")
        if path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("Plik klasyfikatora przekracza 8 MiB.")
        layers, contract = classifier_data(artifact)
        network = Network("", layers)

    width, count = network.shape
    x, y, header, _ = _read_csv(Path(csv), width, count)
    if contract and header != (*contract.features, "label"):
        columns = ", ".join((*contract.features, "label"))
        raise ValueError(f"Niezgodny nagłówek CSV. Wymagana kolejność kolumn: {columns}.")
    labels = contract.classes if contract else tuple(map(str, range(count)))
    matrix = np.zeros((count, count), dtype=np.int64)
    accepted = correct_accepted = 0
    for sample, truth in zip(x, y, strict=True):
        logits = network.logits(sample.astype(np.float32))
        predicted = int(logits.argmax())
        matrix[truth, predicted] += 1
        score = int(softmax(logits).max() * 100 + 0.5)
        if score >= threshold:
            accepted += 1
            correct_accepted += int(predicted == truth)
    per_class = []
    for i, label in enumerate(labels):
        matches = int(matrix[i, i])
        support = int(matrix[i].sum())
        predictions = int(matrix[:, i].sum())
        per_class.append({
            "index": i, "label": label, "support": support, "predicted": predictions,
            "correct": matches, "precision": _ratio(matches, predictions),
            "recall": _ratio(matches, support),
        })
    total = len(y)
    correct = int(matrix.trace())
    return {
        "model": name, "classes": list(labels), "features": list(contract.features) if contract else None,
        "rows": total, "correct": correct, "accuracy": correct / total,
        "confusion_matrix": matrix.tolist(), "per_class": per_class,
        "threshold": threshold, "accepted": accepted, "rejected": total - accepted,
        "accepted_correct": correct_accepted, "accepted_accuracy": _ratio(correct_accepted, accepted),
    }


def _percent(value):
    return "—" if value is None else f"{value:.2%}"


def format_report(report, *, as_json=False):
    if as_json:
        return json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    lines = []
    if report["model"]:
        lines.append(f"Klasyfikator w programie: {report['model']}")
    if not report["features"]:
        lines.append("Brak opisu cech i klas. Sprawdź ręcznie kolejność kolumn i etykiet.")
    lines.extend([
        f"Trafność: {report['correct']}/{report['rows']} ({_percent(report['accuracy'])})",
        f"Próg: {report['threshold']}%, przyjęte: {report['accepted']}, odrzucone: {report['rejected']}",
        f"Trafność przyjętych: {report['accepted_correct']}/{report['accepted']} "
        f"({_percent(report['accepted_accuracy'])})",
        "Macierz pomyłek dla wszystkich próbek (wiersze rzeczywiste, kolumny przewidywane)",
        "ID\t" + "\t".join(map(str, range(len(report["classes"])))),
    ])
    for i, row in enumerate(report["confusion_matrix"]):
        lines.append(f"{i}\t" + "\t".join(map(str, row)))
    lines.append("ID\tPróbki\tPrecyzja\tCzułość\tKlasa")
    for row in report["per_class"]:
        lines.append(f"{row['index']}\t{row['support']}\t{_percent(row['precision'])}\t"
                     f"{_percent(row['recall'])}\t{row['label']}")
    return "\n".join(lines)
