"""Wybór architektury klasyfikatora na oddzielnym zbiorze walidacyjnym."""

import filecmp
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .compiler import Program, compile_program
from .models import export_classifier
from .replacement import _publish
from .training import fit


def _shapes(declared, hidden):
    hidden = tuple(hidden)
    if not hidden or any(type(n) is not int or not 0 <= n <= 256 for n in hidden):
        raise ValueError("Opcja --hidden wymaga liczb całkowitych od 0 do 256.")
    yield declared
    for width in sorted(set(hidden)):
        middle = (width,) if width else ()
        shape = (declared[0], *middle, declared[-1])
        if shape != declared:
            yield shape


def _save_pair(targets, blobs):
    """Przy kolizji drugiego pliku wycofaj pierwszy, jeśli nadal jest nasz."""
    with TemporaryDirectory(dir=targets[0].parent, prefix=".aim-") as directory:
        staged = [Path(directory) / str(i) for i in range(2)]
        for path, data in zip(staged, blobs, strict=True):
            path.write_bytes(data)
        first = staged[0].stat()
        _publish(staged[0], targets[0])
        try:
            _publish(staged[1], targets[1])
        except OSError:
            try:
                if os.path.samestat(first, targets[0].lstat()):
                    targets[0].unlink()
            except FileNotFoundError:
                pass
            raise


def tune(source, *, name, hidden, output_prefix=None):
    """Wytrenuj architektury wskazanego modelu i wyeksportuj najlepszy klasyfikator."""
    source = Path(source)
    if source.suffix.lower() != ".aim":
        raise ValueError("Podaj plik źródłowy z rozszerzeniem .aim.")
    from aim_lang.frames.program import require_sequential
    require_sequential(source, "tune")
    program = Program(source.read_text(encoding="utf-8-sig"), source.parent)
    if name not in program.training:
        raise ValueError("Wskaż przez --model nazwę klasyfikatora z blokiem train.")
    plan = program.training[name]
    if plan.validate is None:
        raise ValueError('Dobór modelu wymaga oddzielnej walidacji. Dodaj validate "validate.csv".')
    shapes = list(_shapes(program.sizes[name], hidden))
    prefix = source.with_suffix(f".{name}.tuned") if output_prefix is None else Path(output_prefix)
    if not prefix.name or prefix.name == "..":
        raise ValueError("Opcja --output-prefix wymaga nazwy pliku bez rozszerzenia.")
    targets = [prefix.with_name(prefix.name + ext) for ext in (".safetensors", ".onnx")]
    program.check_outputs(targets)
    for target in targets:
        if target.exists() or target.is_symlink():
            raise ValueError(f"Plik {target} już istnieje. Podaj nowy --output-prefix.")
    if not prefix.parent.is_dir():
        raise ValueError(f"Nie znaleziono katalogu wynikowego {prefix.parent}.")

    # Cały program musi być poprawny, ale uczymy wyłącznie wybrany model.
    compile_program(program, check_only=True)
    data, validation = program.base / plan.data, program.base / plan.validate
    if filecmp.cmp(data, validation, shallow=False):
        raise ValueError("Plik walidacyjny jest kopią treningowego. Wybierz inne próbki.")
    candidates = []
    best_key = None
    for shape in shapes:
        trained = fit(data, shape, epochs=plan.epochs, learning_rate=plan.learning_rate,
                      seed=plan.seed, validation=validation, classes=plan.classes,
                      weights=plan.weights, text_ngrams=plan.text_ngrams)
        parameters = sum(w.size + b.size for w, b in trained.layers)
        candidate = {"shape": list(shape), "parameters": parameters,
                     "correct": trained.correct, "validation_correct": trained.validation_correct}
        candidates.append(candidate)
        key = (-trained.validation_correct, parameters)
        if best_key is None or key < best_key:
            best_key, best, winner = key, candidate, trained

    _save_pair(targets, export_classifier(winner.layers, winner.contract))
    return {
        "model": name, "seed": plan.seed, "epochs": plan.epochs,
        "learning_rate": plan.learning_rate, "rows": winner.rows,
        "validation_rows": winner.validation_rows, "candidates": candidates, "best": best,
        "outputs": {p.suffix[1:]: str(p) for p in targets}, "warnings": program.warnings,
    }


def format_report(report, *, as_json=False):
    if as_json:
        return json.dumps(report, ensure_ascii=False, indent=2)
    lines = [f"Model {report['model']}", "wybór | warstwy | trening | walidacja | parametry"]
    for row in report["candidates"]:
        marker = "wybrano" if row == report["best"] else ""
        shape = " → ".join(map(str, row["shape"]))
        lines.append(f"{marker} | {shape} | {row['correct']}/{report['rows']} | "
                     f"{row['validation_correct']}/{report['validation_rows']} | "
                     f"{row['parameters']}")
    return "\n".join([*lines, *report["outputs"].values()])
