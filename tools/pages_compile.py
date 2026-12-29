"""Budowa katalogu demonstracyjnego AIM dla GitHub Pages bez zapisu w examples/.

python tools/pages_compile.py --out dist/compiled-pages

Każdy wynik jest samodzielnym modelem. Kompilacja sekwencyjna zawsze używa
rzadkich macierzy (-O --layout sparse), również dla large/sort32.aim.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Moduły bez punktu wejścia korzystają z właściwego programu importującego.
READERS = {"modules/decision.aim": "modules/reader.aim",
           "modules/frame.aim": "modules/reader.aim",
           "symbols/decision.aim": "symbols/reader.aim"}

# Odtworzone i porównane bajt po bajcie z wynikiem treningu. Kompilacja
# awaryjna czyta bieżące źródło, gdy zmienił się którykolwiek z czterech plików.
TRAINED = {
    "planning/fit.aim": ("train.csv", "valid.csv", "shop.onnx",
                         "8abfd5caa60cf6d4f9f39c9c85f3c311a8e9a93b4a5fdc0c565201ece772ac4c"),
    "text9/context.aim": ("train.txt", "valid.txt", "model/language.onnx",
                          "e70d27169dd1a5fec64cef77d97cf8c541bf31eb75bba300a0f62a82cb193816"),
}


def iter_examples():
    """Posortowane ścieżki POSIX względem examples/.

    Strona uruchamia programy czytające bajty. Programy net z examples/net mają wejścia tensorowe.
    """
    names = (p.relative_to(EXAMPLES).as_posix() for p in EXAMPLES.rglob("*.aim") if p.is_file())
    yield from sorted(name for name in names if not name.startswith("net/"))


def _trained(name):
    source = EXAMPLES / name
    train, valid, model, expected = TRAINED[name]
    target = source.parent / model
    if not target.is_file():
        return None
    data = target.read_bytes()
    fingerprint = sha256()
    for path in (source, source.parent / train, source.parent / valid):
        fingerprint.update(sha256(path.read_text("utf-8-sig").encode()).digest())
    fingerprint.update(sha256(data).digest())
    return data if fingerprint.hexdigest() == expected else None


def _sequential(source, base):
    from compiler import compile_source
    from onnx_export import export_onnx

    return export_onnx(compile_source(source, base_dir=base, optimize=True, layout="sparse"))


def _with_classifier(program, name, layers, contract):
    """Zachowaj oryginalny skrypt, tryb adaptive i politykę z deklaracji AIM."""
    from compiler import compile_program
    from onnx_export import export_onnx
    from optimizer import optimize

    shape = (layers[0][0].shape[1], *(w.shape[0] for w, _ in layers))
    if (program.sizes[name] != shape or contract is None
            or tuple(program.training[name].classes or ()) != contract.classes):
        raise ValueError(f"Niezgodny układ sieci lub klasy modelu {name!r}.")
    program.training.pop(name)
    program.models[name] = layers
    program.contracts[name] = contract
    return export_onnx(optimize(compile_program(program, layout="sparse")))


def _symbols(path, source, tmp):
    from examples.symbols.prepare import make
    from compiler import Program

    make(tmp / "data")
    (tmp / "decision.aim").write_bytes(path.with_name("decision.aim").read_bytes())
    if path.name == "improve.aim":
        # Po treningu sprawdź ulepszone wagi tym samym czytnikiem co podstawowe.
        program = Program(source, tmp)
        program.train()
        model = program.trained["symbol"]
        reader = path.with_name("reader.aim").read_text("utf-8-sig")
        return _with_classifier(Program(reader, tmp), "symbol", model.layers, model.contract)
    return _sequential(source, tmp)


def _digit(path, source):
    from frame_compiler import _load_layers
    from compiler import Program
    from frame_io import metadata

    if path.parent.name == "lab2":
        trained = path.with_name("fields.batch4.onnx")
        # Ten starszy model nie zapisywał skrótu deklaracji treningowej.
        expected = "31f4e21c98f1bfe5346c3e55d24f6a9e519e8e02705f6ec4c71d21617485c52b"
        fingerprint = "69f25be36e50d8d1ea9fc38c213048bec3ac2f3df3d8c8ea5c1d4bb2fd7abad9"
        if sha256(trained.read_bytes()).hexdigest() != fingerprint:
            raise ValueError("Zweryfikuj nową wersję klasyfikatora Lab 02.")
    else:
        trained = ROOT / "site" / "weights" / f"{path.stem}.safetensors"
        expected = metadata(trained.read_bytes(), trained.suffix).get("source_sha256")
    if sha256(source.encode()).hexdigest() != expected:
        raise ValueError(f"Zmieniono źródło {path.name}. Odśwież wagi zgodnie z docs/kompilacja-strony.md.")
    layers, contract = _load_layers(trained)
    if contract is None or contract.features != tuple(f"r{i//8}c{i%8}" for i in range(64)):
        raise ValueError("Niezgodny układ 64 pól obrazu.")
    return _with_classifier(Program(source, path.parent), "digit", layers, contract)


def _compile(name):
    from aim_extensions import source_kind, compile_pair
    from frame_io import frame_source, plan_source

    path = EXAMPLES / READERS.get(name, name)
    source = path.read_text("utf-8-sig")
    if source_kind(source):
        return compile_pair(source, path.parent)[1]
    if plan_source(path):
        from planner import parse_plan
        return parse_plan(source, path.parent).compile()[1]
    if frame_source(path):
        from frame_compiler import compile_frames
        # Wariant f32 opublikowany razem z doświadczeniem Lab 03.
        precision = "f32" if name == "lab3/shoal.frame.aim" else "f64"
        return compile_frames(source, path.parent, precision=precision)[1]
    if name in ("digits/reader.aim", "digits/adaptive.aim", "lab2/fields.aim"):
        return _digit(path, source)
    if name in ("symbols/reader.aim", "symbols/improve.aim", "symbols/decision.aim"):
        with tempfile.TemporaryDirectory() as tmp:
            return _symbols(path, source, Path(tmp))
    if name == "tuning/read.aim":
        from tuning import tune
        with tempfile.TemporaryDirectory() as tmp:
            tune(path.with_name("signal.aim"), name="signal", hidden=[0, 4, 8],
                 output_prefix=Path(tmp)/"signal.signal.tuned")
            return _sequential(source, Path(tmp))
    if name == "tuning/signal.aim":
        # Deklaracja zawiera sam trening. Podaj wejście jak w read.aim.
        source += "\nfor b in input { print signal(b) }\n"
    if name == "text9/context.aim":
        from aim_text_train import build
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model"
            build(source, path.parent, dest)
            return (dest / "language.onnx").read_bytes()
    return _sequential(source, path.parent)


def compile_example(relative_path: str) -> bytes:
    """Zwróć samodzielny graf ONNX tego przykładu w postaci bajtów."""
    if relative_path not in iter_examples():
        raise ValueError(f"Nieznana ścieżka przykładu {relative_path!r}.")
    if relative_path in TRAINED:
        cached = _trained(relative_path)
        if cached is not None:
            return cached
    return _compile(relative_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    total = 0
    failed = []
    paths = list(iter_examples())
    for name in paths:
        path = (args.out / name).with_suffix(".onnx")
        if path.resolve().is_relative_to(EXAMPLES):
            parser.error("Wskaż katalog docelowy poza examples/.")
        try:
            raw = compile_example(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            total += len(raw)
            print(f"{len(raw):8} B  {name}", flush=True)
        except Exception as exc:
            failed.append(name)
            print(f"{name}: {exc}", file=sys.stderr)
    print(f"{len(paths)-len(failed)}/{len(paths)}  {total} B")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
