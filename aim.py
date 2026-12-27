"""AIM Language — kompilacja programu do otwartych wag i uruchamianie modeli."""

import argparse
from pathlib import Path
import sys
import tempfile


def byte_value(text):
    if not text.isascii() or not text.isdecimal() or len(text) > 3 or int(text) > 255:
        raise argparse.ArgumentTypeError("Podaj bajt jako liczbę dziesiętną od 0 do 255.")
    return int(text)


def write_outputs(targets, blobs):
    """Zapisz komplet obok źródła. W razie błędu przywróć poprzednie wersje."""
    pairs = list(zip(targets, blobs, strict=True))
    with tempfile.TemporaryDirectory(dir=targets[0].parent, prefix=".aim-") as directory:
        stage = Path(directory)
        for i, (target, blob) in enumerate(pairs):
            if target.exists():
                with target.open("r+b"):
                    pass
            (stage / str(i)).write_bytes(blob)
        replaced = []
        try:
            for i, (target, _) in enumerate(pairs):
                previous = None
                if target.exists() or target.is_symlink():
                    previous = target.replace(stage / f"old-{i}")
                replaced.append((target, previous))
                (stage / str(i)).replace(target)
        except OSError:
            for target, previous in reversed(replaced):
                if previous is None:
                    target.unlink(missing_ok=True)
                else:
                    previous.replace(target)
            raise
    for target, blob in pairs:
        print(f"{target}  ({len(blob)} B)")


def build(path, *, train_only=False, optimize=False):
    from safetensors.numpy import save
    from compiler import Program, compile_program
    from models import export_classifier
    from onnx_export import export_onnx

    if path.suffix.lower() != ".aim":
        raise ValueError("Podaj plik źródłowy z rozszerzeniem .aim.")
    program = Program(path.read_text(encoding="utf-8-sig"), path.parent)
    if train_only and not program.training:
        raise ValueError("Polecenie train wymaga przynajmniej jednego bloku train.")
    suffixes = (".safetensors", ".onnx")
    targets = [path.with_suffix(f".{name}{ext}") for name in program.training for ext in suffixes]
    if not train_only:
        prefix = ".opt" if optimize else ""
        targets.extend(path.with_suffix(prefix + ext) for ext in suffixes)
    program.dependencies.add(path.resolve())
    program.check_outputs(targets)
    weights = compile_program(program)
    blobs = []
    for name, result in program.trained.items():
        blobs.extend(export_classifier(result.layers))
        print(f"Trening {name}: {result.correct}/{result.rows}, strata {result.loss:.6f}")
        if result.validation_rows:
            print(f"Walidacja {name}: {result.validation_correct}/{result.validation_rows}")
    if not train_only:
        if optimize:
            from optimizer import optimize as optimize_weights

            before = sum(t.nbytes for t in weights.values())
            neurons = weights["b"].size
            weights = optimize_weights(weights)
            after = sum(t.nbytes for t in weights.values())
            print(f"Neurony ReLU: {neurons} → {weights['b'].size}")
            print(f"Dane tensorów: {before} B → {after} B (oszczędność {1 - after / before:.1%})")
        blobs.extend((save(weights), export_onnx(weights)))
        parameters = sum(t.size for name, t in weights.items()
                         if name in ("h0", "W", "b", "V") or ".layers." in name)
        print(f"Parametry sieci: {parameters}")
        learned = sum(t.size for name, t in weights.items() if ".layers." in name)
        if learned:
            print(f"W tym parametry klasyfikatorów: {learned}")
        if "steps_per_token" in weights:
            print(f"Budżet kroków na bajt lub EOF: {weights['steps_per_token'].item()}")
    write_outputs(targets, blobs)


def inspect_model(path):
    from models import load_model

    layers = load_model(path)
    sizes = [layers[0][0].shape[1], *(w.shape[0] for w, _ in layers)]
    print(f"Klasyfikator: {path}")
    print(f"Wejścia: {sizes[0]} (każde 0…255)")
    print("Warstwy: " + " → ".join(map(str, sizes)))
    print(f"Klasy: {sizes[-1]} (0…{sizes[-1] - 1})")
    print(f"Parametry float32: {sum(w.size + b.size for w, b in layers)}")


def trace_step(step, cursor, h, byte, advance, halt):
    active = ",".join(str(i) for i in h.nonzero()[0])
    event = "STOP" if halt else "NEXT" if advance else "·"
    if halt > 1:
        event = f"STOP status={int(halt)-1}"
    if byte is not None:
        event = f"OUT {bytes([byte])!r}"
    print(f"{step:4}  in={cursor}  h=[{active}]  {event}", file=sys.stderr)


def run(args):
    from runtime import infer, infer_onnx

    if args.stdin:
        data = sys.stdin.buffer.read()
    elif args.bytes is not None:
        data = bytes(args.bytes)
    else:
        data = args.text.encode("utf-8")
    ext = args.model.suffix.lower()
    if ext == ".safetensors":
        from safetensors import SafetensorError
        from safetensors.numpy import load

        try:
            weights = load(args.model.read_bytes())
        except SafetensorError as error:
            raise ValueError(f"Niepoprawny plik wag: {error}") from error
        result = infer(weights, data, trace_step if args.trace else None)
    elif ext == ".onnx":
        if args.trace:
            raise ValueError("Do śledzenia kroków użyj pliku .safetensors.")
        try:
            result = infer_onnx(args.model, data)
        except Exception as error:
            # ONNX Runtime reports errors via unrelated native exception types.
            raise ValueError(f"Błąd wykonania ONNX: {error}") from error
    else:
        raise ValueError("Podaj plik modelu .safetensors lub .onnx.")
    sys.stdout.buffer.write(result)


def main():
    parser = argparse.ArgumentParser(prog="aim", description=__doc__)
    parser.add_argument("--version", action="version", version="AIM Language 0.8")
    commands = parser.add_subparsers(dest="command", required=True)
    compiler = commands.add_parser("build", help="Utwórz .safetensors i .onnx obok źródła")
    compiler.add_argument("source", type=Path, metavar="PROGRAM.aim")
    compiler.add_argument("-O", "--optimize", action="store_true",
                          help="Zapisz program z mniejszymi wagami jako .opt.onnx i .opt.safetensors")
    trainer = commands.add_parser("train", help="Wytrenuj i zapisz same klasyfikatory")
    trainer.add_argument("source", type=Path, metavar="PROGRAM.aim")
    inspector = commands.add_parser("inspect", help="Sprawdź klasyfikator przed importem")
    inspector.add_argument("model", type=Path)
    runner = commands.add_parser("run", help="Wykonaj model")
    runner.add_argument("model", type=Path)
    inputs = runner.add_mutually_exclusive_group()
    inputs.add_argument("text", nargs="?", default="", help="Tekst wejściowy UTF-8")
    inputs.add_argument("--stdin", action="store_true", help="Czytaj surowe bajty ze stdin")
    inputs.add_argument("--bytes", nargs="+", type=byte_value, metavar="N",
                        help="Podaj bajty jako liczby 0–255 oddzielone spacjami")
    runner.add_argument("--trace", action="store_true", help="Pokaż kroki .safetensors na stderr")
    args = parser.parse_args()
    try:
        if args.command in ("build", "train"):
            build(args.source, train_only=args.command == "train",
                  optimize=args.command == "build" and args.optimize)
        elif args.command == "inspect":
            inspect_model(args.model)
        else:
            run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"aim: {error}\n")
    except ModuleNotFoundError as error:
        parser.exit(1, f"aim: Brak modułu {error.name}. Zainstaluj pakiety z requirements.txt.\n")


if __name__ == "__main__":
    # Również przy przekierowaniu do pliku lub potoku w Windows.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
