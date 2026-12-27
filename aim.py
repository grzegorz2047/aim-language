"""AIM Language — kompilacja programu do otwartych wag i uruchamianie modeli."""

import argparse
from pathlib import Path
import sys


def build(path):
    from safetensors.numpy import save
    from compiler import compile_source
    from onnx_export import export_onnx

    if path.suffix.lower() != ".aim":
        raise ValueError("Podaj plik źródłowy z rozszerzeniem .aim.")
    weights = compile_source(path.read_text(encoding="utf-8-sig"))
    model = export_onnx(weights)
    tensors = save(weights)
    print(f"{sum(t.size for t in weights.values())} parametrów float32")
    for ext, blob in ((".safetensors", tensors), (".onnx", model)):
        target = path.with_suffix(ext)
        target.write_bytes(blob)
        print(f"{target}  ({len(blob)} B)")


def trace_step(step, cursor, h, byte, advance, halt):
    active = ",".join(str(i) for i in h.nonzero()[0])
    event = "STOP" if halt else "NEXT" if advance else "·"
    if byte is not None:
        event = f"OUT {bytes([byte])!r}"
    print(f"{step:4}  in={cursor}  h=[{active}]  {event}", file=sys.stderr)


def run(args):
    from runtime import infer, infer_onnx

    data = sys.stdin.buffer.read() if args.stdin else args.text.encode("utf-8")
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
    commands = parser.add_subparsers(dest="command", required=True)
    compiler = commands.add_parser("build", help="Utwórz .safetensors i .onnx obok źródła")
    compiler.add_argument("source", type=Path, metavar="PROGRAM.aim")
    runner = commands.add_parser("run", help="Wykonaj model")
    runner.add_argument("model", type=Path)
    inputs = runner.add_mutually_exclusive_group()
    inputs.add_argument("text", nargs="?", default="", help="Tekst wejściowy UTF-8")
    inputs.add_argument("--stdin", action="store_true", help="Czytaj surowe bajty ze stdin")
    runner.add_argument("--trace", action="store_true", help="Pokaż kroki .safetensors na stderr")
    args = parser.parse_args()
    try:
        if args.command == "build":
            build(args.source)
        else:
            run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"aim: {error}\n")
    except ModuleNotFoundError as error:
        parser.exit(1, f"aim: Brak modułu {error.name}. Zainstaluj pakiety z requirements.txt.\n")


if __name__ == "__main__":
    main()
