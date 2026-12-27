"""Dublety. Lokalny przegląd podobnych zdjęć w jednym lub dwóch folderach."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import sys

if __package__:
    from .art import demo, write_demo
    from .dublety import Engine, HERE, pack, scan, search
    from .native import Native
else:
    from art import demo, write_demo
    from dublety import Engine, HERE, pack, scan, search
    from native import Native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, nargs="?", help="Pierwszy folder ze zdjęciami")
    parser.add_argument("right", type=Path, nargs="?", help="Drugi folder, porównuj tylko między folderami")
    parser.add_argument("--recursive", action="store_true", help="Włącz podfoldery")
    parser.add_argument("--engine", choices=["auto", "numpy", "native"], default="auto",
                        help="Przygotowanie par. Auto korzysta z GCC, jeżeli jest dostępny")
    parser.add_argument("--model", choices=["onnx", "safetensors"], default="onnx")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--report", type=Path, help="Zapisz raport do nowego pliku .html lub .json bez okna")
    output.add_argument("--demo-dir", type=Path, help="Utwórz nowy folder z sześcioma ilustracjami próbnymi")
    args = parser.parse_args()
    if args.demo_dir and args.left:
        parser.error("--demo-dir tworzy przykłady i nie przyjmuje folderu wejściowego.")
    try:
        if args.demo_dir:
            write_demo(args.demo_dir)
            print("Utworzono sześć przykładowych plików PNG.")
            return
        with ExitStack() as stack:
            packer, backend = pack, "NumPy"
            if args.engine == "native" or (args.engine == "auto" and shutil.which("gcc")):
                try:
                    native = stack.enter_context(Native())
                    packer, backend = native.pack, f"C • {native.implementation}"
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    if args.engine != "auto":
                        raise
                    print(f"Używam NumPy. {error}", file=sys.stderr)
            engine = Engine(HERE / ("pairs."+args.model), packer)
            backend += " + " + ("AIM ONNX" if args.model == "onnx" else "AIM SafeTensors")
            if args.report:
                data = (scan(engine, args.left, args.right, args.recursive) if args.left
                        else search(engine, demo()))
                data.save(args.report)
                print(f"{backend}. Zdjęcia {len(data.photos)}, porównania {data.pairs}, "
                      f"wskazania {data.detected}, zapisane {len(data.matches)}, pominięte {len(data.skipped)}.")
                return
            if __package__:
                from .desktop import start
            else:
                from desktop import start
            start(engine, backend, args.left, args.right, args.recursive)
    except (ValueError, OSError, ImportError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
