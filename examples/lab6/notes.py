"""Porządkuj lokalnie polskie notatki. Do przeglądu przed użyciem."""
import argparse
from pathlib import Path
import sys

if __package__:
    from .organizer import HERE, Organizer, markdown, read_note
else:
    from organizer import HERE, Organizer, markdown, read_note


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, default=HERE / "piknik.txt",
                        help="Notatka w UTF-8, domyślnie przykładowy piknik")
    parser.add_argument("--markdown", action="store_true", help="Wypisz listę Markdown bez okna")
    parser.add_argument("--rows", action="store_true", help="Jedna wypowiedź na wiersz")
    parser.add_argument("--model", choices=["onnx", "safetensors"], default="onnx")
    args = parser.parse_args()
    try:
        engine = Organizer(HERE / ("notes."+args.model))
        text = read_note(args.file)
        if args.markdown:
            sys.stdout.buffer.write(markdown(engine.process(text, not args.rows)).encode("utf-8"))
            return
        if __package__:
            from .desktop import start
        else:
            from desktop import start
        start(engine, text, not args.rows)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
