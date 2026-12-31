"""Spakuj źródła kompilatora i wykonawcy AIM do jednego pliku .pyz."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo


DEMO = ("__init__.py", "manifest.json", "lexicon.json", "features.json", "language.onnx",
        "language.safetensors", "marks.onnx", "marks.safetensors", "notes.onnx")

MODULES = ("LICENSE", "aim.py")

# Uruchom oryginalny punkt wejścia, łącznie z ustawieniami UTF-8 dla obu strumieni.
ENTRYPOINT = '''from runpy import run_module

if __name__ == "__main__":
    run_module("aim", run_name="__main__")
'''


def build(output: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        archive = Path(temp) / "aim.pyz"
        with ZipFile(archive, "w") as package:
            folders = sorted(path.relative_to(root).as_posix() for path in (root / "aim_lang").rglob("*.py"))
            for name in ("__main__.py", *folders, *MODULES):
                source = ENTRYPOINT if name == "__main__.py" else (root / name).read_text("utf-8")
                # ZipInfo domyślnie ustawia stałą datę 1980-01-01 i zapis bez kompresji.
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                package.writestr(entry, source)
            for name in ("__init__.py", "biblioteka.py", "mentor.py", "uczen.py", "qwen_local.py", "zrodla.py", "uczen.aim"):
                entry = ZipInfo("aim_library/" + name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                package.writestr(entry, (root / "demos/biblioteka18" / name).read_text("utf-8"))
            for name in DEMO:
                entry = ZipInfo("aim_demo/" + name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                package.writestr(entry, (root / "examples/text9/model" / name).read_bytes())
        archive.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist/aim.pyz"))
    args = parser.parse_args()
    try:
        build(args.output)
    except OSError as error:
        parser.exit(1, f"package_aim: {error}\n")
    print(args.output)


if __name__ == "__main__":
    main()
