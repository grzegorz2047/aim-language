"""Sprawdź dane przykładu i zbuduj formularz przez publiczny eksporter AIM."""
import argparse
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from aim_lang.assistant.binding_pack import pack
from tools.pages_home import with_home


def build(path):
    options = dict(include=["punkt", "przesylka", "zmiany"], title="Czy zdążę odebrać przesyłkę?")
    project = HERE / "binding.json"
    preview = pack(project, preview=True, **options)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "dojazd.html"
        pack(project, target, confirm=preview["confirm"], **options)
        path.parent.mkdir(parents=True, exist_ok=True)
        page = with_home(target.read_text("utf8"), "<header><small>AIM &nbsp; / &nbsp; FORMULARZ OFFLINE</small>",
                         "<header>{home}")
        path.write_bytes(page.encode())
    print(f"{path} · {len(preview['sources'])} źródła · {preview['zone']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/pages-catalog/dojazd221.html")
    build(parser.parse_args().output)
