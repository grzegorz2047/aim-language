"""Jednorazowy trening dwóch małych klasyfikatorów cyfr dla kompilacji offline.

Z katalogu repozytorium po przygotowaniu zbioru wg docs/cyfry.md uruchom
python tools/pages_compile_digits.py dist/digits/train.csv --out dist/new-weights

Po sprawdzeniu przenieś oba pliki do site/weights. Sterowanie programem i
aktualizacje w trakcie wykonania nadal kompiluje się z aktualnego kodu .aim.
Zbiór treningowy oraz próbki walidacyjne nie są zasobami witryny.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CREDIT = ("E. Alpaydin, C. Kaynak (1998), Optical Recognition of Handwritten Digits, "
          "UCI Machine Learning Repository, https://doi.org/10.24432/C50P49, "
          "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. "
          "Adaptation: training split converted to CSV and used to train an AIM classifier.")
TRAIN = "09c51422366e5ecbe71acb37c3f6a333f886d0e9e19d0b2e058278e1353d30ad"


def train(path: Path, dest: Path):
    from aim_lang.core.compiler import Program
    from aim_lang.core.contracts import save_tensors, load_tensors
    from aim_lang.core.models import export_classifier

    data = path.read_text("utf-8-sig").encode("utf-8")
    if sha256(data).hexdigest() != TRAIN:
        raise ValueError("Oczekiwano oryginalnego train.csv z examples/digits/prepare.py.")
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        for stem in ("reader", "adaptive"):
            # Zgodnie z tests/verify_adaptive_digits.py zachowaj 256 pól do korekt.
            csv = data if stem == "reader" else b"".join(data.splitlines(True)[:-256])
            source = (ROOT / "examples" / "digits" / f"{stem}.aim").read_text("utf-8-sig")
            program = Program(source, work)
            (Path(work) / program.training["digit"].data).write_bytes(csv)
            program.train()
            result = program.trained["digit"]
            weights = export_classifier(result.layers, result.contract)[0]
            raw = save_tensors(load_tensors(weights), {
                "data": CREDIT, "train_rows": str(result.rows), "train_sha256": sha256(csv).hexdigest(),
                "source_sha256": sha256(source.encode()).hexdigest(),
            })
            target = dest / f"{stem}.safetensors"
            with target.open("xb") as file:
                file.write(raw)
            print(f"{target}: {result.rows} pól, {len(raw)} B")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.train, args.out)
