"""Przygotuj lokalną kopię zbioru UCI Optical Recognition of Handwritten Digits."""

import argparse
import csv
from io import TextIOWrapper
from pathlib import Path
import shutil
import tempfile
from zipfile import BadZipFile, ZipFile


HEADER = tuple(f"r{r}c{c}" for r in range(8) for c in range(8)) + ("label",)
SPLITS = (("optdigits.tra", "train.csv", 3823), ("optdigits.tes", "test.csv", 1797))


def convert(archive, member, output, expected_rows):
    matches = [f for f in archive.infolist() if f.filename == member]
    if len(matches) != 1 or matches[0].file_size > 1_048_576:
        raise ValueError(f"Oczekiwano jednego pliku {member} do 1 MiB w archiwum UCI.")
    rows = 0
    with archive.open(member) as raw, TextIOWrapper(raw, encoding="ascii", newline="") as src:
        with output.open("w", encoding="utf-8", newline="") as dst:
            writer = csv.writer(dst, lineterminator="\n")
            writer.writerow(HEADER)
            for rows, row in enumerate(csv.reader(src, strict=True), 1):
                if (len(row) != 65 or any(not v.isdecimal() or len(v) > 2 for v in row)
                        or any(int(v) > 16 for v in row[:-1]) or int(row[-1]) > 9):
                    raise ValueError(f"{member}, wiersz {rows}: wymagane 64 liczby 0…16 i cyfra 0…9.")
                writer.writerow(row)
    if rows != expected_rows:
        raise ValueError(f"{member}: próbki {rows}, oczekiwano {expected_rows}.")


def prepare(archive_path, destination):
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"Katalog {destination} już istnieje. Wskaż nową nazwę przez --output.")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "digits"
        stage.mkdir()
        for member, output, count in SPLITS:
            convert(archive, member, stage / output, count)
        shutil.copyfile(Path(__file__).with_name("reader.aim"), stage / "reader.aim")
        stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Oryginalny plik ZIP pobrany z UCI")
    parser.add_argument("-o", "--output", type=Path, default=Path("dist/digits"),
                        help="Nowy katalog na pliki CSV i program AIM")
    args = parser.parse_args()
    try:
        prepare(args.archive, args.output)
    except (OSError, ValueError, BadZipFile, csv.Error, RuntimeError) as error:
        parser.exit(1, f"prepare: {error}\n")
    print(f"{args.output} — trening 3823, test 1797")


if __name__ == "__main__":
    main()
