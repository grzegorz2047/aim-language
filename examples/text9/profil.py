"""Porównanie 16 cech na milionie legalnych, syntetycznych wierszy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unicodedata

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.text.profile import FLAGS, POLISH, flags


def rows(count, lexicon, seed):
    fixed = ("", "Ż9:00", "Ż 9:00", "21:59Ć", "Czy dać?", "NIE KUP 00:00",
             "Sprawdź 09/12/2026", "Kończymy o 24:00", "21:05_2", "０9:30", "óŚźŹ")
    rng = random.Random(seed)
    vocabulary = [w for k in FLAGS for w in sorted(lexicon.get(k, ()))]
    units = vocabulary + ["_", "😃", "é", "ł", "0", "12", "X", "?", "spróbować", "x", "słoń"]
    spacer = [" ", " ", " ", "\t", "   ", "?", ".", ",", "/", "-", "", "_", "🙂"]
    choose = rng.choice
    for i in range(count):
        if i < len(fixed):
            yield fixed[i]
            continue
        a, b = rng.randrange(40), rng.randrange(70)
        numeric = choose((f"{a}:{b:02}", f"{a:02}:{b:02}", f"{a}/{b%15}",
                          f"{a:02}.{b%15:02}.2026", "00:00", "23:59", "2:4", "٠٣:٤٩"))
        sample = choose(units) + choose(spacer) + numeric + choose(spacer) + choose(units)
        sample += choose(spacer) + choose(units)
        if i % 3 == 0:
            sample = sample.upper()
        if i % 7 == 0:
            sample = unicodedata.normalize("NFD", sample)
        yield sample


def header(lexicon):
    entries = {}
    for index, key in enumerate(FLAGS):
        for word in lexicon.get(key, ()):
            codes = bytes(ord(c) if c not in POLISH else 128 + POLISH.index(c) for c in word)
            entries[codes] = entries.get(codes, 0) | 1 << index
    lines = ["static const Entry dict[] = {"]
    for codes, mask in sorted(entries.items()):
        literal = "".join(f"\\x{x:02x}" for x in codes)
        lines.append('    {"' + literal + '", ' + str(mask) + '},')
    return "\n".join(lines + ["};", ""])


def compare(count=1_000_000, seed=901):
    lexicon = {k: set(v) for k, v in json.loads((HERE / "model/features.json").read_bytes()).items()}
    reference = bytearray()
    hasher = sha256()
    if not 1 <= count <= 2_000_000:
        raise ValueError("Wybierz 1…2 000 000 prób.")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        path = root / "cases.txt"
        with path.open("wb") as file:
            for row in rows(count, lexicon, seed):
                data = row.encode("utf-8") + b"\n"
                hasher.update(data)
                file.write(data)
                bits = sum(bit << i for i, bit in enumerate(flags(row, lexicon)))
                reference.extend(bits.to_bytes(2, "little"))
        (root / "dictionary.h").write_text(header(lexicon), "ascii")
        exe = root / "test.exe"
        subprocess.run(["gcc", "-std=c17", "-Wall", "-Wextra", "-O2", "-I", root,
                        HERE / "profile.c", "-o", exe], check=True)
        for name, cmd in (("C", [exe, path]), ("JS", ["node", HERE / "profile_run.mjs", path])):
            observed = subprocess.check_output(cmd)
            if len(observed) != len(reference):
                raise ValueError(f"{name} zwrócił inną liczbę rekordów.")
            if observed != reference:
                first = next(i//2 for i, (a, b) in enumerate(zip(observed, reference)) if a != b)
                with path.open(encoding="utf-8") as file:
                    value = next(row.strip("\n") for i, row in enumerate(file) if i == first)
                raise ValueError(f"Pierwsza różnica w {name}, przypadek {first}, {value!r}.")
    return {"cases": count, "seed": seed, "mismatches": 0, "features": len(FLAGS),
            "inputs_sha256": hasher.hexdigest(), "flags_u16le_sha256": sha256(reference).hexdigest(),
            "python": sys.version.split()[0], "node": subprocess.check_output(
                ["node", "--version"], text=True).strip(),
            "gcc": subprocess.check_output(["gcc", "-dumpfullversion"], text=True).strip()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1_000_000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(compare(args.count), indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as file:
            file.write(result+"\n")
    print(result)
