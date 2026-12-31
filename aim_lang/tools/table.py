"""CSV wizard. Only the selected column names are allowed across the packaging boundary."""
import base64
import csv
import html
import io
import json
from pathlib import Path
import re
import unicodedata

from .csv_lookup import load, table
from aim_lang.records.extensions import compile_pair
from .page import fnv
from .wasm import compile_plan
from aim_lang.frames.program import FrameProgram

MAX = 16_777_215
DEFAULT = ("kod", "stan", "spis")


def program(tolerance):
    if type(tolerance) is not int or not 0 <= tolerance <= MAX:
        raise ValueError(f"Próg musi być liczbą 0–{MAX}.")
    return f"""record Row {{ before: u24le, after: u24le }}
frame r: Row output 2 {{
    if r.before == r.after {{ emit 0 }}
    else if r.after < r.before {{ emit 1 }}
    else {{ emit 2 }}
    if r.after > r.before + {tolerance} || r.before > r.after + {tolerance} {{ emit 1 }}
    else {{ emit 0 }}
}}
"""


def checks(tolerance):
    pairs = [(0, 0), (1, 0), (7, 8), (256, 255), (65535, 65536), (MAX, 0),
             (0, tolerance), (0, min(MAX, tolerance+1))]
    for a, b in pairs:
        sample = list(a.to_bytes(3, "little") + b.to_bytes(3, "little"))
        yield sample, [0 if a == b else 1 if a > b else 2, int(abs(a-b) > tolerance)]


def safe(value):
    return (0 < len(value) <= 128 and value == value.strip()
            and value[0] not in "@=+-＠＝＋－" and value.isprintable()
            and not any(unicodedata.category(c).startswith("C") for c in value))


def describe(source, columns=(None, None, None), tolerance=1, wizard=False, delimiter=","):
    program(tolerance)
    if delimiter not in (",", ";"):
        raise ValueError("Wybierz przecinek lub średnik.")
    names, rows = table(load(source), delimiter)
    if wizard:
        print("\n".join(f"{i}. {label}" for i, label in enumerate(names, 1)))
        selected = []
        for what in ("Identyfikator", "Stan źródłowy", "Nowy stan"):
            try:
                n = int(input(what + " · numer kolumny > "))
            except (ValueError, EOFError) as exc:
                raise ValueError("Wpisz numer z listy.") from exc
            if not 1 <= n <= len(names):
                raise ValueError("Numer poza listą.")
            selected.append(names[n-1])
        columns = tuple(selected)
    elif not any(c is not None for c in columns):
        if all(n in names for n in DEFAULT):
            columns = DEFAULT
        elif len(names) == 3:
            columns = tuple(names)
        else:
            raise ValueError("Wybierz kolumny przez --wizard albo --key, --before i --after.")
    if (len(set(columns)) != 3 or any(c not in names or not safe(c) for c in columns)
            or "wynik_aim" in columns):
        raise ValueError("Wskaż trzy różne istniejące kolumny o bezpiecznych nazwach innych niż wynik_aim.")
    if len(rows) > 10_000:
        raise ValueError("Aplikacja obsługuje do 10 000 pozycji.")
    key, before, after = columns
    seen = set()
    for i, row in enumerate(rows, 2):
        if not safe(row[key]) or row[key] in seen:
            raise ValueError(f"Wiersz {i}. Sprawdź identyfikator w kolumnie {key}.")
        seen.add(row[key])
        for name in (before, after):
            if not re.fullmatch(r"[0-9]{1,8}", row[name]) or int(row[name]) > MAX:
                raise ValueError(f"Wiersz {i}. W polu {name} podaj liczbę całkowitą 0–{MAX}.")
    return {"columns": list(columns), "units": "u24le", "embedded_rows": 0, "source": "compare-v1",
            "tolerance": tolerance, "delimiter": delimiter, "sample": [["A01", 8, 8], ["A02", 8, 7], ["A03", 0, 4]]}


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def build(manifest, title=None):
    """Pure builder. No source path, values, field inference or unselected columns."""
    from .table_page import PAGE
    source = program(manifest["tolerance"])
    raw, onnx = compile_pair(source)
    model = FrameProgram(raw, ".safetensors")
    module, spec = compile_plan(model.plan, model.networks)
    cases = list(checks(manifest["tolerance"]))
    tests = "".join(" ".join(map(str, x))+","+json.dumps(y)+"\n" for x, y in cases)
    demo = io.StringIO(newline="")
    writer = csv.writer(demo, delimiter=manifest["delimiter"])
    writer.writerow(manifest["columns"])
    writer.writerows(manifest["sample"])
    data = dict(manifest, **spec, wasm=encode(module), checksum=fnv(module), checks=cases,
                downloads={"porownaj.aim": encode(source.encode()), "porownaj.test.csv": encode(tests.encode()),
                           "porownaj.safetensors": encode(raw), "porownaj.onnx": encode(onnx),
                           "przyklad.csv": encode(demo.getvalue().encode())})
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    before, after = PAGE.split("@DATA@")
    page = before.replace("@TITLE@", html.escape(title or "Porównaj tabelę")) + body + after
    return page, source, tests


def write_bundle(path, files):
    path = Path(path)
    if path.suffix.lower() != ".html":
        raise ValueError("Wybierz nazwę pliku z rozszerzeniem .html.")
    paths = [path, path.with_suffix(".aim"), path.with_suffix(".test.csv")]
    created = []
    try:
        for name, text in zip(paths, files):
            with name.open("xb") as file:
                created.append(name)
                file.write(text.encode("utf8"))
    except BaseException:
        for name in created:
            name.unlink(missing_ok=True)
        raise
    return [str(p) for p in paths]


def command(args):
    if args.source or args.examples or (args.wizard and (
            args.json or any(v is not None for v in (args.key, args.before, args.after)))):
        raise ValueError("--from-csv wymaga tabeli bez PROGRAM i --examples. Kreator sam wybiera kolumny.")
    manifest = describe(args.from_csv, (args.key, args.before, args.after),
                        1 if args.tolerance is None else args.tolerance, args.wizard, args.delimiter or ",")
    report = dict(manifest=manifest, title=args.title or "Porównaj tabelę")
    if not args.json:
        print("Pola w pliku · " + " / ".join(manifest["columns"]))
        print(f"Reguła porównania, próg obserwacji {manifest['tolerance']}, fikcyjny przykład. "
              "Osadzone wiersze z Twojego CSV · 0.")
    if not args.preview:
        if args.wizard:
            try:
                if input("Utworzyć pliki? [tak/N] ").strip().lower() != "tak":
                    return 0
            except EOFError:
                return 0
        path = args.output or args.from_csv.with_suffix(".html")
        report["files"] = write_bundle(path, build(manifest, args.title))
        if not args.json:
            print("\n".join(report["files"]))
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    return 0
