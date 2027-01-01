"""AIM Language — kompilacja programu do otwartych wag i uruchamianie modeli."""

import argparse
import os
from pathlib import Path
import re
import stat
import sys
import tempfile


class Parser(argparse.ArgumentParser):
    """Wymagaj pełnych nazw opcji. Skrót może trafić w inną opcję, np. --rows w --rows-json."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **{"allow_abbrev": False, **kwargs})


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


def source_program(path):
    from aim_lang.core.compiler import Program

    if path.suffix.lower() != ".aim":
        raise ValueError("Podaj plik źródłowy z rozszerzeniem .aim.")
    return Program(path.read_text(encoding="utf-8-sig"), path.parent)


def emit_warnings(program):
    for warning in program.warnings:
        print(warning, file=sys.stderr)


def check(path):
    from aim_lang.core.compiler import compile_program

    program = source_program(path)
    h, neurons = compile_program(program, check_only=True)
    emit_warnings(program)
    print(f"OK: {path} (stan {h}, neurony ReLU {neurons})")


def discover_tests(root, *, display=str):
    return _discover(root, display, None)


def _discover(root, display, neighbors):
    """Zbierz pliki w stałej kolejności. Błąd odczytu nie może ukryć testów."""
    skip = {"__pycache__", "build", "dist", "node_modules", "venv"}
    pending = [root]
    paths, errors = [], []
    while pending:
        path = pending.pop()
        try:
            info = path.lstat()
            # Junction w Windows może wyglądać jak zwykły katalog.
            if stat.S_ISLNK(info.st_mode) or (
                hasattr(info, "st_file_attributes") and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                if path == root:
                    errors.append(f"{display(path)}: wskaż plik lub katalog bezpośrednio, bez dowiązania.")
                continue
            if stat.S_ISDIR(info.st_mode):
                if path != root and (path.name.casefold() in skip or path.name.endswith(".egg-info")):
                    continue
                pending.extend(p for p in path.iterdir() if not p.name.startswith("."))
            elif path == root or path.name.lower().endswith(".test.aim"):
                if stat.S_ISREG(info.st_mode):
                    paths.append(path)
                else:
                    errors.append(f"{display(path)}: oczekiwano zwykłego pliku.")
            if neighbors is not None and path != root and stat.S_ISREG(info.st_mode):
                name = path.name.lower()
                if name.endswith((".aim", ".test.csv")) or name in ("binding.json", "przypadki.json"):
                    # Wyłącznie pliki z tego samego przejścia, z tymi samymi wykluczeniami.
                    # Nie sprawdzamy dowiązań ani sąsiadów pliku wskazanego wprost.
                    try:
                        relative = Path(os.path.relpath(path))
                    except ValueError:  # Inny dysk w Windows.
                        relative = path
                    neighbors.setdefault(relative, relative)
        except OSError as error:
            errors.append(f"{display(path)}: {error.strerror}" if error.strerror else str(error))
    return sorted(paths, key=Path.as_posix), sorted(errors)


def run_tests(args):
    """Podsumuj asercje lub wiersze CSV, osobno zachowując błędy całych plików."""
    import json
    from aim_lang.core.program_tests import run_program, run_units
    from aim_lang.assistant.discovery import additional_tests, print_suggestions

    neighbors = {}
    display = Path.as_posix if args.json else str
    if args.cases:
        paths, errors = [args.source], []
    else:
        paths, errors, seen = [], [], set()
        for root in [args.source, *getattr(args, "extra_paths", ())]:
            matches, problems = _discover(root, display, neighbors)
            errors.extend(problems)
            if not matches and not problems:
                errors.append(f"{display(root)}: nie znaleziono testów *.test.aim.")
            for path in matches:
                try:
                    key = path.resolve(strict=True)
                except (OSError, RuntimeError) as error:
                    reason = error.strerror if isinstance(error, OSError) else None
                    errors.append(f"{display(path)}: {reason or error}")
                    continue
                if key not in seen:
                    seen.add(key)
                    paths.append(path)
    files, warnings = [], []
    for path in paths:
        notes = []
        try:
            if args.cases:
                passed, total, issues = run_program(path, args.cases, warnings=notes)
            else:
                passed, total, issues = run_units(path, match=args.match, warnings=notes)
        except Exception as error:
            # Biblioteki natywne zgłaszają także własne typy wyjątków.
            # Raport obejmuje pozostałe pliki nawet po awarii jednego z nich.
            passed, total, issues = 0, 0, [f"{path}: {type(error).__name__}: {error}"]
        if args.json:
            # Zmieniamy wyłącznie prefiks diagnostyki, nigdy treść danych użytkownika.
            for source in (path, args.cases):
                if source is not None and str(source) != source.as_posix():
                    issues = [source.as_posix() + msg[len(str(source)):]
                              if msg.startswith((f"{source}:", f"{source},")) else msg
                              for msg in issues]
        errors.extend(issues)
        warnings.extend(notes)
        files.append(dict(path=path.as_posix(), passed=passed, total=total,
                          failed=total - passed, errors=issues, warnings=notes))

    passed = sum(f["passed"] for f in files)
    total = sum(f["total"] for f in files)
    if not total and not errors:
        if args.match:
            errors.append(f"Nie znaleziono testów pasujących do {args.match!r}.")
        else:
            errors.append(f"{display(args.source)}: nie znaleziono testów *.test.aim.")
    ok = not errors and passed == total
    skipped, hints = additional_tests(neighbors)
    if args.json:
        print(json.dumps(dict(ok=ok, passed=passed, total=total, failed=total - passed,
                              files=files, errors=errors, warnings=warnings,
                              skipped=skipped, hints=hints)))
    else:
        for warning in warnings:
            print(warning, file=sys.stderr)
        suffix = f", pominięte zestawy: {len(skipped)}" if skipped else ""
        if ok:
            print(f"{passed}/{total} zgodne{suffix}")
        else:
            for error in errors:
                print(f"aim: {error}", file=sys.stderr)
            summary = f"zgodne sprawdzenia {passed}/{total}" if total else "brak wykonanych sprawdzeń"
            print(f"Niepowodzenie · {summary} · liczba zgłoszeń {len(errors)}{suffix}", file=sys.stderr)
        print_suggestions(skipped, hints)
    return 0 if ok else 1


def verify(path, data, *, layout=None):
    """Porównaj gotowe do publikacji reprezentacje na jednym wspólnym wejściu."""
    from safetensors.numpy import load
    from aim_lang.core.compiler import compile_program
    from aim_lang.core.sparse import output_pair
    from aim_lang.core.optimizer import optimize
    from aim_lang.core.runtime import infer, infer_onnx

    program = source_program(path)
    weights = compile_program(program, layout=layout)
    emit_warnings(program)
    expected = None
    for variant, tensors in (("bez optymalizacji", weights), ("-O", optimize(weights))):
        blob, graph = output_pair(tensors, layout)
        actual = infer(load(blob), data)
        if expected is None:
            expected = actual
        if actual != expected:
            raise ValueError(f"Niezgodny wynik SafeTensors ({variant}).")
        try:
            onnx_result = infer_onnx(graph, data)
        except Exception as error:
            raise ValueError(f"Błąd weryfikacji ONNX ({variant}): {error}") from error
        if onnx_result != expected:
            raise ValueError(f"Niezgodny wynik ONNX ({variant}).")
    print(f"OK: SafeTensors i ONNX, z -O i bez, zgodne {len(expected)} B.", file=sys.stderr)
    return expected


def build(path, *, train_only=False, optimize=False, layout=None, stream=False, batch=None):
    from aim_lang.core.compiler import compile_program
    from aim_lang.core.models import export_classifier
    from aim_lang.core.sparse import output_pair
    from aim_lang.core.training import summary

    program = source_program(path)
    if train_only and not program.training:
        raise ValueError("Polecenie train wymaga przynajmniej jednego bloku train.")
    suffixes = (".safetensors", ".onnx")
    if batch is not None and not 1 <= batch <= 65536:
        raise ValueError("Rozmiar partii musi być z zakresu 1…65536.")
    tag = "" if batch is None else f".batch{batch}"
    targets = [path.with_suffix(f".{name}{tag}{ext}") for name in program.training for ext in suffixes]
    if not train_only:
        prefix = (".opt" if optimize else "") + (".stream" if stream else "")
        targets.extend(path.with_suffix(prefix + ext) for ext in suffixes)
    program.dependencies.add(path.resolve())
    program.check_outputs(targets)
    weights = compile_program(program, layout=layout)
    emit_warnings(program)
    blobs = []
    for name, result in program.trained.items():
        if batch is None:
            blobs.extend(export_classifier(result.layers, result.contract))
        else:
            from aim_lang.frames.compiler import export_batch
            blobs.extend(export_batch(result.layers, result.contract, batch))
        print(*summary(name, result), sep="\n")
    if not train_only:
        if optimize:
            from aim_lang.core.optimizer import optimize as optimize_weights

            before = sum(t.nbytes for t in weights.values())
            neurons = weights["b"].size
            weights = optimize_weights(weights)
            after = sum(t.nbytes for t in weights.values())
            print(f"Neurony ReLU: {neurons} → {weights['b'].size}")
            print(f"Dane tensorów: {before} B → {after} B (oszczędność {1 - after / before:.1%})")
        blobs.extend(output_pair(weights, layout, stream=stream))
        parameters = sum(t.size for name, t in weights.items()
                         if name in ("h0", "W", "b", "V", "W.values", "V.values") or ".layers." in name)
        print(f"Parametry sieci: {parameters}")
        learned = sum(t.size for name, t in weights.items() if ".layers." in name)
        if learned:
            print(f"W tym parametry klasyfikatorów: {learned}")
        if "steps_per_token" in weights:
            print(f"Budżet kroków na bajt lub EOF: {weights['steps_per_token'].item()}")
    write_outputs(targets, blobs)


def inspect_model(path, as_json=False):
    from aim_lang.core.profiling import inspect_file

    info = inspect_file(path)
    if as_json:
        import json
        print(json.dumps(info, ensure_ascii=False))
    elif info["kind"] == "plan":
        print(f"Plan AIM 5: {path}  ({info['file_bytes']} B)")
        print(f"Tryb {info['mode']}, 2 stanowiska, 0…24 zleceń, propozycje: {info['proposals']}")
        print(f"Tabela optymalizacji: {info['workspace_slots']} pozycji "
              f"({info['table_bytes']} B), do {info['steps']} kroków.")
    elif info["kind"] == "frames":
        print(f"Ramki AIM {info['format_version']}: {path}  ({info['file_bytes']} B)")
        print(f"Wejście {info['width']} B, wyjście do {info['output']} B, "
              f"limit partii {info['max_batch']}, obliczenia {info['precision']}")
        for name, spec in info["models"].items():
            print(f"{name}: {spec['policy']}")
    elif info["kind"] == "program":
        print(f"Program AIM: {path}  ({info['file_bytes']} B)")
        print(f"Format programu: {info['format_version'] or 'bez oznaczenia'}")
        print(f"Układ wag: {info['layout']}")
        print(f"Stan: {info['state']}, neurony ReLU: {info['neurons']}")
        print(f"Niezerowe wagi W i V: {info['nonzero']} / {info['connections']}")
        print(f"Budżet kroków na bajt lub EOF: {info['steps_per_token']}")
        print(f"Parametry klasyfikatorów: {info['learned_parameters']}")
        if "policies" in info:
            print(f"Stan sterowania: {info['control_state']}, stan uczenia: {info['learning_state']}")
            for name, mode in info["policies"].items():
                print(f"{name}: {mode}")
    else:
        sizes = info["layers"]
        if "batch" in info:
            print(f"Rozmiar partii: {info['batch']}")
        print(f"Klasyfikator: {path}")
        print(f"Wejścia: {sizes[0]} (każde 0…255)")
        print("Warstwy: " + " → ".join(map(str, sizes)))
        print(f"Klasy: {sizes[-1]} (0…{sizes[-1] - 1})")
        print(f"Parametry float32: {info['learned_parameters']}")
        if info["contract"]:
            print("Cechy u8: " + ", ".join(info["contract"]["features"]))
            print("Klasy według indeksu: " + ", ".join(info["contract"]["classes"]))


def trace_step(step, cursor, h, byte, advance, halt):
    active = ",".join(str(i) for i in h.nonzero()[0])
    event = "STOP" if halt else "NEXT" if advance else "·"
    if halt > 1:
        event = f"STOP status={int(halt)-1}"
    if byte is not None:
        event = f"OUT {bytes([byte])!r}"
    print(f"{step:4}  in={cursor}  h=[{active}]  {event}", file=sys.stderr)


def input_bytes(args):
    if args.stdin:
        return sys.stdin.buffer.read()
    if args.bytes is not None:
        return bytes(args.bytes)
    return args.text.encode("utf-8")


def run(args):
    from aim_lang.core.runtime import infer, infer_onnx
    from aim_lang.frames import program as frame_io
    if not args.model.is_file() and args.rows is not None:
        raise ValueError(f"Nie znaleziono modelu {args.model}.")
    kind = frame_io.kind(args.model)
    if kind == "plan":
        from aim_lang.planning.planner import run as run_planner
        return run_planner(args)
    if args.jobs is not None or args.deadline is not None or args.json:
        raise ValueError("--jobs i --deadline wymagają planu, a --json planu albo programu AIM 6 lub 7.")
    if kind in ("frames", "record"):
        import io
        if args.rows is not None:
            if not frame_io.execute_csv(args, sys.stdout.buffer):
                raise SystemExit(1)
            return
        source = sys.stdin.buffer if args.stdin else io.BytesIO(input_bytes(args))
        if not frame_io.execute(args, source, sys.stdout.buffer):
            raise SystemExit(1)
        return
    if args.rows_json or args.rows is not None:
        raise ValueError("--rows i --rows-json wymagają programu ramkowego.")

    if args.chunk_size is not None or args.live or args.resume or args.save_state:
        from aim_lang.core.streaming import run_stream
        import io
        if args.trace:
            raise ValueError("Śledzenie wymaga jednorazowego wykonania.")
        source = sys.stdin.buffer if args.stdin else io.BytesIO(input_bytes(args))
        size = 64 if args.chunk_size is None else args.chunk_size
        run_stream(args.model, source, sys.stdout.buffer, size, live=args.live,
                   resume=args.resume, save_state=args.save_state)
        return
    data = input_bytes(args)
    ext = args.model.suffix.lower()
    if ext == ".safetensors":
        from aim_lang.core.contracts import load_tensors
        from safetensors import SafetensorError

        try:
            weights = load_tensors(args.model.read_bytes())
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
    from aim_lang.core.streaming import write_all
    write_all(sys.stdout.buffer, result)


def buffer_output():
    """Przy python -u tekst trafia do surowego pliku, a wtedy reszta po krótkim zapisie przepada."""
    import io
    if isinstance(getattr(sys.stdout, "buffer", None), io.RawIOBase):
        sys.stdout.flush()
        sys.stdout = io.TextIOWrapper(io.BufferedWriter(sys.stdout.detach()), encoding="utf-8",
                                      line_buffering=True)


def is_net_program(args):
    if args.command == "convert" or getattr(args, "tensor", None) is not None:
        return True
    if args.command == "verify" and (args.against or args.cases or args.with_probes
                                       or args.require_branches or args.dim):
        return True
    if args.command == "run":
        path = args.model
        if not path.is_file():
            return False
        if path.suffix.lower() == ".aim":
            head = path.read_text(encoding="utf-8-sig")[:4096]
            return 'domain "aim.gguf"' in head
        if path.suffix.lower() == ".onnx":
            with path.open("rb") as stream:
                head = stream.read(4096)
                if b"aim.gguf" in head:
                    return True
                size = os.fstat(stream.fileno()).st_size
                if size > 4096:
                    stream.seek(max(0, size - 65536))
                    return b"aim.gguf" in stream.read(65536)
            return False
        return False
    if args.command not in ("check", "build", "verify", "inspect"):
        return False
    path = args.model if args.command == "inspect" else args.source
    if not path.is_file():
        return False
    if path.suffix.lower() == ".aim":
        with path.open(encoding="utf-8-sig") as source:
            # Samo słowo opset może być nazwą funkcji lub zmiennej w zwykłym programie.
            words = []
            for line in source:
                words += re.sub(r"(?:#|//).*", "", line).split()
                if len(words) > 1 or words and words[0] != "opset":
                    break
            return len(words) > 1 and words[0] == "opset" and words[1][0].isdigit()
    if args.command == "inspect":
        with path.open("rb") as stream:
            if path.suffix.lower() == ".onnx":
                return b"AIM.net/23" in stream.read(32)
            if path.suffix.lower() == ".safetensors":
                size = int.from_bytes(stream.read(8), "little")
                return size <= 2**25 and b'"aim.source":' in stream.read(size)
    return False


def main():
    buffer_output()
    # Również przy przekierowaniu do pliku lub potoku w Windows.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = Parser(prog="aim", description=__doc__)
    parser.add_argument("--version", action="version", version="AIM Language 26.0.0")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("gguf", help="Odkrywaj reguły wag, wydobywaj filtry i pakuj modele GGUF bezstratnie")
    if sys.argv[1:2] == ["gguf"]:
        from aim_lang.weights.cli import main as gguf_main
        raise SystemExit(gguf_main(sys.argv[2:]))
    commands.add_parser("bind", help="Wypełnij rekord potwierdzonymi danymi i oblicz wynik AIM")
    if sys.argv[1:2] == ["bind"]:
        from aim_lang.assistant.binding import main as bind_main
        raise SystemExit(bind_main(sys.argv[2:]))
    commands.add_parser("assistant", help="Czat, lekcje i odświeżanie wiedzy z wielu źródeł")
    if sys.argv[1:2] == ["assistant"]:
        from aim_lang.assistant.cli import main as assistant_main
        raise SystemExit(assistant_main(sys.argv[2:]))
    commands.add_parser("sources", help="Wersjonowane źródła, decyzje i cytaty")
    if sys.argv[1:2] == ["sources"]:
        from aim_lang.assistant.sources_cli import main as sources_main
        raise SystemExit(sources_main(sys.argv[2:]))
    commands.add_parser("library", help="AIM Lab • Nauka na podstawie cytatów z książki")
    commands.add_parser("mentor", help="AIM Lab • Wybór źródła przez lokalny model z importu")
    if sys.argv[1:2] in (["library"], ["mentor"]):
        # W źródłach pakiet leży z pozostałymi doświadczeniami AIM Lab.
        if (Path(__file__).parent / "demos/biblioteka18/__init__.py").is_file():
            from demos.biblioteka18 import biblioteka, mentor
        else:
            from aim_library import biblioteka, mentor
        command = mentor if sys.argv[1] == "mentor" else biblioteka
        raise SystemExit(command.main(sys.argv[2:]))
    from aim_lang.records import evidence
    from aim_lang.learn import generations
    from aim_lang.tools import page
    from aim_lang.core import device
    from aim_lang.records import agreement
    from aim_lang.records import schema
    from aim_lang.learn import evolve
    from aim_lang.tools import tool
    from aim_lang.tools import history
    from aim_lang.tools import serve
    from aim_lang.learn import project
    project.register(commands)
    tool.register(commands)
    history.register(commands)
    serve.register(commands)
    schema.register(commands)
    evolve.register(commands)
    agreement.register(commands)
    page.register(commands)
    commands.add_parser("devices", help="Wykonawcy AIM dostępni w tym środowisku")
    generations.register(commands)
    evidence.register(commands)
    from aim_lang.net import limits as net_limits
    from aim_lang.records import resolve
    resolve.register(commands)
    from aim_lang.records import offers
    offers.register(commands)
    from aim_lang.chat import session
    session.add_chat_parser(commands)
    from aim_lang.chat import study
    study.register(commands)
    commands.add_parser("why", help="Wyjaśnij, które warunki decide blokują rozwiązanie")
    if sys.argv[1:2] == ["why"]:
        from aim_lang.records.why import main as explain_cli
        raise SystemExit(explain_cli(sys.argv[2:]))
    commands.add_parser("text", help="Pisownia, nauka, wycofanie zmian i eksperymentalny Notatnik")
    if sys.argv[1:2] == ["text"]:
        from aim_lang.text.editor import main as text_cli
        raise SystemExit(text_cli(sys.argv[2:]))
    bundle = commands.add_parser("bundle", help="Przenieś skompilowany program do nowego katalogu")
    bundle.add_argument("source", type=Path)
    bundle.add_argument("dest", type=Path)
    commands.add_parser("cost", help="Pakiety kontrolne i ocena kosztów wykonania modelu")
    if sys.argv[1:2] == ["cost"]:
        from aim_lang.tools.cost import main as cost_cli
        raise SystemExit(cost_cli(sys.argv[2:]))
    commands.add_parser("writer", help="Trening, śledzenie i porównania generatora")
    if sys.argv[1:2] == ["writer"]:
        from aim_lang.generation.program import writer_cli
        raise SystemExit(writer_cli(sys.argv[2:]))
    commands.add_parser("reader", help="Odczyt, ocena i wymiana klasyfikatora")
    if sys.argv[1:2] == ["reader"]:
        from aim_lang.recognition.program import reader_cli
        raise SystemExit(reader_cli(sys.argv[2:]))
    converter = commands.add_parser("convert", help="Przetłumacz ONNX na sprawdzony kod net w AIM")
    converter.add_argument("model", type=Path, metavar="MODEL.onnx")
    converter.add_argument("-o", "--output", type=Path, metavar="PROGRAM.aim",
                           help="Domyślnie MODEL-net.aim obok oryginału")
    converter.add_argument("--strict", action="store_true", help="Wymagaj pełnego zapisu bez graph")
    converter.add_argument("--multi", action="store_true",
                           help="Zapisz graf net z wieloma wejściami i wyjściami z kontrolą struktury bez inferencji. "
                                "Jedno wejście i kilka wyjść obsługuje też zwykłe convert")
    converter.add_argument("--lower-op", action="append", default=[], metavar="OPERATOR",
                           help="Eksperymentalnie rozwiń wybrany operator w --multi (można powtarzać)")
    converter.add_argument("--flat", action="store_true",
                           help="Zachowaj osobne kroki i oryginalne tablice wag bez wydzielania funkcji")
    converter.add_argument("--names", type=Path, metavar="NAZWY.json",
                           help="Nazwij znalezione funkcje według pliku z nazwami i opisami")
    converter.add_argument("--names-template", type=Path, metavar="NAZWY.json",
                           help="Zapisz też plik do uzupełnienia nazw i opisów funkcji")
    converter.add_argument("--json", action="store_true", help="Wypisz raport porównania w JSON")
    checker = commands.add_parser("check", help="Sprawdź program i dane bez treningu ani zapisu")
    checker.add_argument("source", type=Path, metavar="PROGRAM.aim")
    tester = commands.add_parser("test", help="Testy .test.aim, programu z CSV, rozmowy i wiązania z JSON")
    tester.add_argument("source", type=Path, metavar="PLIK_LUB_KATALOG", nargs="?", default=Path("."),
                        help="Plik, katalog, program albo wiązanie .json. W katalogach wykonuje *.test.aim i wskazuje pominięte zestawy CSV oraz wiązania.")
    tester.add_argument("extra_paths", type=Path, metavar="ŚCIEŻKA", nargs="*",
                        help="Kolejne pliki lub katalogi, CSV dla programu albo JSON z przypadkami rozmowy lub wiązania.")
    tester.add_argument("-k", dest="match", metavar="FRAGMENT",
                        help="Wybierz testy po fragmencie nazwy bez rozróżniania wielkości liter")
    tester.add_argument("--json", action="store_true", help="Wypisz raport JSON. Dla katalogów zawiera też skipped i hints.")
    verifier = commands.add_parser("verify", help="Porównaj wyniki programu w czterech wariantach")
    verifier.add_argument("source", type=Path, metavar="PROGRAM.aim")
    verifier.add_argument("--against", type=Path, metavar="MODEL.onnx",
                          help="Porównaj każdą warstwę i każde wyjście net z oryginalnym grafem")
    verifier.add_argument("--require-branches", action="store_true",
                          help="Zakończ kodem 2, gdy któraś gałąź if w net nie miała ani jednej próby")
    for action in (converter, verifier):
        action.add_argument("--cases", type=Path, metavar="PRÓBY.npy",
                            help="Własne wejścia net o kształcie (N, *kształt_wejścia)")
        action.add_argument("--with-probes", action="store_true",
                            help="Dodaj automatyczne próby również przy podaniu --cases")
        action.add_argument("--dim", action="append", metavar="NAZWA=LICZBA",
                            help="Ustal zmienny wymiar wejścia modelu ONNX, np. seq_len=32 albo x:1=32 "
                                 "dla wymiaru bez nazwy (można powtarzać)")
    compiler = commands.add_parser("build", help="Utwórz .safetensors i .onnx obok źródła")
    compiler.add_argument("source", type=Path, metavar="PROGRAM.aim")
    compiler.add_argument("-O", "--optimize", action="store_true",
                          help="Zapisz program z mniejszymi wagami jako .opt.onnx i .opt.safetensors")
    compiler.add_argument("--stream", action="store_true",
                          help="Eksportuj również interfejs stanu w programie .stream.onnx")
    for command in (compiler, verifier):
        command.add_argument("--layout", choices=("dense", "sparse", "auto"),
                             help="Gęste lub rzadkie W i V albo wybór mniejszego pliku")
    trainer = commands.add_parser("train", help="Wytrenuj i zapisz same klasyfikatory")
    trainer.add_argument("source", type=Path, metavar="PROGRAM.aim")
    trainer.add_argument("--batch", type=int, help="Eksportuj klasyfikator dla partii N próbek")
    for action in (compiler, verifier, checker):
        action.add_argument("--target", choices=("frames", "plan"), help="Ramki lub planowanie")
        action.add_argument("--precision", choices=("f32", "f64"), help="Akumulacja ramek")
    tuner = commands.add_parser("tune", help="Wybierz architekturę na zbiorze walidacyjnym")
    tuner.add_argument("source", type=Path, metavar="PROGRAM.aim")
    tuner.add_argument("--model", required=True, help="Nazwa klasyfikatora z blokiem train")
    tuner.add_argument("--hidden", required=True, type=int, nargs="+", metavar="N",
                       help="Szerokości warstwy ReLU 1…256 lub 0 dla modelu liniowego")
    tuner.add_argument("--output-prefix", type=Path, help="Ścieżka nowych plików bez rozszerzenia")
    tuner.add_argument("--json", action="store_true", help="Wypisz raport JSON")
    inspector = commands.add_parser("inspect", help="Pokaż wymiary programu lub klasyfikatora")
    inspector.add_argument("model", type=Path)
    inspector.add_argument("--json", action="store_true")
    profiler = commands.add_parser("profile", help="Zmierz koszt kompilacji i wykonania")
    profiler.add_argument("sources", nargs="+", type=Path, metavar="PROGRAM.aim")
    profiler.add_argument("--repeat", type=int, default=5)
    profiler.add_argument("--bytes", type=byte_value, nargs="+", default=[])
    profiler.add_argument("-O", "--optimize", action="store_true")
    profiler.add_argument("--layout", choices=("dense", "sparse"))
    profiler.add_argument("--json", action="store_true")
    profiler.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    evaluator = commands.add_parser("evaluate", help="Oceń klasyfikator na oznaczonych danych CSV")
    evaluator.add_argument("artifact", type=Path, help="Klasyfikator albo program AIM z opisem klas")
    evaluator.add_argument("csv", type=Path)
    evaluator.add_argument("--model", help="Nazwa klasyfikatora wewnątrz programu")
    evaluator.add_argument("--threshold", type=int, default=0, help="Minimalna ocena 0…100")
    evaluator.add_argument("--json", action="store_true", help="Wypisz raport JSON")
    auditor = commands.add_parser("audit", help="Porównaj programy przed wymianą wag i po niej")
    auditor.add_argument("before", type=Path)
    auditor.add_argument("after", type=Path)
    auditor.add_argument("--model", required=True, help="Nazwa jedynego zmienianego klasyfikatora")
    auditor.add_argument("--require-change", action="store_true",
                         help="Zwróć błąd, gdy wskazane wagi pozostały identyczne")
    auditor.add_argument("--json", action="store_true", help="Wypisz raport JSON")
    promoter = commands.add_parser("promote", help="Sprawdź korekty i utrwal je w kopii programu")
    promoter.add_argument("program", type=Path, help="Oryginalny program strumieniowy")
    promoter.add_argument("state", type=Path, help="Plik z --save-state")
    promoter.add_argument("--model", required=True, help="Nazwa uczonego modelu adaptive")
    promoter.add_argument("--validate", type=Path, action="append", required=True, metavar="CSV",
                          help="Oddzielne próbki kontrolne. Możesz powtórzyć opcję.")
    promoter.add_argument("--threshold", type=int, default=0, help="Próg oceny klasyfikatora 0…100")
    promoter.add_argument("--per-class", action="store_true",
                          help="Wymagaj wszystkich klas i braku spadku trafień w każdej klasie")
    promoter.add_argument("-o", "--output", type=Path, help="Ścieżka nowego programu")
    promoter.add_argument("--json", action="store_true")
    replacer = commands.add_parser("replace", help="Zapisz kopię programu z nowymi wagami sieci")
    replacer.add_argument("program", type=Path, help="Gotowy program ONNX lub SafeTensors")
    replacer.add_argument("name", help="Nazwa klasyfikatora w programie")
    replacer.add_argument("candidate", type=Path, help="Sam klasyfikator z nowymi wagami")
    replacer.add_argument("-o", "--output", type=Path, help="Nowy plik w formacie programu")
    update = commands.add_parser("improve-plan", help="Wstaw propozycje po walidacji i audycie")
    update.add_argument("program", type=Path)
    update.add_argument("candidate", type=Path)
    update.add_argument("--validate", type=Path, required=True, metavar="CSV")
    update.add_argument("-o", "--output", type=Path)
    update.add_argument("--min-groups", type=int, default=32, help="Minimum grup walidacji (domyślnie 32)")
    update.add_argument("--max-regressions", type=int, default=0,
                        help="Liczba dopuszczonych strat przy poprawie netto (domyślnie 0)")
    update.add_argument("--json", action="store_true")
    runner = commands.add_parser("run", help="Wykonaj model")
    runner.add_argument("--device", choices=device.CHOICES, default="cpu", help="Procesor obliczeń ONNX")
    runner.add_argument("model", type=Path)
    for command in (runner, verifier):
        command.add_argument("--shared", nargs="+", type=byte_value, help="Ostatnie pole wspólne dla batch")
        command.add_argument("--rows-json", action="store_true", help="Bajty i status każdej ramki")
        command.add_argument("--deadline", type=int, help="Termin dla --jobs w minutach")
        command.add_argument("--json", action="store_true", help="Plan lub wynik każdego rekordu w JSON, z bajtami lub decyzją i statusem")
        inputs = command.add_mutually_exclusive_group()
        if command is runner:
            inputs.add_argument("--tensor", metavar="JSON", help="Wejście sieci net jako JSON lub @plik.json. Przy kilku wyjściach "
                                     "wynik to obiekt z ich nazwami")
            inputs.add_argument("--values", metavar="JSON", help="Pola rekordu jako JSON lub @plik.json")
            runner.add_argument("--units", type=Path, metavar="PLIK", help="Jednostki dla --values")
        inputs.add_argument("--jobs", nargs="*", type=int, help="Od 0 do 24 czasów w minutach")
        inputs.add_argument("--rows", type=Path, metavar="CSV",
                            help="Ramki w pliku CSV bez nagłówka, jeden rekord na linię")
        inputs.add_argument("text", nargs="?", default="", help="Tekst wejściowy UTF-8")
        inputs.add_argument("--stdin", action="store_true", help="Czytaj surowe bajty ze stdin")
        inputs.add_argument("--bytes", nargs="+", type=byte_value, metavar="N",
                            help="Podaj bajty jako liczby 0–255 oddzielone spacjami")
    runner.add_argument("--chunk-size", type=int, metavar="N",
                        help="Czytaj maksymalnie N bajtów na porcję")
    runner.add_argument("--resume", type=Path, metavar="PLIK",
                        help="Wznów strumień z wcześniej zapisanego stanu")
    runner.add_argument("--save-state", type=Path, metavar="PLIK",
                        help="Zapisz stan po ostatniej porcji, bez wysyłania EOF")
    runner.add_argument("--live", action="store_true",
                        help="Wysyłaj wyniki po każdej porcji, także przed końcem strumienia")
    runner.add_argument("--trace", action="store_true", help="Pokaż kroki .safetensors na stderr")
    for action in (converter, checker, verifier, compiler, inspector, runner):
        net_limits.add_options(action)
    args = parser.parse_args()
    token = None
    try:
        if is_net_program(args):
            from aim_lang.net.cli import command
            raise SystemExit(command(args))
        if net_limits.given(args):
            path = args.model if args.command in ("inspect", "run") else args.source
            path.stat()  # Przy błędnej ścieżce powiedz o braku pliku, a nie o rodzaju programu.
            if args.command == "run":
                raise ValueError("--max-weights i --max-steps w run wymagają programu net i --tensor.")
            raise ValueError("--max-weights i --max-steps dotyczą tylko programów net.")
        if args.command in ("check", "test", "pack", "build"):
            if args.source and args.source.suffix.lower() == ".json":
                if args.command == "test":
                    from aim_lang.assistant.binding_tests import command
                    raise SystemExit(command(args))
                if args.command == "pack":
                    from aim_lang.assistant.binding_pack import command
                    raise SystemExit(command(args))
            from aim_lang.assistant.project import is_assistant
            if is_assistant(args.source):
                from aim_lang.assistant.project_cli import command
                raise SystemExit(command(args, write_outputs))
            if args.command == "pack" and args.include:
                raise ValueError("--include dotyczy tylko asystenta lub wiązania.")
        if args.command == "agree":
            raise SystemExit(agreement.command(args))
        if args.command == "devices":
            print("Wykonawcy ONNX • " + ", ".join(device.available()))
            print("SafeTensors • cpu")
            return
        if args.command == "run":
            if args.units is not None and args.values is None:
                runner.error("--units wymaga --values.")
            if args.values is not None and (args.shared or args.chunk_size is not None or
                    args.live or args.resume or args.save_state or args.trace or args.deadline is not None):
                runner.error("--values przyjmuje jeden rekord bez opcji strumienia, --shared i --deadline.")
            token = device.DEVICE.set(device.select(args.device, args.model))
            if args.values is not None:
                from aim_lang.records.values import run_values
                raise SystemExit(run_values(args))
        if args.command in ("schema", "csv-check", "action"):
            raise SystemExit(schema.run(args))
        if args.command == "learn":
            raise SystemExit(project.command(args))
        if args.command == "history":
            raise SystemExit(history.command(args))
        if args.command == "serve":
            raise SystemExit(serve.command(args))
        if args.command == "tool":
            raise SystemExit(tool.command(args))
        if args.command == "evolve":
            raise SystemExit(evolve.command(args))
        if args.command == "pack":
            raise SystemExit(page.command(args))
        if args.command in ('generation', 'diff'):
            raise SystemExit(generations.command(args))
        if args.command == "study":
            raise SystemExit(study.command(args))
        if args.command == "chat":
            raise SystemExit(session.run_chat(args))
        if args.command == "offers":
            raise SystemExit(offers.command(args))
        if args.command == "resolve":
            raise SystemExit(resolve.command(args))
        if args.command == "evidence":
            raise SystemExit(evidence.command(args))
        if args.command == "build" and args.source.suffix.lower() == ".aim":
            from aim_lang.core.syntax import TOKEN
            source = args.source.read_text("utf-8-sig")
            significant = (m.group() for m in TOKEN.finditer(source) if not m.group().isspace() and not m.group().startswith("#"))
            if next(significant, "") == "text" and next(significant, "").isidentifier():
                if any(getattr(args,k,None) for k in ("target","layout","optimize","stream","precision","batch")):
                    raise ValueError("Użyj aim text build dla programu tekstowego.")
                from aim_lang.text.editor import main as text_cli
                raise SystemExit(text_cli(["build", str(args.source), "-o", str(args.source.with_suffix(".model"))]))
        if args.command == "inspect" and args.model.is_dir():
            if (args.model / "language.onnx").is_file() or (args.model / "active.json").is_file():
                from aim_lang.text.editor import main as text_cli
                raise SystemExit(text_cli(["audit", str(args.model)]))
        if args.command == "bundle" or args.command == "inspect" and args.model.is_dir():
            from aim_lang.core.bundle import create, inspect_bundle
            import json
            report = (create(args.source, args.dest) if args.command == "bundle"
                      else inspect_bundle(args.model))
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return
        from aim_lang.records.extensions import dispatch
        if dispatch(args, write_outputs, input_bytes):
            return
        if getattr(args, "shared", None):
            raise ValueError("--shared wymaga batch.")
        if args.command in ("check", "verify", "build", "train") and args.source.suffix.lower() == ".aim":
            from aim_lang.frames import program as frame_io
            target = getattr(args, "target", None)
            if target == "plan" or (target is None and frame_io.plan_source(args.source)):
                from aim_lang.planning import planner
                planner.command(args, write_outputs)
                return
            if args.command == "verify" and (args.jobs is not None or args.deadline is not None or args.json):
                raise ValueError("--jobs i --deadline wymagają planu, a --json planu albo programu AIM 6 lub 7.")
            if target == "frames" or frame_io.frame_source(args.source):
                frame_io.command(args, input_bytes(args) if args.command == "verify" else None,
                                 write_outputs)
                return
            if (getattr(args, "precision", None) or getattr(args, "rows_json", False)
                    or getattr(args, "rows", None) is not None):
                raise ValueError("--precision, --rows i --rows-json są przeznaczone do ramek.")
        if args.command == "test":
            args.cases = None
            if len(args.extra_paths) == 1:
                second = args.extra_paths[0]
                if second.suffix.lower() in (".csv", ".txt") and not second.is_dir():
                    args.cases = second
            if args.match is not None and (args.cases or not args.match.strip()):
                tester.error("-k wymaga niepustego fragmentu nazwy testu i nie dotyczy CSV.")
            raise SystemExit(run_tests(args))
        elif args.command == "check":
            check(args.source)
        elif args.command == "verify":
            from aim_lang.core.streaming import write_all
            write_all(sys.stdout.buffer, verify(args.source, input_bytes(args), layout=args.layout))
        elif args.command in ("build", "train"):
            build(args.source, train_only=args.command == "train",
                  optimize=args.command == "build" and args.optimize,
                  layout=getattr(args, "layout", None), stream=getattr(args, "stream", False),
                  batch=getattr(args, "batch", None))
        elif args.command == "tune":
            from aim_lang.core.tuning import tune, format_report

            report = tune(args.source, name=args.model, hidden=args.hidden,
                          output_prefix=args.output_prefix)
            for warning in report["warnings"]:
                print(warning, file=sys.stderr)
            print(format_report(report, as_json=args.json))
        elif args.command == "inspect":
            inspect_model(args.model, args.json)
        elif args.command == "profile":
            from aim_lang.core.profiling import profile, measure
            if args.worker:
                import json
                print(json.dumps(measure(args.sources[0], sys.stdin.buffer.read(),
                                         args.repeat, args.optimize, args.layout)))
            else:
                profile(args)
        elif args.command == "promote":
            from aim_lang.core.promotion import promote
            import json

            try:
                report = promote(args.program, args.state, name=args.model, validation=args.validate,
                                 threshold=args.threshold, per_class=args.per_class, output=args.output)
            except (OSError, ValueError, KeyError) as error:
                if not args.json:
                    raise
                print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
                parser.exit(1)
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                for comparison in report["validation"]:
                    a, b = comparison["before"], comparison["after"]
                    print(f"{comparison['csv']}  trafne {a['correct']} → {b['correct']} z {a['rows']}, "
                          f"błędne przyjęte {a['accepted_errors']} → {b['accepted_errors']}")
                print(f"Zmienione wartości: {report['audit']['changed_values']}")
                if report["ensembles"]:
                    print("Sprawdź też zespoły: " + ", ".join(report["ensembles"]))
                print(report["output"])
        elif args.command == "improve-plan":
            import json
            from aim_lang.planning.planner import improve_plan
            try:
                result = improve_plan(args.program, args.candidate, args.validate, args.output,
                                      min_groups=args.min_groups, max_regressions=args.max_regressions)
            except (OSError, ValueError, KeyError) as error:
                if not args.json:
                    raise
                print(json.dumps({"ok": False, "error": str(error), **getattr(error, "details", {})}, ensure_ascii=False))
                parser.exit(1)
            if args.json:
                print(json.dumps(result, ensure_ascii=False))
            else:
                print(f"{result['output']} · potwierdzenia {result['before']} → {result['after']}"
                      f" / {result['rows']}, grupy {result['groups']}, regresje {len(result['regressions'])}, audyt OK")
                for warning in result["warnings"]:
                    print(warning, file=sys.stderr)
        elif args.command == "replace":
            from aim_lang.core.replacement import replace

            print(replace(args.program, args.name, args.candidate, output=args.output))
        elif args.command == "audit":
            from aim_lang.core.audit import audit, format_report

            report = audit(args.before, args.after, name=args.model,
                           require_change=args.require_change)
            stream = sys.stdout if report["ok"] or args.json else sys.stderr
            print(format_report(report, as_json=args.json), file=stream)
            if not report["ok"]:
                parser.exit(1)
        elif args.command == "evaluate":
            from aim_lang.core.evaluation import evaluate, format_report

            report = evaluate(args.artifact, args.csv, name=args.model, threshold=args.threshold)
            print(format_report(report, as_json=args.json))
        else:
            run(args)
    except (OSError, ValueError, KeyError) as error:
        if getattr(args, "json", False) and args.command in ("verify", "run", "tool", "serve", "learn", "pack", "test"):
            import json
            print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
            parser.exit(1)
        parser.exit(1, f"aim: {error}\n")
    except RecursionError:
        parser.exit(1, "aim: Zbyt głębokie zagnieżdżenie programu lub pliku modelu.\n")
    except ModuleNotFoundError as error:
        parser.exit(1, f"aim: Brak modułu {error.name}. Zainstaluj pakiety z requirements.txt.\n")
    finally:
        if token is not None:
            device.DEVICE.reset(token)


if __name__ == "__main__":
    main()
