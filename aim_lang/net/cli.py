"""Polecenia dla programów net i ich samodzielnych artefaktów."""

from dataclasses import asdict
from functools import partial
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tokenize import TokenError

import numpy as np
from onnx import helper
from safetensors.numpy import load, save

from .branches import dependent, flat_nodes, has_if, subgraphs
from .syntax import format_net, parse_net
from .build import DTYPES, GRAPH_OPS, OpenInput, build_net, port, shapes_in
from .convert import LIMIT, digest, file_info, load_reference, port_names, read_limited, read_program, translate
from .limits import DEFAULT, from_args, given
from .modules import Modules
from .names import MAX_NAMES_BYTES, names_template, read_names
from .origin import check_optimized, check_same_optimized, check_structure, compare_origin
from .sizes import parse_dims, resize
from .verify import compare, make_session, structure
from .wire import same_bytes


def _json(obj):
    # JSON odtwarza oryginalne nazwy, ale terminal nie wykona sekwencji sterujących.
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + "\n"


def _terminal(value):
    """Wyświetl nazwy i komunikaty pochodzące z pliku w jednym bezpiecznym wierszu."""
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in str(value))


def _write_new(files):
    """Nie zastępuj nawet dowiązania. Przy awarii wycofaj wyłącznie swój zapis."""
    for path in files:
        if path.exists() or path.is_symlink():
            raise ValueError(f"Plik już istnieje: {path}. Wybierz inną nazwę lub katalog.")
    created = []
    try:
        for path, data in files.items():
            with path.open("xb") as stream:
                created.append((path, os.fstat(stream.fileno())))
                stream.write(data)
    except BaseException:
        for path, opened in reversed(created):
            try:
                if os.path.samestat(opened, path.lstat()):
                    path.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                # Zablokowany plik nie może przerwać usuwania pozostałych.
                print(f"aim: nie udało się usunąć {_terminal(path)} ({_terminal(cleanup_error)})",
                      file=sys.stderr)
        raise


def _dependencies(net):
    return ([net.weights_file] if net.weights_file else []) + [g.file for g in net.graphs]


def _source(path, snapshot=None, limits=DEFAULT):
    if path.suffix.lower() != ".aim":
        raise ValueError("Podaj źródło net z rozszerzeniem .aim.")
    if snapshot is None:
        target = path.resolve(strict=True)
        raw = read_limited(target)
    else:
        target, raw = snapshot
    modules = Modules(target)
    net = parse_net(raw.decode("utf-8-sig"), modules)
    base = target.parent
    files = {}
    used = 0
    for name in dict.fromkeys(_dependencies(net)):
        try:
            target = (base / name).resolve(strict=True)
        except FileNotFoundError as exc:
            kind = "wag" if name == net.weights_file else "fragmentu graph"
            raise ValueError(f"Brak pliku {kind} {name!r} obok programu.") from exc
        if target.parent != base:
            raise ValueError(f"Plik {name!r} prowadzi poza katalog programu.")
        files[name] = read_program(target, limits, used)
        used += len(files[name])
    return net, files, {**modules.files, path.name: raw}


def _bundle(net, files):
    # Zachowujemy dokładne bajty zależności, także nagłówek i kolejność wag.
    payload = {"aim.source": format_net(net).encode(), **files}
    return save({name: np.frombuffer(data, np.uint8) for name, data in payload.items()})


def _compiled(data, limits=DEFAULT):
    try:
        tensors = load(data)
    except Exception as exc:
        raise ValueError("Nie można odczytać sieci SafeTensors.") from exc
    return _rebuild(tensors, limits)


def _rebuild(tensors, limits):
    """Zbuduj model z części archiwum. Opróżnia tensors, żeby nie trzymać dwóch kopii wag."""
    if "aim.source" not in tensors or any(a.dtype != np.uint8 or a.ndim != 1 for a in tensors.values()):
        raise ValueError("Oczekiwano programu net zbudowanego przez aim build.")
    source = tensors.pop("aim.source").tobytes()
    if len(source) > 2 * LIMIT:
        # Większy limit wag nie zwiększa miejsca na sam kod.
        raise ValueError(f"Kod programu w SafeTensors przekracza {2 * LIMIT} B.")
    net = parse_net(source.decode("utf-8"))
    if set(tensors) != set(_dependencies(net)):
        raise ValueError("Niepełny lub nadmiarowy zestaw plików w sieci SafeTensors.")
    files = {name: tensors.pop(name).tobytes() for name in list(tensors)}
    return build_net(net, files, limits, consume=True)


def _read_compiled(path, limits):
    """Kod, wagi i fragmenty w jednym pliku. Każda część ma osobną kontrolę po odczycie."""
    if path.is_file() and path.stat().st_size > 2 * limits.bytes:
        raise limits.weights_error(f"Za duży plik {path.name!r}", -(-path.stat().st_size // 2))
    return read_limited(path, 2 * limits.bytes)


def _model(path, snapshot=None, limits=DEFAULT):
    """Model i jego pliki pochodzą z jednego odczytu, także przy zmianach na dysku."""
    if path.suffix.lower() == ".aim":
        net, dependencies, sources = _source(path, snapshot, limits)
        info = {name: file_info(data) for name, data in (dependencies | sources).items()}
        return build_net(net, dependencies, limits, consume=True), info
    if path.suffix.lower() == ".safetensors":
        raw = _read_compiled(path, limits)
        return _compiled(raw, limits), {path.name: file_info(raw)}
    model, _, info = load_reference(path, limits)
    return model, info["files"]


def _build(path, snapshot=None, limits=DEFAULT):
    net, files, _ = _source(path, snapshot, limits)
    model = build_net(net, files, limits)
    bundle = _bundle(net, files)
    del files
    data = model.SerializeToString()
    del model
    # Drugi model powstaje wyłącznie z pliku .safetensors. Porównujemy wszystkie bajty.
    if len(bundle) > 2 * limits.bytes or not same_bytes(_compiled(bundle, limits), data):
        raise ValueError("Nie udało się odtworzyć identycznego planu z SafeTensors.")
    make_session(data)
    targets = {path.with_suffix(".onnx"): data, path.with_suffix(".safetensors"): bundle}
    _write_new(targets)
    for name, raw in targets.items():
        print(f"{_terminal(name)}  ({len(raw)} B)")


def _cases(path):
    if not path:
        return None, None
    raw = read_limited(path)
    try:
        # mmap ani pickle nie są potrzebne. Odrzuć archiwa i sprawdź rozmiar przed alokacją.
        stream = BytesIO(raw)
        version = np.lib.format.read_magic(stream)
        if version not in ((1, 0), (2, 0)):
            raise ValueError
        header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = header(stream)
        if dtype.kind not in "fiub" or any(d <= 0 for d in shape):
            raise ValueError
        values = np.frombuffer(raw, dtype=dtype, offset=stream.tell())
        cases = values.reshape(shape, order="F" if fortran else "C")
    except (ValueError, TypeError, EOFError, OverflowError, SyntaxError, TokenError,
            RecursionError, IndexError) as exc:
        raise ValueError("Podaj poprawny numeryczny plik .npy z wymiarem N na początku.") from exc
    return cases, digest(raw)


def _ports(model):
    """Rodzaj, numer i opis każdego portu. Przy jednym wyjściu numer to None, bo raport go nie podaje."""
    graph = model.graph
    several = len(graph.output) > 1
    return [(kind, i if several else None, port) for kind, ports in (("input", graph.input), ("output", graph.output))
            for i, port in enumerate(ports)]


def _metadata(model):
    """Zbierz opisy modelu, grafu i portów. Bez producenta oraz nazw i opisów węzłów.

    Opis modelu i grafu ma klucz tekstowy, a opis portu trójkę: rodzaj, numer i pole.
    """
    graph = model.graph
    # Jawna wersja 0 jest informacją, więc odróżnij ją od braku pola.
    version = str(model.model_version) if model.HasField("model_version") else None
    fields = {"doc_string": model.doc_string, "domain": model.domain, "model_version": version,
              "graph.doc_string": graph.doc_string,
              "graph.metadata_props": {p.key: p.value for p in graph.metadata_props}}
    for kind, i, port in _ports(model):
        marks = [port.type.denotation, *(d.denotation for d in port.type.tensor_type.shape.dim)]
        fields |= {(kind, i, "doc_string"): port.doc_string, (kind, i, "denotation"): marks if any(marks) else [],
                   (kind, i, "metadata_props"): {p.key: p.value for p in port.metadata_props}}
    return {p.key: p.value for p in model.metadata_props}, fields


def _losses(original, model):
    """Wymień nazwy portów i opisy, których nie obejmuje kontrola obliczeń.

    Przy kilku wyjściach wpis podaje numer i nazwę portu, a zamienione nazwy wyjść mają osobną listę.
    """
    several = len(original.graph.output) > 1
    swapped = _swapped(original, model)
    wrong = {item["position"] for item in swapped}
    renamed = [(kind, i, {"reference": a.name, "program": b.name})
               for (kind, i, a), (*_, b) in zip(_ports(original), _ports(model), strict=True)
               if a.name != b.name and not (kind == "output" and i in wrong)]
    names = {(kind, i): port.name for kind, i, port in _ports(original)}

    def shown(key):
        if isinstance(key, str):
            return key
        kind, i, field = key
        return {"port": kind, "position": i, "name": names[kind, i], "field": field} if several else f"{kind}.{field}"

    (props, fields), (kept_props, kept) = _metadata(original), _metadata(model)
    report = {"renamed_ports": [{"port": kind, "position": i, **pair} for kind, i, pair in renamed] if several else
              {kind: pair for kind, _, pair in renamed}, "missing_metadata": {
        "metadata_props": [key for key, value in props.items() if kept_props.get(key) != value],
        "fields": [shown(key) for key, value in fields.items() if value and kept[key] != value]}}
    return {**report, "swapped_ports": swapped} if several else report


def _swapped(original, model):
    """Wyjścia programu z nazwą, która należy do innego wyjścia wzorca.

    Dobre są dwie nazwy: z pliku ONNX i ta, którą nadałby convert. Aplikacja czyta wyniki po nazwie,
    więc dostałaby liczby z innego wyjścia.
    """
    if not 1 < len(original.graph.output) == len(model.graph.output):
        return []
    converted = port_names(original.graph)
    names = [v.name for v in original.graph.output]
    owner = {good: i for i, name in enumerate(names) for good in (name, converted[name])}
    return [{"port": "output", "position": i, "reference": names[i], "program": value.name, "belongs_to": owner[value.name]}
            for i, value in enumerate(model.graph.output) if owner.get(value.name, i) != i]


def _loss_warnings(report):
    labels = {"input": "wejścia", "output": "wyjścia"}
    renamed = report["renamed_ports"]
    for kind, names in renamed.items() if isinstance(renamed, dict) else ((item["port"], item) for item in renamed):
        yield (f"Zmieniona nazwa {labels[kind]}: {names['reference']!r} → {names['program']!r}. "
               "Aplikacja musi użyć nowej nazwy.")
    missing = [n if isinstance(n, str) else f"{n['port']} {n['name']!r}.{n['field']}"
               for names in report["missing_metadata"].values() for n in names]
    if missing:
        more = f" i {len(missing) - 5} innych" if len(missing) > 5 else ""
        yield (f"Brakujące lub inne metadane niż we wzorcu: {', '.join(missing[:5])}{more}. "
               "Jeśli ich potrzebujesz, zachowaj oryginalny model.")


def _missing_branches(proof):
    """Pary (wynik if, gałęzie bez ani jednej zwykłej próby)."""
    for item in proof.get("conditions", ()):
        missing = [side for side in ("then", "else") if not item[side]]
        if missing:
            yield item["output"], missing


def _branch_lines(proof):
    """Liczba prób w gałęziach. Brak prób zapisujemy wprost, bo zgodność liczb go nie pokazuje."""
    missing_in = dict(_missing_branches(proof))
    for item in proof.get("conditions", ()):
        yield f"Warunek if {item['output']!r}: próby w then: {item['then']}, w else: {item['else']}."
        missing = missing_in.get(item["output"])
        if missing:
            yield (f"  Brak pełnego pokrycia: żadna próba nie wybrała gałęzi {' ani '.join(missing)}. "
                   "Porównano jej strukturę, wagi i wyniki liczone osobno.")
        if item["choice_differs"]:
            yield (f"  W {item['choice_differs']} próbach optymalizacja ONNX Runtime zmieniła wybór gałęzi. "
                   "Wartość leży tuż przy progu. Tych prób nie zaliczono żadnej gałęzi.")
        if item["forced_undefined"]:
            yield (f"  W {item['forced_undefined']} próbach gałąź spoza ścieżki, policzona na siłę, "
                   "dała błąd, NaN lub nieskończoność. Zwykłe wykonanie jej wtedy nie liczy.")


def _bits_line(what, part):
    if part["exact"]:
        return f"{what}: te same bity w {part['cases']} próbach."
    size = "są wartości nieskończone lub NaN" if part["nonfinite"] else (
        f"największa różnica {part['max_absolute']:.2g}, względnie {part['max_relative']:.2g}")
    return f"{what}: inne bity w {part['mismatches']} z {part['cases']} prób, {size}."


def _origin_lines(report):
    """Co ustalono na podstawie --dim i jak program ma się do oryginału."""
    sizes = ", ".join(f"{d['name'] or '{input}:{axis}'.format(**d)} = {d['size']}" for d in report["dimensions"])
    yield f"Wymiary wejścia z --dim: {sizes}."
    ready = report["precomputed"]
    if ready["values"] or ready["floats"]:
        yield (f"Stałe policzone z góry z rozmiarów: {len(ready['values']) + len(ready['floats'])}, "
               f"w tym ułamkowe: {len(ready['floats'])}. Usunięte działania: {ready['removed_operations']}, "
               f"wagi: {ready['removed_weights']}.")
    found = report["original"]

    def lines(what, part):
        if isinstance(part, dict):
            return [_bits_line(what, part)]
        return [_bits_line(f"{what}, wyjście {item['reference']!r}", item) for item in part]

    untouched = found["untouched"]["optimized"]
    yield from lines("Oryginał z tymi wymiarami", found["final"] if "final" in found else found["finals"])
    yield from lines("Nietknięty oryginał bez optymalizacji ONNX Runtime", found["untouched"]["plain"])
    yield from lines("Nietknięty oryginał z optymalizacją", untouched)
    threads, optimized = found["notes"]
    if not all(part["exact"] for part in ([untouched] if isinstance(untouched, dict) else untouched)):
        yield optimized
    yield threads


def _independent(graph):
    """Wyjścia, do których w grafie nie prowadzi żadna droga od wejścia. Próby nie mają tu głosu."""
    reached = dependent(graph)
    return [{"position": i, "name": v.name} for i, v in enumerate(graph.output) if v.name not in reached]


def _unsettled(proof, independent):
    """Powody, dla których stały wynik wzorca niczego nie rozstrzyga."""
    if "constant_reference" in proof:
        return ["Wzorzec daje wynik stały na całej próbie. Sprawdzenie nierozstrzygające."
                ] if proof["constant_reference"] else []
    if len(independent) == len(proof["finals"]):
        return ["Żadne wyjście sieci nie zależy od jej wejścia. Sprawdzenie nierozstrzygające."]
    fixed = {item["position"] for item in independent}
    return [f"Wyjście {item['reference']!r} zależy od danych, ale wzorzec daje na nim wynik stały na całej próbie. "
            "Sprawdzenie nierozstrzygające." for item in proof["finals"]
            if item["constant_reference"] and item["position"] not in fixed]


def _swapped_error(original, swapped):
    names = [v.name for v in original.graph.output]
    return "\n".join(
        f"Zamienione nazwy wyjść: program nazywa {item['program']!r} wynik, który we wzorcu nazywa się "
        f"{item['reference']!r}, a ta nazwa należy do wyjścia {names[item['belongs_to']]!r}. Aplikacja czytająca "
        "wyniki po nazwie dostałaby złe liczby." for item in swapped)


def _sized_compare(original, model, cases, auto):
    """Jak compare, ale błąd wykonania tłumaczy się tym, że sieć może nie pasować do długości."""
    try:
        return compare(original, model, cases, auto=auto)
    except ValueError as exc:
        if "ONNX Runtime" not in str(exc):
            raise
        raise ValueError("Sieć z wymiarami z --dim nie daje się policzyć. Model może działać tylko dla długości, "
                         f"dla której go zapisano, albo próba wykracza poza jego dane. Szczegóły: {exc}") from exc


def _verify(args, limits):
    converting = args.command == "convert"
    ref = args.model if converting else args.against
    sized = None
    if getattr(args, "dim", None):
        pairs = parse_dims(args.dim)
        _, sized, snapshot = load_reference(ref, limits, partial(resize, pairs))
        built = check_structure(sized, pairs)
        original, shapes = sized.model, sized.shapes
    else:
        original, shapes, snapshot = load_reference(ref, limits)
    files = {}
    if converting:
        dest = args.output or ref.with_name(ref.stem + "-net.aim")
        if dest.suffix.lower() != ".aim" or not dest.parent.is_dir():
            raise ValueError("Podaj plik .aim w istniejącym katalogu wyjściowym.")
        template = args.names_template
        if args.flat and (args.names or template):
            raise ValueError("--flat nie wydziela funkcji, więc nie łączy się z --names ani --names-template.")
        if (args.names or template) and has_if(original.graph):
            raise ValueError("Program z if nie wydziela jeszcze funkcji fn, więc nie łączy się z --names "
                             "ani --names-template.")
        if template and (template.suffix.lower() != ".json" or not template.parent.is_dir()):
            raise ValueError("Podaj w --names-template plik .json w istniejącym katalogu.")
        raw_names = read_limited(args.names, MAX_NAMES_BYTES) if args.names else None
        names = None if raw_names is None else read_names(raw_names)
        with shapes_in(original, shapes) as inferred:
            text, assets, model, report = translate(inferred, dest.stem, strict=args.strict, flat=args.flat,
                                                    names=names, limits=limits)
        del inferred
        if names is not None:
            report["discovery"]["names"].update(file=args.names.name, **file_info(raw_names))
        files = {dest.parent / name: raw for name, raw in assets.items()}
        files[dest] = text.encode("utf-8")
        manifest = {p.name: file_info(raw) for p, raw in files.items()}
    else:
        try:
            model, manifest = _model(args.source, limits=limits)
        except OpenInput as exc:
            raise ValueError(f"Program {args.source.name!r} musi mieć stałe wymiary wejścia. {exc.problem} "
                             "Oryginał ze zmiennym wymiarem podaj w --against.") from None
        report = {"program": str(args.source)}
    report["files"] = manifest
    report["program_bytes"] = sum(item["bytes"] for item in manifest.values())
    cases, checksum = _cases(args.cases)
    auto = cases is None or args.with_probes
    if sized:
        expected, found = (port(m.graph.input[0], limits) for m in (original, model))
        if (expected.dtype, expected.shape) != (found.dtype, found.shape):
            raise ValueError(f"Program ma wejście {found.dtype} {list(found.shape)}, a oryginał z --dim "
                             f"{expected.dtype} {list(expected.shape)}. Podaj te same wymiary co przy konwersji.")
    graph_check = structure(original, model)
    several, swapped = len(original.graph.output) > 1, _swapped(original, model)
    origin = None
    try:
        proof = (_sized_compare if sized else compare)(original, model, cases, auto=auto)
        if sized:
            origin = {"structure": built, **compare_origin(sized, model, cases, auto, graph_check["exact"])}
            if proof["exact"] and graph_check["exact"] and (origin["exact"] or origin["only_after_optimization"]):
                check_optimized(sized, model, cases, auto)  # Próby niczego tu nie rozstrzygają.
            report.update(dimensions=sized.dimensions, precomputed=sized.precomputed, original=origin)
        elif has_if(original.graph) and proof["exact"] and graph_check["exact"]:
            check_same_optimized(original, model, cases, auto)
    except ValueError as exc:
        if not swapped or len(model.graph.input) != 1:
            raise
        # Zamienione nazwy to błąd także wtedy, gdy liczb nie da się porównać, np. przez inne kształty.
        report.update(reference=snapshot, structure=graph_check, verification=None, cases_sha256=checksum, ok=False,
                      **_losses(original, model), error=f"{_swapped_error(original, swapped)}\n{exc}")
        if args.json:
            print(_json(report), end="")
        else:
            for line in report["error"].split("\n"):
                print(_terminal(line), file=sys.stderr)
        return 1
    # Zależność czytamy z oryginału, więc wyjście liczone z samego rozmiaru nie uchodzi za niezależne.
    independent = _independent((sized.source if sized else original).graph) if several else []
    # Powody, dla których zgodne wyniki niczego nie rozstrzygają.
    unsettled = _unsettled(proof, independent)
    if getattr(args, "require_branches", False):
        changed = {item["output"]: item["choice_differs"] for item in proof.get("conditions", ())}
        unsettled += [f"Warunek if {name!r}: żadna próba nie wybrała gałęzi {' ani '.join(missing)}, "
                      "a --require-branches tego wymaga." + (
                          f" Nie zaliczono {changed[name]} prób, w których optymalizacja ONNX Runtime zmieniła "
                          "wybór gałęzi." if changed[name] else "") for name, missing in _missing_branches(proof)]
    losses = _losses(original, model)
    agree = proof["exact"] and graph_check["exact"] and (not origin or origin["exact"]) and not swapped
    report.update(reference=snapshot, structure=graph_check, verification=proof, cases_sha256=checksum,
                  ok=agree and not unsettled, **losses, **({"independent_outputs": independent} if several else {}))
    if cases is None:
        report["warning"] = "Nie sprawdzono na Twoich danych. Użyto tylko prób automatycznych."
    if not proof["exact"]:
        report["error"] = "Wynik lub warstwa różni się bitowo od wzorca."
    elif not graph_check["exact"]:
        report["error"] = "Wyniki prób są zgodne, ale struktura grafu lub wagi się różnią."
    elif origin and origin["only_after_optimization"]:
        report["error"] = ("Program i oryginał z wymiarami z --dim dają te same bity bez optymalizacji ONNX Runtime, "
                           "ale różnią się po jej włączeniu, czyli w zwykłym użyciu. AIM nie przyjmuje takiej różnicy.")
    elif origin and not origin["exact"] and origin["first_mismatch"]["stage"] == "untouched":
        report["error"] = ("W zwykłym użyciu program daje te same bity co oryginał z wymiarami z --dim, ale bez optymalizacji "
                           "ONNX Runtime daje inne bity niż nietknięty plik.")
    elif origin and not origin["exact"]:
        report["error"] = "Program daje inne bity niż oryginał z wymiarami z --dim."
    elif swapped:
        report["error"] = _swapped_error(original, swapped)
    elif unsettled:
        report["error"] = "\n".join(unsettled)
    if report["ok"] and converting:
        files[dest.with_suffix(".report.json")] = _json(report).encode()
        if template:
            if template.resolve() in {p.resolve() for p in files}:
                raise ValueError("Plik --names-template ma taką samą nazwę jak inny plik wyniku.")
            files[template] = names_template(report["discovery"]["functions"], names).encode()
        _write_new(files)
    if args.json:
        print(_json(report), end="")
    else:
        if not report["ok"]:
            for line in report["error"].split("\n"):
                print(_terminal(line), file=sys.stderr)
            mismatch = (proof["first_mismatch"] or graph_check["first_mismatch"]
                        or origin and origin["first_mismatch"])
            if mismatch:
                print(_json(mismatch), file=sys.stderr)
        else:
            if converting:
                counts = (f"{report['native_ops']}/{report['total_ops']} operacji w net"
                          if report["total_ops"] else "tylko kroki pomocnicze")
                print(f"{_terminal(dest)}  ({counts}, fragmenty graph: {len(report['fragments'])}, "
                      f"kroki pomocnicze: {report['auxiliary_ops']})")
                for fn in report["discovery"]["functions"]:
                    print(f"fn {fn['name']}  ·  wywołania: {fn['calls']}, "
                          f"operacje w funkcji: {len(fn['operators'])}")
                    if "generated_name" in fn:
                        print(f"  Nazwa z pliku. Bez niego: {fn['generated_name']}.")
                    elif "suggested_name" in fn:
                        print(f"  Struktura funkcji sugeruje nazwę {fn['suggested_name']}.")
                stats = report["discovery"]
                if template:
                    print(f"Uzupełnij nazwy i opisy w pliku {_terminal(template)}, "
                          "a potem podaj go w --names.")
                if stats["functions"]:
                    print(f"Kod AIM: {stats['source_bytes']} B, "
                          f"w trybie --flat: {stats['flat_bytes']} B.")
                encoding = report["weight_encoding"]
                if encoding["functions"]:
                    print(f"Macierze z odtwarzaniem: {len(encoding['functions'])}. "
                          f"Oszczędność w pliku wag po odjęciu kosztu deklaracji: "
                          f"{encoding['saved_bytes']} B.")
                if stats["functions"] or encoding["functions"]:
                    print(f"Kod z wagami i fragmentami: {encoding['stored_program_bytes']} B, "
                          f"w trybie --flat: {encoding['flat_program_bytes']} B.")
                memory = report["memory"]
                print(f"Wagi: {memory['weights_bytes']} B, w tym identyczne kopie: "
                      f"{memory['duplicate_weights_bytes']} B.")
                print(f"Statyczny szczyt aktywacji: {memory['peak_live_activation_bytes']} B, "
                      f"z zachowanym wejściem: {memory['peak_with_input_bytes']} B. "
                      "Bez pomiaru RAM procesu.")
                if memory.get("both_branches_counted"):
                    print("Szczyt aktywacji to górna granica. Policzono obie gałęzie if, choć działa jedna.")
            what = f"każdego z {len(original.graph.output)} wyjść" if several else "wyniku"
            print(f"Zgodna struktura i wagi. Zgodność bitowa warstw i {what} na {proof['cases']} próbach, "
                  f"w tym {proof['user_cases']} własnych.")
            if independent:
                print(_terminal(f"Wyjścia, które nie zależą od wejścia: {', '.join(repr(v['name']) for v in independent)}. "
                                "Porównano ich budowę, wagi i wartość."))
            for line in _branch_lines(proof):
                print(_terminal(line))
            for line in _origin_lines(report) if sized else ():
                print(_terminal(line))
        if report["ok"] and converting and report["discovery"].get("names", {}).get("unused"):
            print(f"Wpisy z pliku nazw bez funkcji w tym modelu: {len(report['discovery']['names']['unused'])}. "
                  "Ich sygnatury są w raporcie.", file=sys.stderr)
        if report["ok"] or not converting:
            for warning in _loss_warnings(report):
                print(_terminal(warning), file=sys.stderr)
        if "warning" in report:
            print(report["warning"], file=sys.stderr)
    return 0 if report["ok"] else (2 if agree else 1)


def _run(args, limits):
    model, _ = _model(args.model, limits=limits)
    data = args.tensor
    if data.startswith("@"):
        data = read_limited(Path(data[1:])).decode("utf-8-sig")
    value = json.loads(data)
    expected = port(model.graph.input[0], limits)
    dtype = np.dtype(helper.tensor_dtype_to_np_dtype(DTYPES[expected.dtype]))
    try:
        # Konwersja do dtype modelu nie może obcinać części ułamkowej ani zawijać bajtów.
        raw = np.asarray(value, dtype=object)
        if raw.shape != expected.shape:
            raise ValueError
        if dtype.kind in "iu":
            bounds = np.iinfo(dtype)
            valid = all(type(x) is int and bounds.min <= x <= bounds.max for x in raw.flat)
        elif dtype.kind == "b":
            valid = all(type(x) is bool for x in raw.flat)
        else:
            valid = all(type(x) in (float, int) for x in raw.flat)
        if not valid:
            raise ValueError
        with np.errstate(over="ignore"):
            x = raw.astype(dtype)
        if not np.isfinite(x).all():
            raise ValueError
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"Oczekiwano tensora {expected.dtype} o kształcie {expected.shape}.") from exc
    outputs = [port(v, limits) for v in model.graph.output]
    # Model i jego bajty nie są potrzebne w czasie obliczeń.
    data = model.SerializeToString()
    del model
    session = make_session(data)
    del data
    try:
        results = session.run(None, {expected.name: x})
    except Exception as exc:
        raise ValueError(f"Błąd wykonania sieci: {exc}") from exc
    several = len(outputs) > 1
    for output, y in zip(outputs, results, strict=True):
        output_dtype = np.dtype(helper.tensor_dtype_to_np_dtype(DTYPES[output.dtype]))
        if y.shape != output.shape or y.dtype != output_dtype:
            raise ValueError(f"Niezgodny wynik {output.name!r}. Oczekiwano {output_dtype} {output.shape}, "
                             f"otrzymano {y.dtype} {y.shape}.")
        if not np.isfinite(y).all():
            raise ValueError(f"Wynik sieci {f'{output.name!r} ' if several else ''}zawiera NaN lub nieskończoność.")
    found = [{"output": y.tolist(), **asdict(output)} for output, y in zip(outputs, results)]
    if args.json:
        print(_json({"ok": True, **({"outputs": found} if several else found[0])}), end="")
    else:
        print(json.dumps({item["name"]: item["output"] for item in found} if several else found[0]["output"],
                         allow_nan=False))


def _inspect(args, snapshot, limits):
    model, _ = _model(args.model, snapshot, limits)
    ops = [n.op_type for _, n in flat_nodes(model.graph)]
    outputs = [asdict(port(v, limits)) for v in model.graph.output]
    info = {"kind": "net", "name": model.graph.name, "input": asdict(port(model.graph.input[0], limits)),
            **({"outputs": outputs} if len(outputs) > 1 else {"output": outputs[0]}), "operations": ops,
            "graph_operations": [op for op in ops if op in GRAPH_OPS],
            "opset": model.opset_import[0].version, "ir_version": model.ir_version}
    # Lista operations obejmuje obie gałęzie, a conditions mówi, które działania do nich należą.
    if has_if(model.graph):
        info["conditions"] = [
            {"output": n.output[0], "compare": model.graph.node[i - 1].op_type,
             "operands": list(model.graph.node[i - 1].input),
             **{side: [inner.op_type for inner in branch.node]
                for side, branch in zip(("then", "else"), subgraphs(n))}}
            for i, n in enumerate(model.graph.node) if n.op_type == "If"]
    if args.json:
        print(_json(info), end="")
    else:
        print(f"Sieć AIM {_terminal(info['name'])}  (opset {info['opset']}, IR {model.ir_version})")
        for key, t in (("input", info["input"]), *(("output", t) for t in outputs)):
            print(f"{key} {_terminal(t['name'])}  {t['dtype']} {t['shape']}")
        def shown(node):
            if node.op_type != "If":
                return node.op_type
            sides = (" → ".join(n.op_type for n in branch.node) for branch in subgraphs(node))
            return "If {{ {} }} else {{ {} }}".format(*sides)
        print(" → ".join(map(shown, model.graph.node)))


def _multi(args, path=None, source=None):
    """multi nie przechodzi przez wykonawcę CPU."""
    from .multi import read_multi, translate_multi

    if given(args):
        raise ValueError("--max-weights i --max-steps nie dotyczą trybu multi. Ma on własne, stałe limity.")
    if args.command == "convert":
        if args.strict or args.flat or args.cases or args.with_probes:
            raise ValueError("--multi sprawdza strukturę bez --strict, --flat, --cases i --with-probes.")
        if args.names or args.names_template:
            raise ValueError("--multi nie wydziela funkcji, więc nie łączy się z --names ani --names-template.")
        if getattr(args, "dim", None):
            raise ValueError("--multi zachowuje zmienne wymiary, więc nie łączy się z --dim.")
        dest = args.output or args.model.with_name(args.model.stem + "-multi.aim")
        files, report = translate_multi(args.model, dest, args.lower_op)
        files[dest.with_suffix(".report.json")] = _json(report).encode()
        _write_new(files)
    else:
        model, report = read_multi(source, path, inspect=args.command == "inspect")
        if args.command == "build":
            dest = path.with_suffix(".onnx")
            _write_new({dest: model.SerializeToString()})
            print(_terminal(dest))
    if getattr(args, "json", False):
        print(_json(report), end="")
    else:
        print(f"net multi {_terminal(report['name'])}  (wejścia: {report['inputs']}, "
              f"wyjścia: {report['outputs']}, operacje: {report['nodes']}). "
              "Bez weryfikacji wyników i szybkości.")
        if report.get("lowered"):
            print("Eksperymentalne rozwinięcia: " + _terminal(report["lowered"]))
        if report.get("functions"):
            print("Wywołania funkcji: " + _terminal(report["functions"]))
        if report["unpinned_files"]:
            print("Brak potwierdzonych wag: " + _terminal(report["unpinned_files"]))
    return 0


def _is_gguf_artifact(path: Path) -> bool:
    if not path.is_file():
        return False
    ext = path.suffix.lower()
    if ext == ".aim":
        return 'domain "aim.gguf"' in read_limited(path)[:4096].decode("utf-8-sig", errors="replace")
    if ext == ".onnx":
        with path.open("rb") as f:
            head = f.read(4096)
            if b"aim.gguf" in head:
                return True
            size = os.fstat(f.fileno()).st_size
            if size > 4096:
                f.seek(max(0, size - 65536))
                return b"aim.gguf" in f.read(65536)
        return False
    return False


def _run_gguf(args):
    from aim_lang.weights.bind import (
        decode_gguf_tokens,
        encode_gguf_prompt,
        load_bound_gguf,
        run_gguf_forward,
    )

    if given(args):
        raise ValueError("--max-weights i --max-steps nie dotyczą programów aim.gguf.")
    include_tok = args.tensor is None
    gguf_path, cfg, tensors, meta = load_bound_gguf(args.model, include_tokenizer=include_tok)
    if args.tensor is not None:
        data = args.tensor
        if data.startswith("@"):
            data = read_limited(Path(data[1:])).decode("utf-8-sig")
        value = json.loads(data)
        if not isinstance(value, list) or not value:
            raise ValueError("Oczekiwano jednowymiarowego tensora i32 [tokens] z identyfikatorami tokenów.")
        if isinstance(value[0], list):
            if len(value) != 1 or not value[0] or any(isinstance(x, list) for x in value[0]):
                raise ValueError("Oczekiwano tensora i32 o kształcie (tokens,) lub (1, tokens).")
            token_ids = value[0]
        else:
            token_ids = value
        if not all(type(x) is int for x in token_ids):
            raise ValueError("Identyfikatory tokenów w --tensor muszą być liczbami całkowitymi.")
        logits, _ = run_gguf_forward(gguf_path, cfg, tensors, token_ids, max_new_tokens=0)
        out_list = logits.tolist()
        if args.json:
            print(
                _json(
                    {
                        "ok": True,
                        "name": "logits",
                        "dtype": "f32",
                        "shape": [cfg["vocab"]],
                        "output": out_list,
                    }
                ),
                end="",
            )
        else:
            print(json.dumps(out_list, allow_nan=False))
        return

    prompt = sys.stdin.buffer.read().decode("utf-8") if getattr(args, "stdin", False) else getattr(args, "text", "")
    if getattr(args, "bytes", None) is not None:
        prompt = bytes(args.bytes).decode("utf-8")
    if not prompt:
        raise ValueError('Podaj --tensor "[id, ...]" lub tekst wejściowy UTF-8 dla programu aim.gguf.')
    input_ids = encode_gguf_prompt(meta, prompt)
    _, gen_ids = run_gguf_forward(gguf_path, cfg, tensors, input_ids, max_new_tokens=16)
    text_out = decode_gguf_tokens(meta, gen_ids)
    if args.json:
        print(
            _json(
                {
                    "ok": True,
                    "input_tokens": input_ids,
                    "generated_tokens": gen_ids,
                    "text": text_out,
                }
            ),
            end="",
        )
    else:
        print(text_out)


def command(args):
    action = args.command
    limits = from_args(args)
    try:
        if getattr(args, "require_branches", False) and not args.against:
            raise ValueError("--require-branches działa tylko dla programu net z --against MODEL.onnx.")
        if getattr(args, "dim", None) and action == "verify" and not args.against:
            raise ValueError("--dim w verify działa tylko dla programu net z --against MODEL.onnx.")
        if action in ("build", "check", "verify"):
            if any(getattr(args, key, None) for key in
                   ("target", "precision", "layout", "optimize", "stream", "rows_json",
                    "stdin", "text")) or any(getattr(args, key, None) is not None
                                              for key in ("jobs", "bytes", "deadline", "rows", "shared")):
                raise ValueError("Podana opcja nie dotyczy programu net.")
        if action == "verify" and not args.against:
            raise ValueError("Weryfikacja net wymaga --against MODEL.onnx.")
        if action == "convert":
            if getattr(args, "multi", False):
                return _multi(args)
            if getattr(args, "lower_op", None):
                raise ValueError("--lower-op wymaga --multi.")
        if action in ("convert", "verify"):
            return _verify(args, limits)
        snapshot = None
        if action in ("check", "inspect", "build"):
            path = args.model if action == "inspect" else args.source
            if path.suffix.lower() == ".aim":
                from .multi import is_multi
                target = path.resolve(strict=True)
                raw = read_limited(target)
                source = raw.decode("utf-8-sig")
                if is_multi(source):
                    return _multi(args, target, source)
                snapshot = target, raw
                del source
        if action == "run":
            if args.device != "cpu" or args.live or args.trace or args.rows_json or any(
                    getattr(args, key) is not None for key in
                    ("units", "shared", "deadline", "resume", "save_state", "chunk_size")):
                raise ValueError("--tensor wymaga CPU i pojedynczego wejścia bez opcji strumienia.")
            if _is_gguf_artifact(args.model):
                _run_gguf(args)
            else:
                _run(args, limits)
        elif action == "inspect":
            _inspect(args, snapshot, limits)
        elif action == "build":
            _build(args.source, snapshot, limits)
        elif action == "check":
            net, files, _ = _source(args.source, snapshot, limits)
            model = build_net(net, files, limits, consume=True)
            count, data = sum(1 for _ in flat_nodes(model.graph)), model.SerializeToString()
            del model
            make_session(data)
            print(f"OK: net {net.name}, operacje: {count}, "
                  f"fragmenty graph: {len(net.graphs)}, funkcje fn: {len(net.functions)}.")
        return 0
    except (OSError, ValueError, KeyError, OverflowError, RecursionError, MemoryError) as exc:
        message = "Brak pamięci do przetworzenia sieci lub danych." if isinstance(exc, MemoryError) else str(exc)
        if getattr(args, "json", False):
            print(_json({"ok": False, "error": message}), end="")
        else:
            print(f"aim: {_terminal(message)}", file=sys.stderr)
        return 2 if action in ("convert", "verify") else 1
