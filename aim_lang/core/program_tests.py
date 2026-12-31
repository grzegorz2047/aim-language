"""Testy funkcji i przypadki wejście → wynik dla obu reprezentacji programu AIM."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from unicodedata import normalize

import numpy as np

from aim_lang.frames.program import FrameProgram, frame_source, ort_session, plan_source


def _parse_case(raw, number, layout=None):
    try:
        text = raw.decode("utf-8-sig" if number == 1 else "utf-8").lstrip()
    except UnicodeDecodeError as error:
        raise ValueError("Oczekiwano wiersza w UTF-8.") from error
    if text.startswith(('"', "{")):
        # Przecinek rozdziela pola dopiero po zamknięciu całego obiektu lub napisu.
        from aim_lang.records.schema import decoder
        if text.startswith("{") and layout is None:
            raise ValueError("Obiekt JSON wymaga programu record z nazwanymi polami.")
        try:
            value, end = decoder().raw_decode(text)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ValueError("Niepoprawne wejście JSON w UTF-8.") from error
        tail = text[end:].lstrip()
        if not tail.startswith(","):
            raise ValueError("Wymagany przecinek po wejściu JSON.")
        if isinstance(value, dict):
            data = layout.encode(value)
        else:
            try:
                data = value.encode("utf-8")
            except UnicodeEncodeError as error:
                raise ValueError("Wejście musi być poprawnym napisem JSON w UTF-8.") from error
        label = text[:end]
        right = tail[1:]
    else:
        left, separator, right = text.partition(",")
        if not separator:
            raise ValueError("Wymagany przecinek po liście bajtów.")
        fields = left.split()
        if any(not s.isascii() or not s.isdecimal() or len(s) > 3 or int(s) > 255 for s in fields):
            raise ValueError("Podaj napis JSON albo bajty 0…255 oddzielone spacjami.")
        data = bytes(map(int, fields))
        label = list(data)
    return data, _expected(right.strip()), label


def _case(raw, number):
    data, expected, _ = _parse_case(raw, number)
    return data, expected


def _expected(right):
    if right in ("!-1", "!1", "!2", "!3", "!4", "!5", "!6"):
        return int(right[1:])
    if right.startswith("["):
        from aim_lang.records.schema import decode
        values = decode(right)
        if not isinstance(values, list) or not all(type(v) is int and 0 <= v <= 255 for v in values):
            raise ValueError("Oczekiwano tablicy bajtów 0…255.")
        return bytes(values)
    # Pole wyniku zachowuje składnię napisu JSON, w tym przecinki i sekwencje \n.
    if right.startswith('"'):
        try:
            return json.loads(right).encode("utf-8")
        except ValueError:
            pass
    raise ValueError('Podaj napis JSON, tablicę bajtów, status !1…!6 albo !-1.')


def _describe(value):
    if isinstance(value, int):
        return f"!{value}"
    try:
        return json.dumps(value.decode("utf-8"), ensure_ascii=False)
    except UnicodeDecodeError:
        return f"bajty {list(value)}"


def _text_difference(expected, actual):
    """Wskaż niewidoczną różnicę w tekście, licząc punkty kodowe od jednego."""
    if not isinstance(expected, bytes) or not isinstance(actual, bytes):
        return ""
    try:
        left, right = expected.decode("utf-8"), actual.decode("utf-8")
    except UnicodeDecodeError:
        return ""

    def describe(char):
        return f"U+{ord(char):04X}" if char else "koniec tekstu"

    for i in range(max(len(left), len(right))):
        a, b = left[i:i+1], right[i:i+1]
        if a != b:
            return f" (pozycja {i+1}, oczekiwano {describe(a)}, otrzymano {describe(b)})"
    return ""


def _frame_runner(program):
    def run(data):
        batch = np.frombuffer(data, np.uint8).reshape(1, program.width)
        output, length, status = program.run(batch)
        return int(status[0]) if status[0] else output[0, :length[0]].tobytes()

    return run


def _prepare(path, *, warnings=None):
    if path.suffix.lower() != ".aim":
        raise ValueError("Podaj plik źródłowy z rozszerzeniem .aim.")
    if plan_source(path):
        raise ValueError("aim test nie obsługuje programów plan.")
    source = path.read_text(encoding="utf-8-sig")
    from aim_lang.records.extensions import Artifact, compile_pair, FORMATS, source_kind
    if source_kind(source):
        first, second = [Artifact(raw, ext) for raw, ext in zip(compile_pair(source, path.parent), FORMATS)]
        if first.kind in ("record", "decide"):
            from aim_lang.records.values import record_layout
            a, b = record_layout(first.meta), record_layout(second.meta)
            if (first.kind != second.kind or a.width != b.width or a.layout != b.layout
                    or a.fields != b.fields or a.domains != b.domains or a.measures != b.measures):
                raise ValueError("Różne opisy pól w modelach SafeTensors i ONNX.")
            return first.width, first.test, second.test, a
        return first.width, first.test, second.test
    if frame_source(path):
        from aim_lang.frames.compiler import compile_frames

        safe, graph = compile_frames(source, path.parent, warnings=warnings)
        first = FrameProgram(safe, ".safetensors")
        second = FrameProgram(graph, ".onnx")
        return first.width, _frame_runner(first), _frame_runner(second)

    from .compiler import Program
    program = Program(source, path.parent)
    runners = _sequential(program)
    if warnings is not None:
        warnings.extend(program.warnings)
    return runners


def _sequential(program):
    from .compiler import compile_program
    from .runtime import ProgramStatus, prepare_cell, run_chunk, steps_per_token
    from safetensors.numpy import load
    from .sparse import output_pair

    weights = compile_program(program, layout="sparse")
    safe, graph = output_pair(weights, "sparse")
    tensors = load(safe)
    cell = prepare_cell(tensors)
    budget = steps_per_token(tensors)
    checked = "steps_per_token" in tensors
    session = ort_session(graph)
    names = ["output"]
    if any(port.name == "status" for port in session.get_outputs()):
        names.append("status")

    def run_safe(data):
        try:
            # Zawsze od stanu początkowego, również przy programach uczących się.
            return run_chunk(cell, cell[0], data, True, budget, checked)[0]
        except ProgramStatus as error:
            return int(error.status)

    def run_onnx(data):
        result = session.run(names, {"input": np.frombuffer(data, np.uint8)})
        if len(result) == 2 and result[1].item():
            return int(result[1].item())
        return result[0].tobytes()

    return None, run_safe, run_onnx


def _compare(safe, onnx, data, expected, label, *, scalar=False):
    def describe(value):
        if scalar and isinstance(value, bytes):
            return value.decode("ascii")
        return _describe(value)

    mismatches = []
    for name, run in (("SafeTensors", safe), ("ONNX", onnx)):
        try:
            actual = run(data)
            if scalar and isinstance(actual, bytes):
                # Wynik liczbowy i logiczny nie zawiera NUL. Funkcja mogła
                # wcześniej wypisać dowolne bajty, w tym własne zera.
                _, marker, actual = actual.rpartition(b"\0")
                if not marker:
                    raise ValueError("Brak wartości funkcji.")
            if actual != expected:
                detail = "" if scalar else _text_difference(expected, actual)
                mismatches.append(f"{name} otrzymano {describe(actual)}{detail}")
        except Exception as error:
            # Awaria jednego wykonawcy nie może ukryć wyniku drugiego.
            mismatches.append(f"Błąd wykonania {name}: {error}")
    if mismatches:
        raise ValueError(f"{label}. Oczekiwano {describe(expected)}, " + ", ".join(mismatches) + ".")


def _csv_results(source_path, csv_path, *, warnings=None):
    width, safe, onnx, *layout = _prepare(Path(source_path), warnings=warnings)
    count = 0
    with Path(csv_path).open("rb") as cases:
        for count, raw in enumerate(cases, 1):
            try:
                data, expected, label = _parse_case(raw, count, *layout)
                if width is not None and len(data) != width:
                    raise ValueError(f"Ramka wymaga {width} bajtów, otrzymano {len(data)}.")
                _compare(safe, onnx, data, expected, f"Wejście {label}")
            except ValueError as error:
                yield f"{csv_path}, wiersz {count}: {error}"
            else:
                yield None
    if not count:
        raise ValueError(f"{csv_path}, wiersz 1: brak przypadków testowych.")


def test_program(source_path, csv_path):
    """Interfejs 17.1 zatrzymuje się przy pierwszym błędzie w pliku CSV."""
    for count, error in enumerate(_csv_results(source_path, csv_path), 1):
        if error:
            raise ValueError(error)
    return count


def run_program(source_path, csv_path, *, warnings=None):
    """Zwróć liczbę zgodnych przypadków, liczbę wszystkich i listę błędów CSV."""
    total = passed = 0
    errors = []
    try:
        for error in _csv_results(source_path, csv_path, warnings=warnings):
            total += 1
            if error:
                errors.append(error)
            else:
                passed += 1
    except (ValueError, OSError) as exc:
        errors.append(f"{source_path}: {exc}")
    return passed, total, errors


@dataclass(frozen=True)
class _Status:
    code: int


def _literal(cursor):
    """Literał bez konwersji bool na int ani tekstu na nazwę kolumny."""
    if cursor.accept("!"):
        raw = ("-" if cursor.accept("-") else "") + cursor.token
        if raw not in ("-1", "1", "2", "3", "4", "5"):
            cursor.error("Użyj statusu programu sekwencyjnego !1…!5 albo !-1.")
        value = _Status(int(raw))
    elif cursor.token.startswith('"'):
        try:
            value = json.loads(cursor.token)
            value.encode("utf-8")
        except ValueError:
            cursor.error("Niepoprawny tekst w teście.")
    elif cursor.token in ("true", "false"):
        value = cursor.token == "true"
    else:
        sign = -1 if cursor.accept("-") else 1
        raw = cursor.token
        if not raw.isascii() or not raw.isdecimal() or len(raw) > 20:
            cursor.error("Podaj liczbę całkowitą, tekst w cudzysłowach lub true albo false.")
        value = sign * int(raw)
    cursor.advance()
    return value


@dataclass(frozen=True)
class _Column:
    name: str


@dataclass(frozen=True)
class _Call:
    name: str
    args: tuple


def _argument(cursor, unused, *, allow_call=True, depth=0):
    if cursor.token in ("true", "false") or not cursor.token.isidentifier():
        return _literal(cursor)
    name = cursor.identifier()
    if not cursor.accept("("):
        unused.discard(name)
        return _Column(name)
    if not allow_call:
        cursor.error("Po prawej stronie == podaj literał lub kolumnę z oczekiwanym wynikiem.")
    if depth >= 64:
        cursor.error("Przekroczono 64 poziomy zagnieżdżenia wywołań.")
    args = []
    if cursor.token != ")":
        while True:
            args.append(_argument(cursor, unused, depth=depth + 1))
            if not cursor.accept(","):
                break
    cursor.expect(")")
    return _Call(name, tuple(args))


def _table(cursor):
    """Każdy wiersz dostarcza osobny komplet argumentów dla całego bloku."""
    columns = []
    cursor.expect("(")
    while True:
        name = cursor.identifier()
        if name in columns:
            cursor.error(f"Powtórzona kolumna {name!r}.")
        columns.append(name)
        if not cursor.accept(","):
            break
        if len(columns) == 1 and cursor.token == ")":
            break
    cursor.expect(")")
    cursor.expect("in")
    cursor.expect("[")
    rows = []
    while cursor.token != "]":
        pos = cursor.pos
        if len(columns) == 1 and cursor.token != "(":
            values = [_literal(cursor)]
        else:
            cursor.expect("(")
            values = [_literal(cursor)]
            while cursor.accept(","):
                if len(columns) == len(values) == 1 and cursor.token == ")":
                    break
                values.append(_literal(cursor))
            cursor.expect(")")
        if len(values) != len(columns):
            cursor.error(f"Wiersz {len(rows)+1} zawiera {len(values)} wartości. "
                         f"Liczba kolumn wynosi {len(columns)}.", pos)
        rows.append((pos, dict(zip(columns, values, strict=True))))
        if not cursor.accept(","):
            break
    if not rows:
        cursor.error("Tabela wymaga co najmniej jednego wiersza.")
    cursor.expect("]")
    return set(columns), rows


def _block(cursor):
    unused, rows = _table(cursor) if cursor.token == "(" else (set(), [(None, {})])
    cursor.expect("{")
    checks = []
    while cursor.token != "}":
        pos = cursor.pos
        cursor.expect("assert")
        call = _argument(cursor, unused)
        if not isinstance(call, _Call):
            cursor.error("Po assert wywołaj funkcję.", pos)
        cursor.expect("==")
        expected = _argument(cursor, unused, allow_call=False)
        cursor.accept(";")
        checks.append((pos, call, expected))
    if not checks:
        cursor.error("Test wymaga co najmniej jednej asercji.")
    if unused:
        cursor.error("Nieużywane kolumny: " + ", ".join(sorted(unused)) + ".")
    cursor.expect("}")
    cursor.accept(";")
    return rows, checks


def _value(arg, row, kind, *, expected=False):
    if isinstance(arg, _Column):
        if arg.name not in row:
            raise ValueError(f"Nieznana kolumna {arg.name!r}.")
        arg = row[arg.name]
    if isinstance(arg, _Status):
        if not expected:
            raise ValueError("Status błędu może być wyłącznie oczekiwanym wynikiem.")
        return arg
    if kind == "text":
        if not isinstance(arg, str):
            raise ValueError("Oczekiwano tekstu w cudzysłowach.")
    elif kind == "bool":
        if type(arg) is not bool:
            raise ValueError("Oczekiwano true lub false.")
    elif isinstance(kind, tuple):
        if type(arg) is not int:
            raise ValueError("Oczekiwano liczby całkowitej.")
        if not kind[0] <= arg <= kind[1]:
            raise ValueError(f"Liczba {arg} poza zakresem {kind[0]}…{kind[1]}.")
    else:
        raise ValueError("Argumenty tablicowe wymagają testu całego programu.")
    return arg


def _bind(functions, call, row, expected):
    """Każdy tekst, także w zagnieżdżeniu, raz staje się wejściem modelu."""
    parts, texts = [], []

    def render(expr):
        fn = functions.get(expr.name)
        if fn is None or fn.result is None:
            raise ValueError(f"Zaimportuj funkcję {expr.name!r} zwracającą wartość.")
        if len(fn.params) != len(expr.args):
            raise ValueError(f"Funkcja {expr.name!r} wymaga {len(fn.params)} argumentów, "
                             f"podano {len(expr.args)}.")
        parts.append(expr.name + "(")
        for i, ((_, kind), arg) in enumerate(zip(fn.params, expr.args, strict=True)):
            if i:
                parts.append(", ")
            if isinstance(arg, _Call):
                # Typ i pełny zakres wyniku wewnętrznego wywołania sprawdzi kompilator.
                render(arg)
            else:
                value = _value(arg, row, kind)
                if kind == "text":
                    texts.append((len(parts), value.encode("utf-8")))
                parts.append(json.dumps(value, ensure_ascii=False))
        parts.append(")")
        return fn.result

    kind = render(call)
    label = "".join(parts)
    value = _value(expected, row, kind, expected=True)
    if kind == "text":
        # Kompilator gwarantuje brak print w funkcjach zwracających tekst.
        prefix, suffix = "print ", ""
    else:
        prefix, suffix = "let result = ", '\nprint "\\u0000"\n'
        suffix += ('if result { print "true" } else { print "false" }'
                   if kind == "bool" else "print result")
    if isinstance(value, _Status):
        result = value.code
    elif kind == "text":
        result = value.encode("utf-8")
    else:
        result = json.dumps(value).encode("ascii")
    if not texts:
        yield prefix + label + suffix, b"", result, label, kind != "text", ""
    for i, (offset, data) in enumerate(texts, 1):
        # Podmieniamy wyłącznie jeden token. Dwa identyczne napisy to nadal
        # różne argumenty, a cudzysłów w treści nie może zakończyć literału.
        original = parts[offset]
        parts[offset] = "input"
        script = prefix + "".join(parts) + suffix
        parts[offset] = original
        position = f" {i}/{len(texts)}" if len(texts) > 1 else ""
        detail = f"argument tekstowy{position} jako input. "
        yield script, data, result, label, kind != "text", detail


def _check_assertion(variants, compile_case):
    failures = []
    for script, data, result, label, scalar, detail in variants:
        try:
            _, safe, onnx = compile_case(script)
            _compare(safe, onnx, data, result, label, scalar=scalar)
        except (ValueError, OSError) as exc:
            failures.append(detail + str(exc))
    if failures:
        raise ValueError(" | ".join(failures))


def run_units(source_path, match=None, *, warnings=None):
    """Zwróć liczbę zgodnych asercji, liczbę wszystkich oraz diagnostykę z pozycjami."""
    from .compiler import Program
    from .syntax import TOKEN, Tokens, source_message

    path = Path(source_path)
    if path.suffix.lower() != ".aim":
        return 0, 0, [f"{path}: Podaj plik z testami z rozszerzeniem .aim."]
    passed = total = 0
    errors = []
    try:
        source = path.read_text(encoding="utf-8-sig")
        cursor = Tokens(source, ((m.group(), m.start()) for m in TOKEN.finditer(source)
                                 if not m.group().isspace() and not m.group().startswith("#")))
        while cursor.accept("import"):
            cursor.path()
            cursor.accept(";")
        imports = source[:cursor.pos]
        library = Program(imports, path.parent)
        if library.training:
            cursor.error("W testach jednostkowych użyj modułu bez treningu.")

        # Utrzymuj tylko kilka sesji ONNX, także w dużych tabelach liczb.
        @lru_cache(maxsize=8)
        def compile_case(script):
            program = Program(imports + "\n" + script, path.parent, assertion=True)
            runners = _sequential(program)
            if warnings is not None:
                for warning in program.warnings:
                    if warning not in warnings:
                        warnings.append(warning)
            return runners

        names = set()
        query = normalize("NFC", match or "").casefold()
        if not cursor.token:
            cursor.error('Brak testów. Dodaj blok test "nazwa" { assert ... }.')
        while cursor.token:
            title = None
            try:
                if not cursor.accept("test"):
                    cursor.error('Oczekiwano test "nazwa" { assert ... }. Dla programu podaj też TESTY.csv.')
                pos = cursor.pos
                title = _literal(cursor)
                if not isinstance(title, str) or not title.strip():
                    cursor.error("Podaj niepustą nazwę testu w cudzysłowach.", pos)
                key = normalize("NFC", title)
                if key in names:
                    cursor.error("Powtórzona nazwa testu.", pos)
                names.add(key)
                rows, checks = _block(cursor)
            except ValueError as exc:
                detail = f"  Test {title!r}." if isinstance(title, str) else ""
                errors.append(f"{path}:{exc}{detail}")
                # Po błędzie składni nie wykonuj fragmentu testu. Odzyskaj
                # następny blok przez nagłówek test "…", nigdy przez sam nawias.
                while cursor.token and not (cursor.token == "test" and cursor.peek().startswith('"')):
                    cursor.advance()
                continue
            if query not in key.casefold():
                continue
            for index, (row_pos, row) in enumerate(rows, 1):
                for pos, call, expected in checks:
                    total += 1
                    try:
                        _check_assertion(_bind(library.functions, call, row, expected), compile_case)
                    except (ValueError, OSError) as exc:
                        detail = f"Test {title!r}"
                        if row_pos is not None:
                            line = source.count("\n", 0, row_pos) + 1
                            detail += f", wiersz {index} danych (linia {line})"
                        errors.append(f"{path}:" + source_message(source, pos, f"{detail}. {exc}"))
                    else:
                        passed += 1
    except (ValueError, OSError) as exc:
        errors.append(f"{path}:{exc}")
    return passed, total, errors


def test_units(source_path):
    """Zgodny z 17.1 interfejs zwracający liczbę zgodnych asercji albo ValueError."""
    passed, total, errors = run_units(source_path)
    if errors:
        raise ValueError("\n".join([*errors, f"{passed}/{total} zgodne"]))
    return passed
