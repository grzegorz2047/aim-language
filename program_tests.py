"""Przypadki wejście → wynik lub status dla obu reprezentacji programu AIM."""
import json
from pathlib import Path

import numpy as np

from frame_io import FrameProgram, frame_source, ort_session, plan_source


def _parse_case(raw, number):
    try:
        text = raw.decode("utf-8-sig" if number == 1 else "utf-8").lstrip()
    except UnicodeDecodeError as error:
        raise ValueError("Oczekiwano wiersza w UTF-8.") from error
    is_text = text.startswith('"')
    if is_text:
        # Dopiero po zamknięciu napisu przecinek rozdziela pola.
        try:
            value, end = json.JSONDecoder().raw_decode(text)
            data = value.encode("utf-8")
        except ValueError as error:
            raise ValueError("Wejście musi być poprawnym napisem JSON w UTF-8.") from error
        tail = text[end:].lstrip()
        if not tail.startswith(","):
            raise ValueError("Wymagany przecinek po napisie JSON.")
        right = tail[1:]
    else:
        left, separator, right = text.partition(",")
        if not separator:
            raise ValueError("Wymagany przecinek po liście bajtów.")
        fields = left.split()
        if any(not s.isascii() or not s.isdecimal() or len(s) > 3 or int(s) > 255 for s in fields):
            raise ValueError("Podaj napis JSON albo bajty 0…255 oddzielone spacjami.")
        data = bytes(map(int, fields))
    return data, _expected(right.strip()), is_text


def _case(raw, number):
    data, expected, _ = _parse_case(raw, number)
    return data, expected


def _expected(right):
    if right in ("!-1", "!1", "!2", "!3", "!4", "!5", "!6"):
        return int(right[1:])
    if right.startswith("["):
        values = json.loads(right)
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


def _frame_runner(program):
    def run(data):
        batch = np.frombuffer(data, np.uint8).reshape(1, program.width)
        output, length, status = program.run(batch)
        return int(status[0]) if status[0] else output[0, :length[0]].tobytes()

    return run


def _prepare(path):
    if path.suffix.lower() != ".aim":
        raise ValueError("Podaj plik źródłowy z rozszerzeniem .aim.")
    if plan_source(path):
        raise ValueError("aim test nie obsługuje programów plan.")
    source = path.read_text(encoding="utf-8-sig")
    from aim_extensions import Artifact, compile_pair, FORMATS, source_kind
    if source_kind(source):
        first, second = [Artifact(raw, ext) for raw, ext in zip(compile_pair(source, path.parent), FORMATS)]
        return first.width, first.test, second.test
    if frame_source(path):
        from frame_compiler import compile_frames

        safe, graph = compile_frames(source, path.parent)
        first = FrameProgram(safe, ".safetensors")
        second = FrameProgram(graph, ".onnx")
        return first.width, _frame_runner(first), _frame_runner(second)

    from compiler import Program
    return _sequential(Program(source, path.parent))


def _sequential(program):
    from compiler import compile_program
    from runtime import ProgramStatus, prepare_cell, run_chunk, steps_per_token
    from safetensors.numpy import load
    from sparse import output_pair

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
        except Exception as error:
            raise ValueError(f"Błąd wykonania {name}: {error}") from error
        if scalar and isinstance(actual, bytes):
            # Wynik liczbowy i logiczny nie zawiera NUL. Funkcja mogła
            # wcześniej wypisać dowolne bajty, w tym własne zera.
            _, marker, actual = actual.rpartition(b"\0")
            if not marker:
                raise ValueError(f"{name} nie zwrócił wartości funkcji.")
        if actual != expected:
            mismatches.append(f"{name} otrzymano {describe(actual)}")
    if mismatches:
        raise ValueError(f"{label}. Oczekiwano {describe(expected)}, " + ", ".join(mismatches) + ".")


def test_program(source_path, csv_path):
    """Skompiluj raz w pamięci, sprawdź każdy wiersz i zwróć liczbę zgodnych przypadków."""
    width, safe, onnx = _prepare(Path(source_path))
    count = 0
    with Path(csv_path).open("rb") as cases:
        for count, raw in enumerate(cases, 1):
            try:
                data, expected, is_text = _parse_case(raw, count)
                if width is not None and len(data) != width:
                    raise ValueError(f"Ramka wymaga {width} bajtów, otrzymano {len(data)}.")
                label = _describe(data) if is_text else list(data)
                _compare(safe, onnx, data, expected, f"Wejście {label}")
            except ValueError as error:
                raise ValueError(f"{csv_path}, wiersz {count}: {error}") from error
    if not count:
        raise ValueError(f"{csv_path}, wiersz 1: brak przypadków testowych.")
    return count


def _literal(cursor, kind):
    """Przyjmuj wyłącznie literały typu zadeklarowanego przez badaną funkcję."""
    if kind == "text":
        if not cursor.token.startswith('"'):
            cursor.error('Podaj tekst w cudzysłowach, np. "A 1 2".')
        try:
            value = json.loads(cursor.token).encode("utf-8")
        except ValueError:
            cursor.error("Niepoprawny tekst w teście.")
    elif kind == "bool":
        if cursor.token not in ("true", "false"):
            cursor.error("Podaj true lub false.")
        value = cursor.token.encode("ascii")
    elif isinstance(kind, tuple):
        sign = -1 if cursor.accept("-") else 1
        raw = cursor.token
        if not raw.isascii() or not raw.isdecimal() or len(raw) > 20:
            cursor.error("Podaj liczbę całkowitą.")
        number = sign * int(raw)
        if not kind[0] <= number <= kind[1]:
            cursor.error(f"Liczba {number} poza zakresem {kind[0]}…{kind[1]}.")
        value = str(number).encode("ascii")
    else:
        cursor.error("W teście jednostkowym użyj parametrów liczbowych lub logicznych.")
    cursor.advance()
    return value


def _test_units(path):
    """Sprawdź nazwane testy funkcji. Testy są oddzielone od źródła modelu."""
    from compiler import Program
    from syntax import TOKEN, Tokens

    if path.suffix.lower() != ".aim":
        raise ValueError("Podaj plik z testami z rozszerzeniem .aim.")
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
    names = set()
    streams = {}
    while cursor.token:
        pos = cursor.pos
        if not cursor.accept("test"):
            cursor.error('Oczekiwano test "nazwa" { assert ... }. Dla programu podaj też TESTY.csv.')
        title = _literal(cursor, "text").decode("utf-8")
        if not title.strip() or title in names:
            cursor.error("Podaj niepustą i unikalną nazwę testu.", pos)
        names.add(title)
        try:
            cursor.expect("{")
            cursor.expect("assert")
            name = cursor.identifier()
            fn = library.functions.get(name)
            if fn is None or fn.result is None:
                cursor.error(f"Zaimportuj funkcję {name!r} zwracającą wartość.")
            cursor.expect("(")
            args = []
            for i, (_, kind) in enumerate(fn.params):
                if i:
                    cursor.expect(",")
                args.append(_literal(cursor, kind))
            cursor.expect(")")
            cursor.expect("==")
            expected = _literal(cursor, fn.result)
            cursor.accept(";")
            cursor.expect("}")
            cursor.accept(";")

            # Filtr dostaje prawdziwy strumień. Stałe argumenty skalarne
            # wstawiamy po sprawdzeniu typu i kanonizacji ich zapisu.
            if fn.result == "text":
                data, = args
                call = f"{name}({_describe(data)})"
                if name not in streams:
                    streams[name] = _sequential(Program(imports + f"\nprint {name}(input)", path.parent))
                _, safe, onnx = streams[name]
            else:
                data = b""
                call = name + "(" + ", ".join(a.decode("ascii") for a in args) + ")"
                expr = f'let result = {call}\nprint "\\u0000"\n'
                expr += ('if result { print "true" } else { print "false" }'
                         if fn.result == "bool" else "print result")
                _, safe, onnx = _sequential(Program(imports + "\n" + expr, path.parent))
            _compare(safe, onnx, data, expected, call, scalar=fn.result != "text")
        except ValueError as error:
            cursor.error(f"Test {title!r}. {error}", pos)
    if not names:
        cursor.error('Brak testów. Dodaj blok test "nazwa" { assert ... }.')
    return len(names)

def test_units(source_path):
    try:
        return _test_units(Path(source_path))
    except ValueError as error:
        raise ValueError(f"{source_path}:{error}") from error
