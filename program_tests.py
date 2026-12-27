"""Przypadki wejście → wynik lub status dla obu reprezentacji programu AIM."""
import json
from pathlib import Path

import numpy as np

from frame_io import FrameProgram, frame_source, ort_session, plan_source


def _case(raw, number):
    try:
        text = raw.decode("utf-8-sig" if number == 1 else "utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("Oczekiwano wiersza w UTF-8.") from error
    left, separator, right = text.partition(",")
    if not separator:
        raise ValueError("Wymagany przecinek po liście bajtów.")
    fields = left.split()
    if any(not s.isascii() or not s.isdecimal() or len(s) > 3 or int(s) > 255 for s in fields):
        raise ValueError("Podaj bajty 0…255 oddzielone spacjami.")
    data = bytes(map(int, fields))
    right = right.strip()
    if right in ("!-1", "!1", "!2", "!3", "!4", "!5", "!6"):
        return data, int(right[1:])
    if right.startswith("["):
        values = json.loads(right)
        if not isinstance(values, list) or not all(type(v) is int and 0 <= v <= 255 for v in values):
            raise ValueError("Oczekiwano tablicy bajtów 0…255.")
        return data, bytes(values)
    # Pole wyniku zachowuje składnię napisu JSON, w tym przecinki i sekwencje \n.
    if right.startswith('"'):
        try:
            return data, json.loads(right).encode("utf-8")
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

    from compiler import Program, compile_program
    from runtime import ProgramStatus, prepare_cell, run_chunk, steps_per_token
    from safetensors.numpy import load
    from sparse import output_pair

    weights = compile_program(Program(source, path.parent), layout="sparse")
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


def test_program(source_path, csv_path):
    """Skompiluj raz w pamięci, sprawdź każdy wiersz i zwróć liczbę zgodnych przypadków."""
    width, safe, onnx = _prepare(Path(source_path))
    count = 0
    with Path(csv_path).open("rb") as cases:
        for count, raw in enumerate(cases, 1):
            try:
                data, expected = _case(raw, count)
                if width is not None and len(data) != width:
                    raise ValueError(f"Ramka wymaga {width} bajtów, otrzymano {len(data)}.")
                mismatches = []
                for name, run in (("SafeTensors", safe), ("ONNX", onnx)):
                    try:
                        actual = run(data)
                    except Exception as error:
                        raise ValueError(f"Błąd wykonania {name}: {error}") from error
                    if actual != expected:
                        mismatches.append(f"{name} otrzymano {_describe(actual)}")
                if mismatches:
                    raise ValueError(f"Wejście {list(data)}. Oczekiwano {_describe(expected)}, " + ", ".join(mismatches) + ".")
            except ValueError as error:
                raise ValueError(f"{csv_path}, wiersz {count}: {error}") from error
    if not count:
        raise ValueError(f"{csv_path}, wiersz 1: brak przypadków testowych.")
    return count
