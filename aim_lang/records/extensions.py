"""CLI and application API for self-contained, typed AIM programs."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from aim_lang.frames.program import FrameProgram, kind, metadata, ort_session
from aim_lang.core.syntax import TOKEN


SOURCES = ("record", "recognize", "generate", "raster", "pipeline", "batch")
KINDS = (*SOURCES, "decide")
FORMATS = (".safetensors", ".onnx")


def source_kind(source):
    significant = (m.group() for m in TOKEN.finditer(source)
                   if not m.group().isspace() and not m.group().startswith("#"))
    first = next(significant, "")
    if first == "import":
        path = next(significant, "")
        token = next(significant, "")
        if path == '"std:text"' and token == "record":
            raise ValueError('Moduł std:text wymaga programu sekwencyjnego. Usuń ten import przed record.')
        if path.startswith('"model:') or (token == "as" and next(significant, "").isidentifier()):
            return "record"
    if first in SOURCES and next(significant, "").isidentifier():
        return first
    return None


def compile_pair(source, root=".", *, targets=()):
    language = source_kind(source)
    if language == "batch":
        from .batch import compile_batch
        return compile_batch(source, root, targets=targets)
    if language == "pipeline":
        from .pipeline import compile_pipeline
        return compile_pipeline(source, root, targets=targets)
    if language == "raster":
        from .raster import compile_raster
        return compile_raster(source)
    if language == "generate":
        from aim_lang.generation.program import compile_generation, generation_dependencies
        if targets:
            deps = generation_dependencies(source, root)
        compiler = compile_generation
    elif language == "record":
        from .resolve import has_unknowns, compile_resolve
        if has_unknowns(source):
            return compile_resolve(source, root, targets=targets)
        from .source import compile_record, Record
        if targets:
            deps = Record(source, root, check_only=True).dependencies
        compiler = compile_record
    elif language == "recognize":
        from aim_lang.recognition.program import compile_recognition, recognition_dependencies
        if targets:
            deps = recognition_dependencies(source, root)
        compiler = compile_recognition
    else:
        raise ValueError("Nieznany typ źródła.")
    if targets:
        for path in deps:
            if any(path.resolve() == dest.resolve() or
                   (dest.exists() and path.exists() and dest.samefile(path)) for dest in targets):
                raise ValueError(f"Wynik zastąpiłby zależność programu {path}.")
    return compiler(source, root)


class Artifact:
    """Load once. Raw run() returns all ports in model order, including diagnostics."""

    def __init__(self, raw, suffix):
        from safetensors import SafetensorError
        self.meta = metadata(raw, suffix)
        self.kind = self.meta["aim.kind"]
        self.spec = dict(kind=self.kind, file_bytes=len(raw), format_version=self.meta["aim.format"])
        self.limit = 1
        self.single = False
        try:
            self._open(raw, suffix)
        except (SafetensorError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ValueError("Uszkodzony opis programu AIM.") from exc
        if not (type(self.width) is int and 0 <= self.width <= 65536
                and type(self.limit) is int and 1 <= self.limit <= 65536):
            raise ValueError("Nieprawidłowe wymiary programu.")
        self.spec.update(input_bytes=self.width, max_batch=self.limit)

    @classmethod
    def open(cls, path):
        path = Path(path)
        return cls(path.read_bytes(), path.suffix.lower())

    def _open(self, raw, suffix):
        if self.kind == "batch":
            from .batch import Batch
            batch = Batch(raw, suffix)
            self.width, self.limit, self.run = batch.width, batch.limit, batch.run
            self.spec.update(batch.spec)
            return
        if self.kind in ("record", "decide"):
            self.spec["fields"] = json.loads(self.meta["aim.layout"])
            if "aim.measures" in self.meta:
                self.spec["measures"] = json.loads(self.meta["aim.measures"])
        if self.kind == "record":
            program = FrameProgram(raw, suffix)
            if "measures" in self.spec:
                self.spec["minimum_reader"] = "18.1" if any(
                    self.spec["fields"][n]["shape"] for n in self.spec["measures"]) else "18.0"
            if "aim.teacher" in self.meta:
                self.spec["teacher"] = self.meta["aim.teacher"]
            if "aim.action" in self.meta:
                self.spec["action"] = json.loads(self.meta["aim.action"])
            self.run = program.run
            self.width, self.limit = program.width, program.limit
            self.spec.update(program.spec)
            return
        if self.kind == "recognize":
            from aim_lang.recognition.program import Reader, STATUS, PORTS
            reader = Reader.from_bytes(raw, suffix)
            self.spec.update(reader.spec.describe(), statuses=list(STATUS), ports=list(PORTS))
            self.width, self.limit = self.spec["width"], self.spec["max_batch"]
            self.run = reader.run
            return
        if self.kind == "raster":
            from .raster import RasterProgram
            raster = RasterProgram(raw, suffix)
            self.spec.update(raster.spec)
            self.width, self.single = raster.params, True
            self.run = lambda row: (raster.run(row),)
            return
        if self.kind == "pipeline":
            from .pipeline import prepare_pipeline, pipeline_spec
            info = pipeline_spec(self.meta)
            self.spec.update(info)
            self.width, self.single = info["width"], True
            if suffix == FORMATS[0]:
                self.run = prepare_pipeline(raw)
                return
        elif self.kind == "generate":
            from aim_lang.generation.program import prepare_generation
            self.width, self.limit = int(self.meta["aim.width"]), 1024
            self.spec.update(output=int(self.meta["aim.output"]), grammar=self.meta["aim.grammar_sha256"])
            if suffix == FORMATS[0]:
                self.run = self._checked(prepare_generation(raw))
                return
        elif self.kind == "decide":
            from .decisions import decision_spec, prepare_decision, VERDICTS
            self.spec.update(decision_spec(self.meta), verdicts=list(VERDICTS))
            if "aim.resolve" in self.meta:
                self.spec.update(domains=json.loads(self.meta["aim.resolve"]))
            self.width, self.limit = self.spec["width"], self.spec["max_batch"]
            if suffix == FORMATS[0]:
                self.run = prepare_decision(raw)
                return
        else:
            raise ValueError("Nieznany rodzaj modelu AIM.")
        session = ort_session(raw)
        shape = session.get_inputs()[0].shape
        if shape[-1] != self.width:
            raise ValueError("Opis programu nie zgadza się z wejściem grafu.")

        def execute(rows):
            # ORT 1.24.4 CPU can abort the process in TopK on an empty batch.
            # Only range proposals can have a third (resolve) output.
            if self.kind == "decide" and self.spec["source"] == "top" and len(rows) == 0:
                return np.empty((0, 3), np.int64), np.empty(0, np.int64)
            return tuple(session.run(None, {"input": rows}))

        self.run = self._checked(execute)

    def _checked(self, execute):
        """Te same warunki wejścia dla SafeTensors i ONNX."""
        def run(rows):
            if (not isinstance(rows, np.ndarray) or rows.dtype != np.uint8
                    or rows.ndim != (1 if self.single else 2) or rows.shape[-1] != self.width
                    or not self.single and len(rows) > self.limit):
                raise ValueError(f"Podaj uint8[{self.width}]." if self.single else
                                 f"Podaj uint8[B,{self.width}] i najwyżej {self.limit} wierszy.")
            return execute(rows)
        return run

    def result(self, ports, i=0):
        """Raw user bytes, application status, additional JSON fields."""
        if self.kind == "batch":
            return ports[0][i, :int(ports[1][i])].tobytes(), int(ports[2][i]), {}
        if self.kind == "raster":
            image = ports[0]
            return image.tobytes(), 0, dict(height=len(image), width=image.shape[1])
        if self.kind == "pipeline":
            out, size, code, path, report, image, failed = ports
            data = out[:int(size)].tobytes()
            return data, int(code), dict(path=int(path), report=report.tolist(),
                                         image=image.tolist(), failed=int(failed), text=data.decode("utf8", "replace"))
        if self.kind == "decide":
            from .decisions import VERDICTS
            (verdict, choice, cost), status = ports[0][i], int(ports[1][i])
            name = VERDICTS[verdict]
            ok = verdict in (1, 2)
            fields = {"verdict": name, "choice": int(choice) if ok else None,
                      "cost": int(cost) if ok else None}
            if "aim.resolve" in self.meta:
                fields["choices"] = np.flatnonzero(ports[2][i]).tolist()
            line = f"{name} {choice} {cost}\n" if ok else f"{name}\n"
            return b"" if status else line.encode(), status, fields
        output, length, status, *other = ports
        data = output[i, :int(length[i])].tobytes()
        fields = {}
        if self.kind == "generate":
            fields.update(text=data.decode("utf8"), path=int(other[0][i]))
        if self.kind == "recognize":
            from aim_lang.recognition.program import STATUS, PORTS
            fields["decision"] = STATUS[status[i]]
            for port, values in zip(PORTS[3:], other, strict=True):
                if port in ("original", "suggestion"):
                    fields[port] = values[i].tobytes().rstrip(b"\0").decode("ascii") or None
                else:
                    fields[port] = values[i].tolist()
        return data, int(status[i]), fields

    def test(self, data):
        values = np.frombuffer(data, np.uint8)
        out, status, _ = self.result(self.run(values if self.single else values[None]))
        return status or out


def _batches(program, args, data):
    path = getattr(args, "rows", None)
    if program.single:
        if path:
            raise ValueError("Podaj jeden rekord przez --bytes lub --stdin.")
        if len(data) != program.width:
            raise ValueError(f"Program wymaga {program.width} bajtów.")
        yield np.frombuffer(data, np.uint8)
        return
    step = program.width * min(1024, program.limit)
    if path:
        from aim_lang.frames.program import csv_batches
        for block in csv_batches(path, program.width):
            for start in range(0, len(block), step):
                yield np.frombuffer(block[start:start+step], np.uint8).reshape(-1, program.width)
    else:
        for start in range(0, len(data), step):
            yield np.frombuffer(data[start:start+step], np.uint8).reshape(-1, program.width)


def render(programs, args, data):
    from aim_lang.core.streaming import copy_all
    first = programs[0]
    count, failed = 0, False
    as_json = args.json or args.rows_json
    tail = 0 if first.single or getattr(args, "rows", None) else len(data) % first.width
    if tail and not as_json:
        raise ValueError(f"Podaj pełne rekordy po {first.width} bajtów.")
    data = data[:len(data)-tail]
    with tempfile.SpooledTemporaryFile(max_size=1048576) as sink:
        for rows in _batches(first, args, data):
            try:
                ports = first.run(rows)
                for other in programs[1:]:
                    compare = other.run(rows)
                    if len(compare) != len(ports) or any(
                            a.dtype != b.dtype or not np.array_equal(a, b) for a, b in zip(ports, compare)):
                        raise ValueError(f"Niezgodność portów SafeTensors i ONNX od wiersza {count}.")
            except (ValueError, KeyError):
                raise
            except Exception as exc:
                raise ValueError(f"Błąd wykonania modelu od wiersza {count}: {exc}") from exc
            for i in range(1 if first.single else len(rows)):
                result, status, fields = first.result(ports, i)
                if as_json:
                    item = dict(row=count, status=status, **fields)
                    if first.kind != "decide":
                        item["bytes"] = list(result)
                    if getattr(args, "rows", None):
                        item["line"] = count + 1
                    sink.write((json.dumps(item, ensure_ascii=False) + "\n").encode())
                elif status:
                    raise ValueError(f"Wiersz {count}, status {status}. Szczegóły przez --json.")
                else:
                    sink.write(result)
                failed |= status != 0
                count += 1
        sink.seek(0)
        copy_all(sink, sys.stdout.buffer)
        sys.stdout.buffer.flush()
    if len(programs) > 1:
        print(f"OK: SafeTensors i ONNX, zgodne rekordy: {count}.", file=sys.stderr)
    if tail:
        # Ukończone wiersze już przekazano. Podaj numer pierwszego brakującego.
        raise ValueError(f"Niepełny rekord {count}, oczekiwano {first.width} bajtów.")
    if failed:
        raise SystemExit(1)


def dispatch(args, write, input_bytes):
    if args.command not in ("check", "build", "verify", "train", "run", "inspect"):
        return False
    if args.command in ("run", "inspect"):
        if kind(args.model) not in KINDS:
            return False
        if args.command == "run" and kind(args.model) == "record" and not args.json:
            return False  # Record streams support the existing resume/flush protocol.
        programs = [Artifact.open(args.model)]
        if args.command == "inspect":
            print(json.dumps(programs[0].spec, indent=2, ensure_ascii=False))
            return True
    else:
        path = args.source
        if path.suffix.lower() != ".aim" or not path.is_file():
            return False
        source = path.read_text("utf-8-sig")
        language = source_kind(source)
        if language is None:
            return False
        for key in ("target", "layout", "optimize", "stream", "precision"):
            if getattr(args, key, None):
                raise ValueError(f"Podaj {language} bez --{key}.")
        if args.command == "train":
            raise ValueError("Użyj train dla klasyfikatora, a build dla gotowego programu.")
        targets = [path.with_suffix(ext) for ext in FORMATS]
        pair = compile_pair(source, path.parent, targets=targets if args.command == "build" else ())
        if args.command == "build":
            write(targets, pair)
            return True
        programs = [Artifact(raw, ext) for raw, ext in zip(pair, FORMATS)]
        if args.command == "check":
            print(f"OK: {path} ({programs[0].kind}, {programs[0].width} B)")
            return True
    if args.jobs is not None or args.deadline is not None or any(
            getattr(args, key, None) is not None for key in ("chunk_size", "resume", "save_state")
    ) or getattr(args, "live", False) or getattr(args, "trace", False):
        raise ValueError("Ten typ programu przyjmuje pełne rekordy przez --bytes, --stdin lub --rows.")
    raw = b"" if getattr(args, "rows", None) else input_bytes(args)
    if programs[0].kind == "batch":
        from .batch import render_batch
        render_batch(programs, args, raw)
    else:
        if getattr(args, "shared", None):
            raise ValueError("--shared wymaga batch.")
        render(programs, args, raw)
    return True
