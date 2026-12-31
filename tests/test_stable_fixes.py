"""Poprawki stabilności po 5.0. Każdy test odtwarza błąd widoczny dla użytkownika."""

import errno
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load

from aim_lang.core.contracts import load_tensors, save_tensors
from aim_lang.core.compiler import compile_source
from aim_lang.frames.compiler import check_frames, compile_frames, export_batch
from aim_lang.frames.program import FrameProgram, FrameStream, execute, execute_csv, metadata
from aim_lang.planning.planner import inspect_plan
from aim_lang.planning.graph import build_plan
from aim_lang.core.replacement import _safetensors
from aim_lang.core.streaming import Stream, check_writable, run_stream


ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "examples/frames"
MAX = "0,0\n50,0\n100,0\n150,1\n200,1\n250,1\n"


class Refusing(io.BytesIO):
    """Odbiorca, który zamknął swój koniec potoku."""

    def write(self, data):
        raise OSError("odbiorca zamknięty")


class RefusingAtFlush(io.BytesIO):
    def flush(self):
        raise OSError("odbiorca zamknięty")


class Stalled(io.BytesIO):
    """Surowy zapis bez czekania: brak miejsca w potoku to None."""

    def write(self, data):
        return None


class Full(io.BytesIO):
    """Przyjmuje jeden bajt, potem nic."""

    def write(self, data):
        return 0 if self.tell() else super().write(data[:1])


class Tiny(io.BytesIO):
    """Każdy zapis przyjmuje jeden bajt."""

    def write(self, data):
        return super().write(data[:1])


class StableFixes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, rc=0, cli=ROOT / "aim.py", data=b""):
        p = subprocess.run([sys.executable, "-B", cli, *args], input=data,
                           capture_output=True, cwd=self.root, timeout=60)
        err = p.stderr.decode("utf-8")
        self.assertNotIn("Traceback", err)
        self.assertEqual(p.returncode, rc, err)
        return p.stdout.decode("utf-8"), err

    def source(self, name, text):
        path = self.root / name
        path.write_text(text, "utf-8", newline="\n")
        return path

    def press(self):
        safe, graph = compile_frames((FRAMES / "press.aim").read_text("utf-8"), FRAMES)
        for ext, raw in ((".safetensors", safe), (".onnx", graph)):
            path = self.root / ("press" + ext)
            path.write_bytes(raw)
            yield path

    # 413.1
    def test_same_input_gives_same_bytes_in_separate_processes(self):
        code = ("import hashlib,sys; from pathlib import Path; from aim_lang.frames.compiler import "
                "compile_frames; "
                "from aim_lang.planning.graph import build_plan; p=Path('examples/frames'); "
                "print(*(hashlib.sha256(b).hexdigest() for b in (*compile_frames("
                "(p/'press.aim').read_text('utf-8'), p), *build_plan())))")
        seen = {subprocess.check_output([sys.executable, "-B", "-c", code], cwd=ROOT, timeout=60)
                for _ in range(3)}
        self.assertEqual(len(seen), 1)
        # Siedem pól daje 5040 kolejności, więc przypadkowa zgodność 20 zapisów jest pomijalna.
        meta = {f"pole {i} ąę\n\"": f"wartość {i}" for i in range(7)}
        tensors = {"b": np.arange(5, dtype=np.uint8), "a": np.ones((2, 3), np.float32),
                   "pusty": np.zeros((0, 4), np.int64)}
        blobs = {save_tensors(tensors, dict(sorted(meta.items(), reverse=i % 2)))
                 for i in range(20)}
        self.assertEqual(len(blobs), 1)
        raw = blobs.pop()
        self.assertEqual(int.from_bytes(raw[:8], "little") % 8, 0)
        self.assertEqual(metadata(raw, ".safetensors"), meta)
        path = self.root / "x.safetensors"
        path.write_bytes(raw)
        with safe_open(str(path), framework="numpy") as f:
            self.assertEqual(f.metadata(), meta)
        self.source("t.csv", "x,label\n" + MAX)
        source = ('model m { input 1 output 2 }\ntrain m from "t.csv" { epochs 1 learning_rate 0.1 classes ["a", "b"] }\n'
                  'frame r: [u8; 1] output 1 { print m(r) }')
        from aim_lang.core.training import fit
        weights = fit(self.root / "t.csv", (1, 2), epochs=1, learning_rate=0.1, seed=1,
                      classes=("a", "b"))
        self.assertEqual(len({export_batch(weights.layers, weights.contract, 4)[0] for _ in range(12)}), 1)
        program, candidate = self.root / "p.safetensors", self.root / "c.safetensors"
        program.write_bytes(compile_frames(source, self.root)[0])
        candidate.write_bytes(export_batch(weights.layers, weights.contract, 4)[0])
        self.assertEqual(len({_safetensors(program, "m", candidate) for _ in range(12)}), 1)
        for name, value in load(raw).items():
            self.assertEqual((value.dtype, value.tolist()), (tensors[name].dtype, tensors[name].tolist()))

    def test_state_survives_unchanged_rebuild(self):
        first, _ = self.press()
        stream = FrameStream.open(first)
        stream.feed(b"\x64")
        stream.save_state(self.root / "s")
        for _ in range(8):
            next(self.press())
            FrameStream.open(first).load_state(self.root / "s")

    # 413.2
    def test_state_moves_only_after_output_is_delivered(self):
        for path in self.press():
            for live in (False, True):
                for sink in (Refusing, RefusingAtFlush, Stalled, Full):
                    with self.subTest(path=path.suffix, live=live, sink=sink.__name__):
                        state = self.root / f"{path.name}-{live}-{sink.__name__}"
                        args = SimpleNamespace(trace=False, chunk_size=None, model=path, resume=None,
                                               save_state=state, live=live, rows_json=True)
                        self.assertTrue(execute(args, io.BytesIO(bytes([100, 0])), io.BytesIO()))
                        before = state.read_bytes()
                        args.resume = state
                        with self.assertRaises(OSError):
                            execute(args, io.BytesIO(bytes([100, 5])), sink())
                        self.assertEqual(state.read_bytes(), before)
                        out = io.BytesIO()
                        execute(args, io.BytesIO(bytes([100, 5])), out)
                        self.assertEqual(json.loads(out.getvalue())["row"], 1)
                        self.assertNotEqual(state.read_bytes(), before)
        self.assertFalse(list(self.root.glob(".aim-state-*")))

    def test_sequential_state_moves_only_after_output(self):
        # Licznik zmienia stan po każdym bajcie. Samo echo ma zawsze taki sam zapis.
        src = self.source("echo.aim", "let n: u8 = 0\nfor c in input { n = wrap(n + 1) print n }\n")
        self.cli("build", "--stream", src)
        for ext in (".stream.onnx", ".stream.safetensors"):
            path = src.with_suffix(ext)
            for live in (False, True):
                for sink in (Refusing, RefusingAtFlush, Stalled):
                    with self.subTest(ext=ext, live=live, sink=sink.__name__):
                        state = self.root / f"{ext}-{live}-{sink.__name__}"
                        run_stream(path, io.BytesIO(b"A"), io.BytesIO(), save_state=state, live=live)
                        before = state.read_bytes()
                        with self.assertRaises(OSError):
                            run_stream(path, io.BytesIO(b"B"), sink(), resume=state, save_state=state,
                                       live=live)
                        self.assertEqual(state.read_bytes(), before)
                        out = io.BytesIO()
                        run_stream(path, io.BytesIO(b"B"), out, resume=state, save_state=state, live=live)
                        self.assertEqual(out.getvalue(), b"2")
                        self.assertNotEqual(state.read_bytes(), before)
        self.assertFalse(list(self.root.glob(".aim-state-*")))

    def test_partial_writes_deliver_the_whole_result(self):
        src = self.source("n.aim", "let n: u8 = 0\nfor c in input { n = wrap(n + 1) print n }\n")
        self.cli("build", "--stream", src)
        table = self.root / "t.csv"
        table.write_text("100,0\n100,5\n", "utf-8")
        frames, stream = next(self.press()), src.with_suffix(".stream.safetensors")
        for live in (False, True):
            args = SimpleNamespace(trace=False, chunk_size=None, model=frames, resume=None, save_state=None,
                                   live=live, rows_json=True, rows=table)
            runs = [lambda out: run_stream(stream, io.BytesIO(bytes(30)), out, live=live),
                    lambda out: execute(args, io.BytesIO(bytes([100, 0, 100, 5])), out)]
            if not live:
                runs.append(lambda out: execute_csv(args, out))
            for i, run in enumerate(runs):
                with self.subTest(live=live, run=i):
                    expected, got = io.BytesIO(), Tiny()
                    run(expected)
                    run(got)
                    self.assertGreater(len(expected.getvalue()), 30)
                    self.assertEqual(got.getvalue(), expected.getvalue())

    def test_unbuffered_text_output_is_complete(self):
        import aim

        class Raw(io.RawIOBase):
            data = b""

            def writable(self):
                return True

            def write(self, data):
                self.data += bytes(data[:1])
                return 1

        raw = Raw()
        stdout = io.TextIOWrapper(raw, encoding="cp1250", write_through=True)
        program = ROOT / "examples/decisions/crate.aim"
        with mock.patch.object(sys, "stdout", stdout), mock.patch.object(sys, "argv", ["aim", "check", str(program)]):
            aim.main()
            sys.stdout.flush()
            self.assertIn(f"OK: {program}", raw.data.decode("utf-8"))
        # Prawdziwy proces z -u oddaje tekst i bajty w tej samej kolejności co zwykły.
        frames = next(self.press())
        for args, expected in ((("check", program), None),
                               (("run", frames, "--rows-json", "--bytes", "100", "5"), {"row": 0, "status": 0})):
            plain, unbuffered = (subprocess.run([sys.executable, *flag, "-B", ROOT / "aim.py", *args],
                                                capture_output=True, timeout=60) for flag in ((), ("-u",)))
            self.assertEqual((plain.returncode, unbuffered.returncode), (0, 0), unbuffered.stderr)
            self.assertEqual(plain.stdout, unbuffered.stdout)
            if expected:
                answer = json.loads(unbuffered.stdout)
                self.assertTrue(answer["bytes"])
                self.assertEqual({key: answer[key] for key in expected}, expected)

    def test_closed_pipe_does_not_skip_rows(self):
        path = next(self.press())
        state = self.root / "pipe"
        self.cli("run", path, "--rows-json", "--save-state", state, "--bytes", "100", "0")
        before = state.read_bytes()
        command = [sys.executable, "-B", str(ROOT / "aim.py"), "run", str(path), "--rows-json",
                   "--resume", str(state), "--save-state", str(state), "--stdin"]
        p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, cwd=self.root)
        p.stdout.close()
        p.stdout = None
        p.communicate(bytes([100, 5]), timeout=60)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(state.read_bytes(), before)
        out, _ = self.cli(*command[3:], data=bytes([100, 5]))
        self.assertEqual(json.loads(out)["row"], 1)

    def test_full_disk_is_reported_before_output(self):
        # Wynik oddany bez zapisu stanu wróciłby drugi raz przy każdym powtórzeniu.
        src = self.source("n.aim", "let n: u8 = 0\nfor c in input { n = wrap(n + 1) print n }\n")
        self.cli("build", "--stream", src)
        frames, stream = next(self.press()), src.with_suffix(".stream.safetensors")

        def sequential(data, out, state, resume):
            run_stream(stream, io.BytesIO(data), out, resume=resume, save_state=state)

        def framed(data, out, state, resume):
            execute(SimpleNamespace(trace=False, chunk_size=None, model=frames, resume=resume,
                                    save_state=state, live=False, rows_json=True), io.BytesIO(data), out)

        for name, run in (("sequential", sequential), ("frames", framed)):
            state = self.root / name
            for resume in (None, state):
                with self.subTest(run=name, resume=resume is not None):
                    before = state.read_bytes() if resume else None
                    out = io.BytesIO()
                    with mock.patch.object(Path, "write_bytes", side_effect=OSError(errno.ENOSPC, "brak miejsca")):
                        with self.assertRaises(OSError):
                            run(b"dd", out, state, resume)
                    self.assertEqual(out.getvalue(), b"")
                    self.assertEqual(state.read_bytes() if state.exists() else None, before)
                    run(b"dd", out, state, resume)
                    self.assertTrue(out.getvalue())
        self.assertFalse(list(self.root.glob(".aim-state-*")))

    def test_checking_a_new_state_name_never_creates_it(self):
        target, seen, replace = self.root / "nowy", [], Path.replace

        def watched(path, other):
            result = replace(path, other)
            seen.append(target.exists())
            return result

        with mock.patch.object(Path, "replace", watched):
            check_writable(target)
        self.assertEqual(seen, [False])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_bad_state_target_is_reported_before_any_output(self):
        path = next(self.press())
        src = self.source("echo.aim", "for c in input { print c }\n")
        self.cli("build", "--stream", src)
        (self.root / "folder").mkdir()
        for model, data in ((path, ["--bytes", "100", "0"]), (src.with_suffix(".stream.onnx"), ["ab"])):
            for target in ("brak/stan", "folder", "s" * 300, *(["stan-12:30", "stan?"] * (os.name == "nt"))):
                with self.subTest(model=model.name, target=target):
                    out, err = self.cli("run", model, "--live", "--save-state", target, *data, rc=1)
                    self.assertEqual(out, "")
                    self.assertIn("aim: ", err)
                    out, _ = self.cli("run", model, "--save-state", target, *data, rc=1)
                    self.assertEqual(out, "")
        self.assertFalse([p.name for p in self.root.iterdir() if p.name.startswith((".aim-state-", "stan", "sss"))])

    @unittest.skipUnless(os.name == "nt", "Blokada podmiany otwartego pliku dotyczy Windows.")
    def test_state_opened_by_another_program_is_reported_before_output(self):
        path = next(self.press())
        state = self.root / "stan"
        self.cli("run", path, "--save-state", state, "--bytes", "100", "0")
        with state.open("rb"):
            out, _ = self.cli("run", path, "--resume", state, "--save-state", state, "--bytes", "100", "5", rc=1)
            self.assertEqual(out, "")
        self.assertEqual(self.cli("run", path, "--resume", state, "--save-state", state,
                                  "--bytes", "100", "5")[0], "4\n")

    # 413.3
    def test_verify_reads_csv_rows_and_options_need_full_names(self):
        path = FRAMES / "press.aim"
        rows = self.source("rows.csv", "100,0\n100,5\n0,16\n")
        out, err = self.cli("verify", path, "--rows", rows)
        self.assertIn("zgodne ramki: 3", err)
        self.assertEqual([json.loads(line)["line"] for line in out.splitlines()], [1, 2, 3])
        built = next(self.press())
        self.assertEqual(self.cli("run", built, "--rows", rows)[0], out)
        self.assertEqual(self.cli("verify", path, "--rows", "nie_ma.csv", rc=1)[0], "")
        self.assertIn("Wiersz 1", self.cli("verify", path, "--rows",
                                         self.source("zle.csv", "1;2\n"), rc=1)[1])
        failed, _ = self.cli("verify", FRAMES / "ratio.aim", "--rows",
                             self.source("ratio.csv", "8,2\n8,0\n10,3\n"), rc=1)
        self.assertEqual([json.loads(line)["status"] for line in failed.splitlines()], [0, 3, 0])
        for args in (("verify", path, "--rows-j", "ab"), ("build", path, "--targ", "frames"),
                     ("inspect", built, "--js"), ("--vers",)):
            with self.subTest(args=args[0]):
                self.cli(*args, rc=2)
        self.cli("verify", ROOT / "examples/hello.aim", "--rows", rows, rc=1)
        self.cli("verify", ROOT / "examples/planning/shop.aim", "--rows", rows, rc=1)

    def test_verify_csv_preserves_rows_and_rejects_late_parse_errors(self):
        source = FRAMES / "ratio.aim"
        rows = self.source("many.csv", "8,0\n" + "8,2\n" * 1023 + "9,3\n")
        out, err = self.cli("verify", source, "--rows", rows, rc=1)
        self.assertIn("zgodne ramki: 1025", err)
        results = list(map(json.loads, out.splitlines()))
        self.assertEqual(len(results), 1025)
        self.assertEqual(results[0], dict(row=0, line=1, status=3, bytes=[]))
        self.assertEqual(results[-1], dict(row=1024, line=1025, status=0, bytes=[51, 10]))
        rows.write_text("8,2\n" * 1024 + "9\n", encoding="utf-8")
        out, err = self.cli("verify", source, "--rows", rows, rc=1)
        self.assertEqual(out, "")
        self.assertIn("Wiersz 1025", err)
        self.assertNotIn("zgodne ramki", err)

    def test_verify_csv_compares_batches_before_publishing(self):
        from aim_lang.frames.program import command

        args = SimpleNamespace(command="verify", source=FRAMES / "ratio.aim", rows_json=False,
                               rows=self.source("many.csv", "8,2\n" * 1024 + "9,3\n"))
        output = io.BytesIO()
        run = FrameProgram.run

        def mismatch(program, batch):
            self.assertLessEqual(len(batch), 1024)
            data, lengths, statuses = run(program, batch)
            if program.session is not None and batch[0, 0] == 9:
                data[0, 0] += 1
            return data, lengths, statuses

        with mock.patch.object(FrameProgram, "run", mismatch), mock.patch("sys.stdout", buffer=output):
            with self.assertRaisesRegex(ValueError, "Niezgodne wyniki"):
                command(args, b"", None)
        self.assertEqual(output.getvalue(), b"")

    # 413.4
    def test_frame_training_reports_quality_and_warnings(self):
        self.source("t.csv", "x,label\n0,0\n50,0\n200,1\n250,1\n")
        self.source("v.csv", "x,label\n0,1\n50,1\n200,0\n250,0\n")
        src = self.source("m.aim", 'model m { input 1 output 2 }\ntrain m from "t.csv" {\n epochs ٢٠٠\n'
                          ' learning_rate 0.5\n validate "v.csv"\n}\nframe r: [u8; 1] output 1 { print m(r) }\n')
        for command in ("train", "build"):
            out, err = self.cli(command, src)
            self.assertIn("Trening m: 4/4", out)
            self.assertIn("Walidacja m: 0/4", out)
            self.assertIn("cyfry spoza ASCII", err)
        body = self.source("body.aim", "frame j: [u8; ٢] output 1 { if j[١] > 0 { print \"a\" } }\n")
        for args in (("check", src), ("verify", src, "--bytes", "9"),
                     ("check", body), ("verify", body, "--bytes", "9", "0")):
            self.assertIn("cyfry spoza ASCII", self.cli(*args)[1])

    # 413.5
    def test_profile_worker_does_not_use_the_launcher(self):
        hello = ROOT / "examples/hello.aim"
        # Program startowy z pip w Windows nie jest skryptem Pythona. Odtwórz to nazwą argv[0].
        code = ("import sys; sys.path.insert(0, sys.argv.pop(1)); import aim; "
                "sys.argv[0] = 'brak/Scripts/aim'; aim.main()")
        out = subprocess.check_output([sys.executable, "-B", "-c", code, str(ROOT), "profile", str(hello),
                                       "--repeat", "1", "--json"], cwd=self.root, timeout=60)
        self.assertEqual(json.loads(out)[0]["output_bytes"], 11)
        archive = self.root / "z odstępem" / "aim.pyz"
        subprocess.check_call([sys.executable, str(ROOT / "tools/package_aim.py"), "--output", str(archive)],
                              stdout=subprocess.DEVNULL, timeout=60)
        out, _ = self.cli("profile", hello, "--repeat", "1", "--json", cli=archive)
        self.assertEqual(json.loads(out)[0]["output_bytes"], 11)

    # 413.7
    def test_commands_name_the_unsupported_program_kind(self):
        for path, label in ((FRAMES / "press.aim", "ramkowego"), (ROOT / "examples/planning/shop.aim", "planu")):
            self.assertIn(label, self.cli("profile", path, rc=1)[1])
            self.assertIn(label, self.cli("tune", path, "--model", "m", "--hidden", "4", rc=1)[1])
        err = self.cli("replace", ROOT / "examples/planning/shop.onnx", "proposer",
                       ROOT / "examples/planning/proposer.safetensors", "-o", "x.onnx", rc=1)[1]
        self.assertIn("improve-plan", err)

    def test_model_hiding_a_builtin_is_reported(self):
        for name in ("max", "sum", "count", "masked_sum"):
            warnings = []
            self.source("t.csv", MAX)
            check_frames(f'model {name} {{ input 1 output 2 }}\ntrain {name} from "t.csv" {{ epochs 1 '
                         f'learning_rate 0.1 }}\nframe r: [u8; 1] output 1 {{ print {name}(r) }}',
                         self.root, warnings=warnings)
            self.assertEqual(len(warnings), 1, warnings)
            self.assertIn(repr(name), warnings[0])
        warnings = []
        compile_frames((FRAMES / "press.aim").read_text("utf-8"), FRAMES, warnings=warnings)
        self.assertEqual(warnings, [])

    def test_damaged_files_are_reported_without_traceback(self):
        def raw(header, body=b""):
            header += b" " * (-len(header) % 8)
            return len(header).to_bytes(8, "little") + header + body

        deep = b"[" * 200_000 + b"]" * 200_000
        nested = json.dumps({"__metadata__": {"aim.kind": "frames", "aim.format": "4",
                                              "aim.frames": "[" * 100_000}}).encode()
        bf16 = b'{"h0":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}'
        frame = metadata(next(self.press()).read_bytes(), ".safetensors")
        frame_bf16 = json.dumps({"__metadata__": frame, **json.loads(bf16)}).encode()
        with self.assertRaisesRegex(ValueError, "BF16"):
            FrameProgram(raw(frame_bf16, b"\0" * 4), ".safetensors")
        cases = {"deep": raw(b'{"aim.kind":' + deep + b"}"), "nested": raw(nested), "bf16": raw(bf16, b"\0" * 4)}
        for name, data in cases.items():
            path = self.root / f"{name}.safetensors"
            path.write_bytes(data)
            for command in ("run", "inspect"):
                with self.subTest(name=name, command=command):
                    self.assertIn("Nieobsługiwany typ danych BF16" if name == "bf16" else "aim: ",
                                  self.cli(command, path, rc=1)[1])
        with self.assertRaisesRegex(ValueError, "BF16"):
            load_tensors(cases["bf16"])

    def test_check_applies_plan_size_limit(self):
        # Szeroka partia wartości w planie. Limit 1 MiB obowiązuje przy zapisie i w check.
        from aim_lang.frames import ir
        source = (FRAMES / "press.aim").read_text("utf-8")
        size = len(load(compile_frames(source, FRAMES)[0])[ir.PLAN])
        original = ir.Plan.encode

        def tight(plan, tensors):
            original(plan, tensors)
            ir.require(tensors[ir.PLAN].size < size, "Opis ramki przekracza 1 MiB.")

        ir.Plan.encode = tight
        try:
            for action in (check_frames, compile_frames):
                with self.assertRaisesRegex(ValueError, "1 MiB"):
                    action(source, FRAMES)
        finally:
            ir.Plan.encode = original

    def test_nested_else_and_checksum_from_the_guide(self):
        # Od 13.1 zapis skrócony zachowuje działanie poprzedniego zagnieżdżenia.
        statement = 'if a > 1 { print "a" } else if a > 0 { print "b" }'
        nested = statement.replace('else if', 'else { if') + ' }'
        prefix = 'frame r: [u8; 1] output 1 { let a = r[0] '
        self.assertEqual(compile_frames(prefix + statement + ' }'), compile_frames(prefix + nested + ' }'))
        self.assertEqual(save_tensors(compile_source('let a = 1 ' + statement)),
                         save_tensors(compile_source('let a = 1 ' + nested)))
        text = (ROOT / "docs/ramki.md").read_text("utf-8")
        source = text.split("<!-- suma kontrolna -->")[1].split("```text\n")[1].split("```")[0]
        r = np.random.default_rng(3)
        rows = r.integers(0, 256, (20_000, 3)).astype(np.uint8)
        rows[::2, 2] = rows[::2, :2].sum(1)  # uint8 zawija modulo 256
        want = [b"OK" if (int(a) + int(b)) % 256 == c else b"?" for a, b, c in rows.tolist()]
        for ext, raw in zip((".safetensors", ".onnx"), compile_frames(source), strict=True):
            output, length, status = FrameProgram(raw, ext).run(rows)
            self.assertFalse(status.any())
            self.assertEqual([row[:n].tobytes() for row, n in zip(output, length)], want)

    def test_plan_published_in_5_0_is_still_accepted(self):
        raw = (ROOT / "conformance/fixtures/plan-5.0.onnx").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), "11535667ae418711df796929d5221a98f3e086e74844c554995f1ba7d1437ac7")
        self.assertEqual(inspect_plan(raw, ".onnx")["mode"], "exact")


if __name__ == "__main__":
    unittest.main()
