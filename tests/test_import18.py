"""Importy programu, bez instalowania ani uruchamiania LM Studio."""

from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.numpy import save, load

from aim_lang.records.extensions import Artifact, compile_pair, FORMATS
from demos.biblioteka18 import mentor, uczen
from aim_lang.frames.program import metadata


ROOT = Path(__file__).resolve().parents[1] / "demos/biblioteka18"
PROGRAM = (ROOT / "odbior.aim").read_text("utf8")
SOURCES = json.loads((ROOT / "odbior.json").read_text("utf8"))


class Imports(unittest.TestCase):
    def test_import_only_declares_teacher_and_runs_offline(self):
        with patch("subprocess.run", side_effect=AssertionError("uruchomiono polecenie")):
            pair = compile_pair(PROGRAM)
            for ext, raw in zip(FORMATS, pair, strict=True):
                model = Artifact(raw, ext)
                self.assertEqual(model.spec["teacher"], "qwen/qwen3.5-2b")
            meta = metadata(pair[0], ".safetensors")
            with self.assertRaisesRegex(ValueError, "nauczyciel"):
                Artifact(save(load(pair[0]), metadata={**meta,"aim.teacher":"other"}), ".safetensors")

    def test_diff_rejects_different_teacher_or_interpretation(self):
        from aim_lang.learn.diff import compare
        for other, key in [(PROGRAM.split("\n", 1)[1], "teacher"),
                           (PROGRAM.replace("0..=3", "0..=4"), "measures")]:
            with self.assertRaisesRegex(ValueError, "aim."+key):
                compare(compile_pair(PROGRAM), compile_pair(other))

    def test_rest_rejects_all_imports_before_opening_a_dependency(self):
        from aim_lang.tools.tool import program
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work).resolve()
            for header in ['import "lekcje.safetensors" as cytat', 'import "model:qwen3.5-2b"']:
                (folder/"a.aim").write_text(header+'\nrecord R { x:u8 } frame p:R output 1 { emit 0 }', "utf8")
                with patch("aim_lang.records.source._load_layers", side_effect=AssertionError("odczyt zależności")):
                    with self.assertRaisesRegex(ValueError, "samodzielnego"):
                        program(folder, "a.aim")

    def test_rest_preserves_import_as_a_field_name(self):
        from aim_lang.tools.tool import program
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work).resolve()
            source = '# import "przyklad"\nrecord R { import:u8 } frame p:R output 1 { emit p.import }'
            (folder/"a.aim").write_text(source, "utf8")
            self.assertEqual(bytes(program(folder, "a.aim").encode({"import": 7})), bytes([7]))

    def test_legacy_function_named_as_after_import(self):
        from aim_lang.records.extensions import source_kind
        from aim_lang.core.compiler import compile_source
        from aim_lang.core.runtime import infer
        with tempfile.TemporaryDirectory() as work:
            Path(work, "lib.aim").write_text('fn as() { print "OK" }', "utf8")
            source = 'import "lib.aim"\nas()'
            self.assertIsNone(source_kind(source))
            self.assertEqual(infer(compile_source(source, base_dir=Path(work)), b""), b"OK")

    def test_classifier_dependency_and_alias(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            data = uczen.Student([], 6).classifier
            (folder/"lekcje.safetensors").write_bytes(data)
            local = uczen.SOURCE
            pair = compile_pair(local, folder)
            self.assertEqual(metadata(pair[1], ".onnx")["aim.teacher"], mentor.MODEL)
            with self.assertRaisesRegex(ValueError, "zależność"):
                compile_pair(local, folder, targets=(folder/"lekcje.safetensors",))
            with self.assertRaises(ValueError):
                compile_pair(local.replace(" as cytat", " as cytat import \"lekcje.safetensors\" as cytat"), folder)

    def test_no_download_commands_or_external_paths(self):
        for statement in ('import "model:network"', 'import "model:qwen3.5-2b"', 'import "std:text"'):
            with self.assertRaises(ValueError):
                compile_pair(statement+"\n"+PROGRAM)
        for name in ("X:lekcje.safetensors", "../lekcje.safetensors", "dir\\ok.safetensors",
                     "/tmp/x.safetensors", "//host/dir/x.safetensors", "https://x/model.safetensors"):
            with self.assertRaisesRegex(ValueError, "w projekcie"):
                compile_pair(f"import {json.dumps(name)} as test\n"+PROGRAM)

    def test_teacher_data_goes_to_program(self):
        with tempfile.TemporaryDirectory() as work:
            for ext, raw in zip(FORMATS, compile_pair(PROGRAM), strict=True):
                p = Path(work, "test"+ext)
                p.write_bytes(raw)
                for choice, label in enumerate(["Brakuje informacji", "Odbiór zamówienia",
                                                 "Godziny otwarcia", "Zwrot książek"]):
                    with patch.object(mentor,"local_qwen",return_value=nullcontext("aim-qwen18")) as start, \
                         patch.object(mentor,"choose",return_value=choice):
                        result = mentor.run(p, "Kiedy?", SOURCES, "cpu")
                        start.assert_called_once_with("cpu", mentor.MODEL)
                        self.assertEqual(result["quote"], SOURCES[choice-1] if choice else None)
                        self.assertEqual(result["answer"], label)
                        self.assertEqual(result["status"], "HIT" if choice else "ASK")
                with patch.object(mentor,"local_qwen") as start:
                    for broken in ([], SOURCES[:2], ["x"]*3, ["a", "b", "c\n"], ["a", "b", "3"*301]):
                        with self.assertRaises(ValueError):
                            mentor.run(p, "Kiedy?", broken, "gpu")
                    start.assert_not_called()
