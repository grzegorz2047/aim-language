import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.records.extensions import compile_pair
from aim_lang.tools.page import create, register, command
from aim_lang.tools.table import build, describe, write_bundle
from aim_lang.core.program_tests import test_program as check_program
from tests.test_pack import open_pages
from tests.test_records import weights

HERE = Path(__file__).resolve().parents[1]
DEMO = HERE/"demos/tabela"


class Table(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_all_three_templates_are_runnable(self):
        for name in ("spis", "klucze", "licznik"):
            csv = DEMO/f"{name}.csv"
            result = write_bundle(self.root/f"{name}.html", build(describe(csv)))
            self.assertEqual(check_program(*map(Path, result[1:])), 8)

    def test_no_private_rows_in_page_or_both_models(self):
        source = self.root/"PRIVATE.csv"
        source.write_text("kod,stan,spis,PRIVATE_NOTE\nPRIVATEKEY,314159,1234567,PRIVATE1\n", "utf-8")
        page, aim, tests = build(describe(source), "</title><script>1</script>")
        self.assertEqual(page.count("<script>"), 1)
        self.assertNotIn("PRIVATE", page+aim+tests)
        source.write_text("kod,stan,spis\n0001,2,3\n", "utf-8")
        self.assertEqual(build(describe(source), "</title><script>1</script>"), (page, aim, tests))
        for raw in compile_pair(aim):
            self.assertNotIn(b"PRIVATE", raw)

    def test_wizard_and_preview(self):
        p = argparse.ArgumentParser()
        register(p.add_subparsers(dest="command"))
        target = self.root/"a.html"
        args = p.parse_args(["pack", "--from-csv", str(DEMO/"spis.csv"), "-o", str(target), "--preview", "--json"])
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(command(args), 0)
        self.assertEqual(json.loads(out.getvalue())["manifest"]["embedded_rows"], 0)
        self.assertFalse(target.exists())
        args.json = args.preview = False
        args.wizard = True
        with patch("builtins.input", side_effect=["1", "3", "2", "nie"]), redirect_stdout(io.StringIO()):
            self.assertEqual(command(args), 0)
        self.assertFalse(target.exists())
        with patch("builtins.input", side_effect=["1", "3", "2", "tak"]), redirect_stdout(io.StringIO()):
            self.assertEqual(command(args), 0)
        self.assertIn('["kod","spis","stan"]', target.read_text("utf8"))

    def test_bad_rows_do_not_build(self):
        src = self.root/"bad.csv"
        src.write_text("a;b;c\n0005;001;0\n", "utf8")
        self.assertEqual(describe(src, delimiter=";")["columns"], ["a", "b", "c"])
        for text in ("X,,0", "X,2,1\nX,1,1", "A,0,16777216", "=X,0,0", "＠X,0,0", "X\u200b,0,0", "x,0.5,2"):
            src.write_text("a,b,c\n"+text, "utf8")
            with self.assertRaises(ValueError):
                describe(src)
        for n in (-1, 16777216):
            with self.assertRaises(ValueError):
                describe(DEMO/"spis.csv", tolerance=n)

    def test_protect_existing_sibling(self):
        (self.root/"a.test.csv").write_bytes(b"personal")
        with self.assertRaises(FileExistsError):
            write_bundle(self.root/"a.html", build(describe(DEMO/"spis.csv")))
        self.assertEqual(list(self.root.iterdir()), [self.root/"a.test.csv"])
        self.assertEqual((self.root/"a.test.csv").read_bytes(), b"personal")

    def test_action_is_not_a_legacy_record(self):
        from aim_lang.frames.program import metadata, frame_spec
        from aim_lang.records.extensions import Artifact
        src = HERE/"demos/grocy/dostawa.aim"
        for raw, suffix in zip(compile_pair(src.read_text("utf8")), (".safetensors", ".onnx")):
            meta = metadata(raw, suffix)
            self.assertEqual(meta["aim.format"], "15")
            self.assertEqual(Artifact(raw, suffix).spec["action"]["name"], "receive")
            with self.assertRaises(ValueError):
                frame_spec({**meta, "aim.format": "6"})
            with self.assertRaises(ValueError):
                frame_spec({**meta, "aim.action": "{}"})
        if shutil.which("node"):
            output = self.root/"dostawa.html"
            create(src, output)
            self.assertEqual(open_pages(output)[0]["head"], "Potrzebna informacja")

    @unittest.skipUnless(shutil.which("node"), "Wymaga Node.js")
    def test_split_does_not_recommend_values_excluded_by_require(self):
        source = self.root / "termin.aim"
        paths = []
        for name, guard in (("full", ""), ("gaps", "require p.termin == 1 || p.termin == 3")):
            source.write_text("record R { termin:u8? in 0..5 } "
                              "decide p:R { propose i from 0..2 " + guard +
                              " check i == p.termin / 3 minimize i else infeasible }", "utf-8")
            paths.append(self.root / f"{name}.html")
            create(source, paths[-1])
        full, gaps = open_pages(*paths)
        self.assertEqual(full["text"], "Poniżej 3 → wybór 0\nOd 3 → wybór 1")
        self.assertEqual(gaps["head"], "Potrzebna informacja")
        self.assertEqual(gaps["text"], "Uzupełnij pole „termin”.")

    @unittest.skipUnless(shutil.which("node"), "Wymaga Node.js")
    def test_range_list_top_resolve_and_u24(self):
        weights(self.root)
        (self.root/"top.aim").write_text('record Item {data:u8} model net from "p.safetensors" '
            'decide it:Item { propose m from top(net(it.data), 2) check m != 0 minimize m else unknown }')
        (self.root/"wide.aim").write_text('record D {n:u24le} frame r:D output 1 {if r.n==16777215 {emit 1} else {emit 0}}')
        (self.root/"wide.csv").write_text("255 255 255,[1]\n")
        folder = HERE/"examples/decisions"
        paths = []
        for source in (folder/"crate.aim", folder/"short.aim", self.root/"top.aim", DEMO/"wybor.aim", self.root/"wide.aim"):
            paths.append(self.root/(source.stem+".html"))
            create(source, paths[-1], cases=self.root/"wide.csv" if source.stem=="wide" else None)
        pages = open_pages(*paths)
        for page in pages:
            self.assertTrue(page["ready"], page)
        self.assertEqual(pages[3]["text"], "wybór 0")
        self.assertEqual(pages[4]["text"], "1")
