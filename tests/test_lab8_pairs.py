"""Dublety. Testy na danych budowanych w pamięci, bez zdjęć z komputera użytkownika."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from aim_lang.records.source import compile_record
from examples.lab5.mosaic import png
from examples.lab8.art import demo
from examples.lab8.bench import album, bind, jobs, oracle, outputs
from examples.lab8.dublety import (BLOCK, HERE, LIMIT, Engine, Match, Photo, descriptors, grid, pack,
                                   pair_blocks, pair_count, report_html, scan, search)
from examples.lab8.integer import integer_graph
from examples.lab8.native import Native, weights
from examples.lab8.train import examples
from aim_lang.frames.program import FrameProgram, ort_session
from aim_lang.core.program_tests import test_program as check_program


HAS_READER = sys.platform == "win32" or importlib.util.find_spec("PIL")


class PairsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.safe = Engine(HERE / "pairs.safetensors")
        cls.photos = demo()
        cls.raw = (HERE / "weights.safetensors").read_bytes()
        cls.params = weights(cls.raw)

    def test_graph_and_both_formats_against_int64(self):
        rows, _ = examples(82, 512)
        rows[:4] = np.loadtxt(HERE / "pairs.csv", delimiter=",", dtype=np.uint8)
        rows[4:9, 21] = 255
        rnd = np.random.default_rng(42).integers(0, 64, (512,128), np.uint8)
        rows = np.vstack((rows, rnd))
        expected = oracle(rows, self.params)
        safe, graph = compile_record((HERE / "pairs.aim").read_text("utf-8"), HERE)
        for obj in (self.engine.program, self.safe.program, FrameProgram(safe, ".safetensors"),
                    FrameProgram(graph, ".onnx")):
            out, size, status = obj.run(rows)
            np.testing.assert_array_equal(out[:, 0], expected)
            np.testing.assert_array_equal(size, 1)
            np.testing.assert_array_equal(status, 0)
        self.assertEqual(list(expected[:4]), [2,1,0,255])
        with self.assertRaises(ValueError):
            self.engine.classify(rows)
        self.assertEqual(check_program(HERE / "pairs.aim", HERE / "pairs.test.csv"), 4)

    def test_integer_experiment(self):
        rows, _ = examples(119, 257)
        rows[:3] = 0
        rows[1, 0] = 64
        rows[2] = 255
        out = outputs(len(rows))
        execute = bind(ort_session(integer_graph(self.raw)), rows, out)
        execute()
        np.testing.assert_array_equal(out[0][:, 0], oracle(rows,self.params))
        np.testing.assert_array_equal(out[1], 1)
        np.testing.assert_array_equal(out[2], 0)

    def test_pair_blocks_order_uniqueness_and_limits(self):
        for a,b in [(0,None),(1,None),(3,None),(5,None),(3,2),(4,1),(3,0),(0,5),(100,70)]:
            expected = [(i,j) for i in range(a) for j in
                        (range(i+1,a) if b is None else range(a,a+b))]
            for limit in (3, 8, BLOCK):
                blocks = list(pair_blocks(a,b,limit))
                self.assertTrue(all(0 < len(block) <= limit and block.dtype == np.uint32
                                    for block in blocks))
                self.assertEqual([tuple(pair) for block in blocks for pair in block.tolist()], expected)
            self.assertEqual(pair_count(a,b),len(expected))
        self.assertEqual(pair_count(LIMIT), 1_999_000)
        for a,b,limit in ((-1,2,3),(1001,1000,3),(2,3,0),(1,None,BLOCK+1)):
            with self.assertRaises(ValueError):
                list(pair_blocks(a,b,limit))

    def test_grid_and_pair_symmetry(self):
        for edge in (8,32):
            tiny = np.full((1,3,3),255,np.uint8)
            np.testing.assert_array_equal(grid(tiny, edge), 255)
        data = descriptors(np.stack([p.grid for p in self.photos]))
        pairs = np.asarray([[0,1],[1,0],[0,0],[0,3]],np.uint32)
        values = pack(data,pairs)
        np.testing.assert_array_equal(values[0],values[1])
        np.testing.assert_array_equal(values[2],0)
        self.assertLessEqual(values.max(),63)
        self.assertEqual(list(self.engine.classify(values)),[1,1,2,0])

    def test_example_missed_detail_and_human_choice(self):
        report = search(self.engine,self.photos)
        other = search(self.safe,self.photos)
        self.assertEqual(report.report(),other.report())
        self.assertEqual((report.pairs, report.detected), (15,7))
        self.assertEqual([(m.a,m.b) for m in report.matches if m.close], [(0,1),(3,4)])
        partial = next(m for m in report.matches if (m.a,m.b) == (0,2))
        self.assertFalse(partial.close)
        self.assertGreater(partial.peak,100)
        partial.choose(2)
        self.assertIn("Różne zdjęcia",report_html(report))
        with self.assertRaises(ValueError):
            partial.choose(-1)
        with self.assertRaises(InterruptedError):
            search(self.engine,self.photos,cancelled=lambda:True)

    def test_limited_results_and_flat_image_warning(self):
        img = np.zeros((32,32,3),np.uint8)
        p = Photo("czarny.png","A",32,32,100,grid(img),demo=img,detail=img)
        full = search(self.engine,[p]*120,keep=5)
        self.assertEqual(full.detected,7140)
        self.assertEqual([(m.a,m.b) for m in full.matches],[(0,k) for k in range(1,6)])
        self.assertTrue(all(m.flat and not m.close for m in full.matches))
        self.assertIn("Pokazano 5",report_html(full))

    def test_reports_escape_names_preserve_choices_and_refuse_overwrite(self):
        from dataclasses import replace
        left = [replace(self.photos[0], name='mój <img src=x>.png', path=Path("unused") / "private")]
        right = [replace(self.photos[1], side="B")]
        report = search(self.engine,left,right)
        self.assertEqual(report.pairs,1)
        html = report_html(report)
        self.assertIn("mój &lt;img src=x&gt;.png",html)
        self.assertNotIn("<img",html)
        self.assertNotIn("private",html)
        self.assertNotIn("https:",html)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            report.matches[0].choose(3)
            f = folder/"lista.json"
            report.save(f)
            report.save(folder/"lista.html")
            self.assertNotIn("private", f.read_text("utf-8"))
            with self.assertRaises(FileExistsError):
                report.save(f)
            report.matches[0].choose(0)
            report.restore(f)
            self.assertEqual(report.matches[0].choice,3)
            obj = json.loads(f.read_text("utf-8"))
            obj["matches"][0]["decision"] = "Do sprawdzenia"
            obj["matches"][0]["left"]["name"] = "coś innego"
            f.write_text(json.dumps(obj),encoding="utf-8")
            with self.assertRaises(ValueError):
                report.restore(f)
            self.assertEqual(report.matches[0].choice,3)
            f.write_text("{",encoding="utf-8")
            with self.assertRaises(ValueError):
                report.restore(f)

    @unittest.skipUnless(HAS_READER,"Dekoder PNG wymaga Windows lub Pillow.")
    def test_folder_modes_and_unchanged_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp)/"archiwum"
            b = Path(tmp)/"nowe"
            a.mkdir()
            b.mkdir()
            (b/"podfolder").mkdir()
            (a/"a.png").write_bytes(png(self.photos[0].demo))
            (a/"uszkodzony.jpg").write_bytes(b"bad")
            (a/"opis.txt").write_text("dane", encoding="utf-8")
            (b/"b.png").write_bytes(png(self.photos[1].demo))
            (b/"podfolder"/"inne.png").write_bytes(png(self.photos[3].demo))
            def contents():
                return {p:p.read_bytes() for p in Path(tmp).rglob("*") if p.is_file()}
            original = contents()
            normal = scan(self.engine,a,b)
            self.assertEqual((normal.pairs,len(normal.skipped),normal.cross),(1,1,True))
            full = scan(self.engine,a,b,recursive=True)
            self.assertEqual((full.pairs,len(full.photos),full.detected),(2,3,1))
            self.assertEqual(full.photos[2].name, "podfolder/inne.png")
            np.testing.assert_array_equal(full.photos[1].load(), self.photos[1].demo)
            with self.assertRaises(ValueError):
                scan(self.engine,a,a)
            with self.assertRaises(ValueError):
                scan(self.engine,b,b/"podfolder",True)
            self.assertEqual(contents(),original)
            (b/"b.png").write_bytes(b"nowe")
            with self.assertRaises(ValueError):
                full.photos[1].load()

    def test_audit_fixed_generator(self):
        x,y = examples(8888,4096)
        results = self.engine.classify(x)
        gold = json.loads((HERE / "quality.json").read_text("utf-8"))
        confusion = np.zeros((2,2), np.int64)
        np.add.at(confusion, (y, (results > 0).astype(int)), 1)
        self.assertEqual(confusion.tolist(),gold["confusion"])

    def test_cli_no_window(self):
        with tempfile.TemporaryDirectory() as work:
            target = Path(work)/"lista.json"
            command = [sys.executable, "-B", str(HERE/"studio.py"), "--engine", "numpy",
                       "--model", "safetensors", "--report", str(target)]
            subprocess.run(command, capture_output=True, timeout=90, check=True)
            data = json.loads(target.read_text("utf-8"))
            self.assertEqual((data["photos"],data["pairs"],data["reported"]),(6,15,7))

    @unittest.skipUnless(shutil.which("gcc"), "Do porównania z C potrzeba GCC.")
    def test_c_panel_and_direct_inference(self):
        x = album()
        pairs = jobs(1024,73)
        data = pack(x,pairs)
        out = outputs(len(pairs))
        with Native() as native:
            native.prepare(self.raw)
            np.testing.assert_array_equal(native.pack(x,pairs),data)
            expected = self.engine.classify(data)
            for variant in ("classic","optimized","fused"):
                run = native.bind(variant, x if variant == "fused" else data, out, pairs)
                for array in out:
                    array.fill(127)
                run()
                np.testing.assert_array_equal(out[0][:,0],expected)
                np.testing.assert_array_equal(out[1],1)
                np.testing.assert_array_equal(out[2],0)
            with self.assertRaises(ValueError):
                native.pack(x,np.array([[0,len(x)]],np.uint32))
            with self.assertRaises(ValueError):
                native.pack(x,pairs[:,::-1])
            data[:3]=0
            data[1,0]=64
            data[2]=255
            native.bind("optimized",data,out)()
            self.assertEqual(list(out[0][:3,0]),[2,255,255])
            app = Engine(packer=native.pack)
            self.assertEqual(search(app,self.photos).report(),search(self.engine,self.photos).report())
