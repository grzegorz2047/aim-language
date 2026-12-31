"""Rysik. Zgodność modelu, specjalizacji, szkiców i natywnego C."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from xml.etree import ElementTree

import numpy as np
from aim_lang.core.contracts import load_tensors, save_tensors
from aim_lang.records.source import compile_record

from examples.lab10 import lower
from examples.lab10.bench import oracle, validate
from examples.lab10.native import Native
from examples.lab10.rysik import Desk, Engine, process, recognize, save, svg
from examples.lab10.strokes import HERE, NAMES, F, H, GROUP, UNKNOWN, examples, shape, raster, place
from examples.lab10.train import train


class RysikTests(unittest.TestCase):
    def test_artifacts_match_source(self):
        src = (HERE / "rysik.aim").read_text("utf8")
        safe,onnx = compile_record(src,HERE)
        self.assertEqual(safe,(HERE/"rysik.safetensors").read_bytes())
        self.assertEqual(onnx,(HERE/"rysik.onnx").read_bytes())
        self.assertEqual(lower.integer(safe),(HERE/"integer.onnx").read_bytes())
        self.assertTrue("generated4" in lower.specialized(safe))
        self.assertEqual(train(),(HERE/"centers.safetensors").read_bytes())

    def test_wrong_plan_or_precision_rejected(self):
        source = (HERE/"rysik.aim").read_text("utf8")
        for changed in ("15","17"):
            safe,_ = compile_record(source.replace("/ 16","/ "+changed),HERE)
            with self.assertRaisesRegex(ValueError,"plan"):
                lower.integer(safe)
        from aim_lang.frames.program import metadata
        raw = (HERE/"rysik.safetensors").read_bytes()
        for bad in (0.25,64,-1):
            values=load_tensors(raw)
            values["model.0.layers.0.weight"]=values["model.0.layers.0.weight"].copy()
            values["model.0.layers.0.weight"][0,0]=bad
            broken=save_tensors(values,metadata=metadata(raw,".safetensors"))
            with self.assertRaisesRegex(ValueError,"wagi"):
                lower.parameters(broken)

    def test_distances_and_unchanged_ties(self):
        w,b = lower.parameters()
        self.assertEqual(w.shape,(H,F))
        np.testing.assert_array_equal(b,-2*(w.astype(np.int32)**2).sum(axis=1))
        x = np.stack([raster(shape(n)) for n in range(UNKNOWN)] +
                     [np.zeros(F,np.uint8),np.full(F,255,np.uint8)])
        distances=((x[:,None].astype(np.int32)-4*w[None].astype(np.int32))**2).sum(axis=-1)
        expected=distances.argmin(axis=1)//GROUP
        self.assertEqual(expected.tolist(),list(range(UNKNOWN))+[UNKNOWN,UNKNOWN])
        for mode in ("onnx","safetensors","integer"):
            np.testing.assert_array_equal(Engine(mode).predict(x),expected)

    def test_accidental_marks_and_normalization(self):
        np.testing.assert_array_equal(raster([[(1,1)]]),np.zeros(F,np.uint8))
        sketch = shape(5)
        np.testing.assert_array_equal(raster(sketch),raster(place(sketch,50,100,100,75)))
        with self.assertRaises(ValueError):
            raster([])
        with self.assertRaises(ValueError):
            raster([[(0,float("nan"))]])
        with self.assertRaises(ValueError):
            Engine().predict(np.zeros((1,257),np.uint8))
        with self.assertRaises(ValueError):
            recognize([[[(5,5)]]],Engine())

    def test_export_and_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            dest=Path(folder)/"page.svg"
            labels=process(HERE/"szkic.json",Engine(),dest)
            self.assertEqual(labels,[1,5,3,5,0,6,6,11,5,10,7,2])
            self.assertEqual(dest.read_bytes(),(HERE/"rysunek.svg").read_bytes())
            xml=ElementTree.fromstring(dest.read_bytes())
            self.assertEqual([x.text for x in xml.iter("{http://www.w3.org/2000/svg}title")],
                             [NAMES[n] for n in labels])
            with self.assertRaises(FileExistsError):
                process(HERE/"szkic.json",Engine(),dest)
            with self.assertRaises(ValueError):
                save(dest,[])

    def test_user_json_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = Engine()
            src,dest = Path(folder)/"input.json",Path(folder)/"out.svg"
            for data in ({},None,[],["invalid"],[[]],[[[[0,0],[761,480]]]],
                         [[[[1,True]]]],[[[[1,2],["4",3]]]], [[[[4,4],[12,float("inf")]]]]):
                src.write_text(json.dumps(data),encoding="utf-8")
                with self.assertRaises(ValueError):
                    process(src,engine,dest)
                self.assertFalse(dest.exists())

    def test_native_simd_and_odd_sizes(self):
        if not shutil.which("gcc"):
            self.skipTest("Brak GCC")
        params = lower.parameters()
        rng = np.random.default_rng(832)
        template = np.stack([raster(shape(k)) for k in range(UNKNOWN)])
        integer = Engine("integer")
        with Native() as native:
            for n in (1,3,4,7,8,11,64,511):
                batch = rng.integers(0,256,(n,F),dtype=np.uint8)
                if n>16:
                    batch[:len(template)]=template
                    batch[-2]=0
                    batch[-1]=255
                ref = oracle(batch,params)
                validate(integer.execute(batch),ref)
                for name in native.methods:
                    validate(Engine(name,native=native).execute(batch),ref)
            if native.modules[0].isa!="C17":
                self.assertEqual(len(native.methods),10)

    def test_report_and_heldout_accuracy(self):
        result=json.loads((HERE/"results.json").read_bytes())
        self.assertEqual(hashlib.sha256((HERE/"rysunek.svg").read_bytes()).hexdigest(),
                         result["document"]["sha256"])
        for trial in result["series"]:
            if "quality" in trial:
                q=trial["quality"]
                self.assertEqual(sum(sum(row) for row in q["confusion"]),q["total"])
                self.assertEqual(q["correct"]+q["wrong_shape"]+q["false_rejections"]+
                                 q["false_acceptances"],q["total"])
            for part in trial["batches"].values():
                self.assertEqual(len(part["order"]),result["environment"]["rounds"])
        x,y = examples(556,24,hard=True)
        predictions=Engine().predict(x)
        self.assertGreater(np.mean(y==predictions),.85)
        self.assertLess(np.mean(y==predictions),1)

    def test_six_runs_use_same_data_and_real_medians(self):
        from statistics import median
        baseline=None
        for file in ("results","repeat","pinned","pinned-repeat","single","single-repeat"):
            result=json.loads((HERE/(file+".json")).read_bytes())
            checks=[s["digest"] for s in result["series"]]+[result["document"]["sha256"]]
            if baseline is None:
                baseline=checks
            self.assertEqual(checks,baseline)
            parts=[b for s in result["series"] for b in s["batches"].values()]
            for b in parts+[result["document"]]:
                self.assertEqual(len(b["order"]),21)
                self.assertEqual(len(b["stats"]),13 if file.startswith("single") else 11)
                for key,stats in b["stats"].items():
                    self.assertEqual(len(b["samples_us"][key]),21)
                    self.assertEqual(median(b["samples_us"][key]),stats["median_us"])

    def test_window_preview_manual_change_and_undo(self):
        try:
            import tkinter as tk
        except ImportError:
            self.skipTest("Brak Tk")
        try:
            root=tk.Tk()
        except tk.TclError:
            self.skipTest("Brak wyświetlacza")
        self.addCleanup(root.destroy)
        root.withdraw()
        desk=Desk(root,Engine())
        for path in place(shape(5),40,80,180,120):
            events=[SimpleNamespace(x=int(x),y=int(y)) for x,y in path]
            desk.press(events[0])
            for point in events[1:]:
                desk.move(point)
            desk.up(events[-1])
        desk.guess()
        self.assertEqual(desk.selected.label,5)
        self.assertFalse(desk.symbols)
        desk.selection.current(7)
        desk.preview()
        desk.accept()
        self.assertIn("Strzałka w lewo",svg(desk.symbols).decode())
        desk.undo()
        self.assertFalse(desk.symbols)
