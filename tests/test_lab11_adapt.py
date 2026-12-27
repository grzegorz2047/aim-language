"""Ćwiczenie korekty lokalnej bez zmiany modelu bazowego Lab 10."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples.lab11.adapt import (C, GROUP, MARGIN, ORIGINAL, Profile, assess,
                                  experiment, predict, select, shifted, totals)
from examples.lab10.strokes import raster,shape


HERE=Path(__file__).resolve().parents[1]/"examples"/"lab11"


class AdaptiveProfiles(unittest.TestCase):
    def test_passive_step_and_validation(self):
        profile=Profile.base()
        before=profile.pack()
        row=raster(shape(5))
        self.assertFalse(profile.correct(row,5,"pa"))
        self.assertFalse(profile.correct(row,3,"frozen"))
        for bad,code,mode in ((row,12,"pa"),(row,True,"pa"),(row,1,"other"),
                               (row[:-1],1,"pa"),(row.astype(float),1,"pa"),
                               (np.zeros_like(row),1,"pa")):
            with self.assertRaises(ValueError):
                profile.correct(bad,code,mode)
        self.assertEqual(profile.pack(),before)

    def test_single_limited_update(self):
        profile=Profile.base()
        x,y=shifted(0,11100,8)
        row,target=next((x0,int(y0)) for x0,y0 in zip(x,y) if profile.scores(x0).argmax()//GROUP!=y0)
        scores=profile.scores(row)
        wrong=int(scores.argmax())
        start=target*GROUP
        right=start+int(scores[start:start+GROUP].argmax())
        old=profile.weights.copy()
        self.assertTrue(profile.correct(row,target,"pa"))
        changed=np.flatnonzero(np.any(old!=profile.weights,axis=1))
        self.assertEqual(set(changed),{right,wrong})
        ink=row.astype(float)
        step=min(C,(MARGIN+scores[wrong]-scores[right])/(2*ink.dot(ink)))
        np.testing.assert_allclose(profile.weights[right]-old[right],step*ink,atol=5e-6)
        np.testing.assert_allclose(profile.weights[wrong]-old[wrong],-step*ink,atol=5e-6)
        self.assertTrue(np.array_equal(Profile.base().weights,old))
        predict(profile.compile(),profile,x)

    def test_replacement_is_local(self):
        profile=Profile.base()
        before=profile.weights.copy()
        row=raster(shape(5))
        self.assertTrue(profile.correct(row,2,"replace"))
        diff=np.flatnonzero(np.any(before!=profile.weights,axis=1))
        self.assertEqual(len(diff),1)
        self.assertEqual(diff[0]//GROUP,2)
        self.assertEqual(profile.scores(row).argmax()//GROUP,2)

    def test_gate_compares_regressions_and_false_acceptances(self):
        def row(n,lost,fp):
            return dict(validation=dict(correct=n),guard=dict(lost=lost,false_accept=fp))
        models=dict(frozen=row(100,0,1),replace=row(112,3,1),pa=row(119,1,2))
        self.assertEqual(select(models),"frozen")
        models["replace"]=row(112,2,1)
        self.assertEqual(select(models),"replace")
        models["pa"]=row(119,1,1)
        self.assertEqual(select(models),"pa")
        error=assess(np.array([1,2,12]),np.array([2,2,0]),np.array([1,0,12]))
        self.assertEqual((error["gained"],error["lost"],error["false_accept"]),(1,2,1))

    def test_reproduce_reports_and_artifacts(self):
        before=(ORIGINAL/"centers.safetensors").read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"models"
            report=experiment(out)
            saved=json.loads((HERE/"demo"/"results.json").read_bytes())
            self.assertEqual(json.loads(json.dumps(report)),saved)
            for i in range(3):
                for ext in ("safetensors","onnx"):
                    filename=f"profile-{i}.{ext}"
                    data=(out/filename).read_bytes()
                    self.assertEqual(data,(HERE/"demo"/filename).read_bytes())
                    self.assertEqual(data==(ORIGINAL/("rysik."+ext)).read_bytes(),i==2)
            with self.assertRaises(FileExistsError):
                experiment(out)
        self.assertEqual(before,(ORIGINAL/"centers.safetensors").read_bytes())
        clean,noisy=totals(report),totals(report,True)
        self.assertEqual(clean["selected"]["new"]["correct"],1997)
        self.assertEqual(clean["selected"]["old"]["lost"],2)
        self.assertGreater(noisy["selected"]["old"]["lost"],2)
        self.assertGreater(clean["replace"]["new"]["correct"],clean["pa"]["new"]["correct"])
        self.assertLess(clean["replace"]["old"]["lost"],clean["pa"]["old"]["lost"])
