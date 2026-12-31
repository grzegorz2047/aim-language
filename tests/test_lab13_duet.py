"""Reproducible checks of the recorded local Qwen responses and the deployed planner."""
import json
from pathlib import Path
import subprocess
import shutil
import unittest

import numpy as np
from aim_lang.frames.program import ort_session
from aim_lang.planning.planner import encode_jobs

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/"examples"/"lab13"
SITE=ROOT/"site"


class DuetTests(unittest.TestCase):
    def test_device_samples_reach_the_real_aim_planner(self):
        run=json.loads((LAB/"devices.json").read_bytes())
        self.assertEqual([r["mode"] for r in run["measured"]],["cpu","gpu"])
        self.assertIn("Vulkan0",run["measured"][1]["confirmation"])
        self.assertIn("25/25",run["measured"][1]["confirmation"])
        session=ort_session((LAB.parent/"planning"/"shop.onnx").read_bytes())
        for test in run["measured"]:
            jobs=json.loads(test["content"])["tasks"]
            self.assertEqual([t["name"] for t in jobs],["kanapki","napoje","pakowanie"])
            times=[t["minutes"] for t in jobs]
            x=np.frombuffer(encode_jobs(times,deadline=20),np.uint8)
            answer,_,status=session.run(None,{"input":x})
            verdict,mask,a,b,minutes=map(int,answer)
            self.assertEqual((verdict,minutes,int(status)),(1,20,0))
            self.assertEqual(a+b,sum(times))
            self.assertEqual(a,sum(t for i,t in enumerate(times) if mask&(1<<i)))

    def test_exact_score_including_errors(self):
        report=json.loads((LAB/"results.json").read_bytes())
        notes=json.loads((LAB/"notes.json").read_bytes())
        self.assertEqual(len(report["trials"]),len(notes))
        score=0
        for trial,reference in zip(report["trials"],notes):
            self.assertEqual(trial["note"],reference["note"])
            got=[[t["name"].strip().lower(),t["minutes"]] for t in json.loads(trial["content"])["tasks"]]
            self.assertEqual(got==reference["expected"],trial["exact"])
            if trial["exact"]: score+=1
        self.assertEqual(score,report["exact"])
        self.assertEqual(score,5)
        self.assertIn("Czasy różnią się",report["trials"][2]["warnings"][0])

    def test_manifest(self):
        manifest=json.loads((SITE/"lab13.webmanifest").read_bytes())
        self.assertEqual(manifest["id"],"./lab13.html")
        self.assertEqual(manifest["start_url"],"./lab13.html")

    @unittest.skipUnless(shutil.which("node"),"Brak Node.js")
    def test_limits_match_all_native_controls(self):
        subprocess.run(["node","--input-type=module","-e","""
          import assert from 'node:assert/strict';
          import {readFile} from 'node:fs/promises';
          import {longest} from './site/lab13-core.mjs';
          import {flags,evidence} from './tools/lab13-launcher.mjs';
          assert.throws(()=>flags('gpu',null));
          assert.throws(()=>evidence('offloaded 0/24 layers to GPU'));
          assert.ok(flags('cpu').includes('none'));
          assert.ok(flags('gpu','Vulkan0').includes('Vulkan0'));
          const data=JSON.parse(await readFile('./examples/lab12/final.json','utf8'));
          for (const group of data.groups) for (const [j,raw] of group.records.entries()) {
            const rows=raw.slice(1,raw[0]+1).map(minutes=>({name:'x',minutes}));
            let count=0;
            const answer=await longest(rows,raw[27],raw[25]+256*raw[26],async proposal=>{
              count++;
              return {verdict:proposal[raw[27]].minutes<=group.expected[j]?1:2};
            });
            assert.equal(answer,group.expected[j]);
            assert.equal(count,group.calls.onnx_gcd[j]);
          }
        """],cwd=ROOT,check=True,timeout=30)
