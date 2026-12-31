"""Próby całych partii z niezależnym pakowaniem, także przy pominięciu CLI."""
import json
import shutil
import subprocess
import unittest

import numpy as np
from safetensors.numpy import load, save

from aim_lang.records.extensions import Artifact, compile_pair, FORMATS
from aim_lang.tools.wasm import compile_plan
from aim_lang.frames.program import FrameProgram, metadata
from aim_lang.frames.ir import PLAN


def source(body, fields="x:u16le in 0..=500"):
    return f"record R {{ {fields} }} frame p:R output 8 {{ {body} }}"


class BoundModel(unittest.TestCase):
    def assert_batch(self, program, rows, expected):
        for raw, ext in zip(compile_pair(program), FORMATS, strict=True):
            with self.subTest(ext=ext):
                model = FrameProgram(raw, ext)
                y, n, s = model.run(np.array(rows, np.uint8))
                self.assertEqual(list(zip(s.tolist(), n.tolist(), map(bytes, y))),
                                 [(code, len(out), out.ljust(8, b"\x00")) for code, out in expected])
                self.assertIn("measures", Artifact(raw, ext).spec)

    def test_constant_even_if_field_is_unused(self):
        self.assert_batch(source('print "OK"'), [[244,1],[245,1],[0,0],[255,255]],
                          [(0,b"OK"),(1,b""),(0,b"OK"),(1,b"")])

    def test_zero_slots_and_precedence(self):
        rows = [[1,0,1], [1,0,0], [245,1,1], [245,1,0], [244,1,2]]
        for op in ('let x = p.x / p.y', 'print p.x / p.y'):
            a, b = (b"", b"") if op.startswith("let") else (b"1", b"250")
            self.assert_batch(source(op, "x:u16le in 0..=500, y:u8"), rows,
                              [(0,a),(3,b""),(1,b""),(1,b""),(0,b)])

    def test_signed_inputs(self):
        self.assert_batch(source('print p.x', "x:i16le in -10..=0"),
                          [[246,255],[245,255],[0,0],[1,0],[0,128]],
                          [(0,b"-10"),(1,b""),(0,b"0"),(1,b""),(1,b"")])

    def test_plan_cannot_silently_change_or_remove_a_bound(self):
        safe, _ = compile_pair(source('print "OK"'))
        meta = metadata(safe, ".safetensors")
        for change in ({"aim.format":"6"}, {"aim.measures":"{}"},
                       {"aim.measures":'{"x":{"low":1,"high":500}}'}):
            with self.assertRaises(ValueError):
                FrameProgram(save(load(safe), metadata=meta|change), ".safetensors")
        for version, limits in [(2,[0,500]),(3,[0,65536]),(3,[1,0]),(3,[False,500])]:
            tensors = load(safe)
            desc = json.loads(tensors[PLAN].tobytes())
            desc["version"] = version
            next(row for row in desc["ops"] if row[0] == "bound")[2:] = limits
            tensors[PLAN] = np.frombuffer(json.dumps(desc).encode(), np.uint8)
            with self.assertRaises(ValueError):
                FrameProgram(save(tensors, metadata=meta), ".safetensors")

    @unittest.skipUnless(shutil.which("node"), "Wymagany Node.js")
    def test_wasm_zeroes_previous_output_and_prioritizes_range(self):
        safe, _ = compile_pair(source('print 5 / p.y', "x:i16le in -10..=0, y:u8"))
        p = FrameProgram(safe, ".safetensors")
        module, info = compile_plan(p.plan, p.networks)
        js = """
const {memory,run}=new WebAssembly.Instance(new WebAssembly.Module(require('fs').readFileSync(0))).exports;
const m=new Uint8Array(memory.buffer), at=Number(process.argv[1]);
const results=[[246,255,1],[245,255,0],[0,0,0],[1,0,1],[0,0,1]].map(row=>{
  m.set(row); return [run(),...m.slice(at,at+8)];
});
console.log(JSON.stringify(results));
"""
        proc = subprocess.run(["node","-e",js,str(info["at"])],input=module,capture_output=True,check=True)
        ok = [1,53]+[0]*7
        bad = [1<<16]+[0]*8
        self.assertEqual(json.loads(proc.stdout), [ok,bad,[3<<16]+[0]*8,bad,ok])
