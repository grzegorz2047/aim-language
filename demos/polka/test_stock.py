"""Porównanie modeli z niezależnym liczeniem na liczbach całkowitych."""
from pathlib import Path
import runpy
import shutil
import subprocess
import unittest

import numpy as np

HERE=Path(__file__).resolve().parent
build=runpy.run_path(str(HERE/"build.py"))
from aim_lang.frames.program import FrameProgram


def reference(left,right,a,b):
    if left>1 or right>1:
        return bytes([5,0,0,0])
    if not left:
        return bytes([4,0,0,0])
    if not right:
        return bytes([3,0,0,0])
    return bytes([0 if a==b else 1 if a>b else 2])+abs(a-b).to_bytes(3,"little")


def cases():
    limits=(0,1,255,256,65535,65536,16777215)
    for left,right in ((0,1),(1,0),(0,2),(2,0),(1,1),(1,2),(2,1),(2,2)):
        for a in limits:
            for b in limits:
                yield left,right,a,b
    rng=np.random.default_rng(1515)
    for a,b in rng.integers(0,2**24,(5000,2)):
        yield 1,1,int(a),int(b)


class CountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.safe,cls.onnx,cls.wasm,cls.meta=build["compile_all"]()
        records=list(cases())
        cls.stream=b"".join(bytes([l,r])+a.to_bytes(3,"little")+b.to_bytes(3,"little")
                            for l,r,a,b in records)
        cls.expected=b"".join(reference(*v) for v in records)

    def test_artifacts(self):
        for ext,raw in zip(("safetensors","onnx","wasm"),build["compile_all"]("kolejka")):
            self.assertEqual(raw,(HERE/("kolejka."+ext)).read_bytes())
        for ext,raw in (("onnx",self.onnx),("safetensors",self.safe),("wasm",self.wasm)):
            self.assertEqual(raw,(HERE/("spis."+ext)).read_bytes())
        page=build["render"](self.wasm,self.meta)
        self.assertIn(b"connect-src 'none'",page)
        if (HERE/"Polka.html").is_file():
            self.assertEqual(page,(HERE/"Polka.html").read_bytes().replace(b"\r\n",b"\n"))

    def test_program_pair(self):
        x=np.frombuffer(self.stream,np.uint8).reshape(-1,8)
        for raw,ext in ((self.onnx,".onnx"),(self.safe,".safetensors")):
            out,length,status=FrameProgram(raw,ext).run(x)
            self.assertTrue(np.all(length==4))
            self.assertTrue(np.all(status==0))
            self.assertEqual(out.tobytes(),self.expected)

    @unittest.skipUnless(shutil.which("node"),"Potrzebny Node.js")
    def test_webassembly(self):
        run=subprocess.run(["node","-e","""
          const fs=require('node:fs');
          const mod=new WebAssembly.Module(fs.readFileSync('spis.wasm'));
          if(WebAssembly.Module.imports(mod).length)throw Error('imports');
          const {memory,run}=new WebAssembly.Instance(mod).exports;
          const rows=fs.readFileSync(0), heap=new Uint8Array(memory.buffer), at=Number(process.argv[1]);
          const output=Buffer.alloc(rows.length/2);
          for(let offset=0;offset<rows.length;offset+=8) {
            heap.set(rows.subarray(offset,offset+8));
            if(run()!==4)throw Error('status');
            output.set(heap.subarray(at,at+4),offset/2);
          }
          process.stdout.write(output);
        """,str(self.meta["at"])],input=self.stream,cwd=HERE,capture_output=True,check=True)
        self.assertEqual(run.stdout,self.expected)


if __name__=="__main__":
    unittest.main()
