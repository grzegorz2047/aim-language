"""A small browser-independent test of the actual JavaScript in the standalone file."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from aim_lang.tools.page import create, page
from aim_lang.core.compiler import compile_source
from aim_lang.core.runtime import infer
from aim_lang.core.sparse import compress, save_program

EX=Path(__file__).resolve().parents[1]/"examples"


def execute(html, data):
    script=re.search(r'<script>([\s\S]+?)</script>',html)[1]
    result=subprocess.run(["node","-"],input="const document={getElementById:id=>({value:''})};\n"+
                          script+"\nconsole.log(JSON.stringify(Array.from(predict("+json.dumps(list(data))+"))));",
                          encoding="utf-8",capture_output=True,check=True)
    return bytes(json.loads(result.stdout))


class PackSequence(unittest.TestCase):
    def test_default_and_refusal_to_overwrite(self):
        with tempfile.TemporaryDirectory() as work:
            p=Path(work)/"hello.aim"
            p.write_text('print "</script>"',"utf8")
            report=create(p,title="</script><img src=x>")
            self.assertEqual(report["kind"],"sequential")
            text=p.with_suffix(".html").read_text("utf8")
            self.assertEqual(text.count("</script>"),1)
            self.assertNotIn("<img",text)
            with self.assertRaises(ValueError):
                create(p)

    @unittest.skipUnless(shutil.which("node"),"Node.js")
    def test_dynamic_input_and_binary(self):
        for name,data in [("hello",b""),("greet","żółć".encode()),("greet",bytes(range(256))),("calc",bytes([3,5,129,2]))]:
            path=EX/(name+".aim")
            source=path.read_text("utf8")
            raw=compile_source(source,optimize=True,layout="sparse")
            expected=infer(raw,data)
            self.assertEqual(execute(page(path)[0],data),expected)
            with tempfile.TemporaryDirectory() as d:
                model=Path(d)/"packed.safetensors"
                model.write_bytes(save_program(raw))
                self.assertEqual(execute(page(model)[0],data),expected)

    @unittest.skipUnless(shutil.which("node"),"Node.js")
    def test_rounding_at_end_of_second_multiplication(self):
        v=np.zeros((2,12),np.float32)
        v[0,[1,9,11]]=1
        v[1,1]=2**-26
        raw=compress(dict(h0=np.ones(1,np.float32),W=np.zeros((10,2),np.float32),
                          b=np.ones(2,np.float32),V=v,steps_per_token=np.array(1,np.int64)))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"cell.safetensors"
            path.write_bytes(save_program(raw))
            self.assertEqual(execute(page(path)[0],b""),infer(raw,b""))
