"""Check the compiler against an independent integer ranking and agreement oracle."""
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np
from aim_lang.core.contracts import save_tensors
from aim_lang.records.extensions import Artifact, compile_pair

SOURCE = """record Q { x:[u8;4] }
adapter intent from "intent.safetensors" policy suggest
frame q: Q output 48 {
    let a = probe intent(q.x)
    print a.first print " " print a.second print " "
    print a.margin print " " print a.top_feat
}"""


class Probe(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def build(self, w, b, text=SOURCE):
        weights = {"layers.0.weight":np.asarray(w, np.float32), "layers.0.bias":np.asarray(b, np.float32)}
        (self.root/"intent.safetensors").write_bytes(save_tensors(weights))
        return compile_pair(text, self.root)

    def oracle(self, w, b, rows):
        pair = self.build(w, b)
        predicted = []
        for x in rows.tolist():
            sums = [c + sum(i*j for i,j in zip(x,r)) for c,r in zip(b,w)]
            first, second = sorted(range(len(w)),key=lambda i:-sums[i])[:2]
            terms = [v*(a-bb) for v,a,bb in zip(x,w[first],w[second])]
            best = terms.index(max(terms)) if max(terms)>0 else 65535
            predicted.append(f"{first} {second} {sums[first]-sums[second]} {best}".encode())
        for ext, raw in zip((".safetensors",".onnx"), pair):
            model = Artifact(raw,ext)
            out,n,c = model.run(rows)
            self.assertFalse(c.any())
            self.assertEqual([r[:i].tobytes() for r,i in zip(out,n)],predicted)

    def test_signed_bias_tied_classes_and_duplicate_features(self):
        self.oracle([[1,1,-1,0],[0,0,1,1],[0,0,1,1],[-1,-1,0,0]],[-1,-1,-1,2],
                    np.array(list(product((0,1,2,255),repeat=4)),np.uint8))

    def test_random_profiles(self):
        rng=np.random.default_rng(202612)
        for k in (2,3,7):
            self.oracle(rng.integers(-3000,3000,(k,4)).tolist(),rng.integers(-19,20,k).tolist(),
                        rng.integers(0,256,(257,4),dtype=np.uint8))

    def test_reject_fraction_overflow_and_unknown_fields(self):
        w=[[1,0,0,0],[0,1,0,0]]
        for x,b,txt in ((w,[0,.25],SOURCE),(w,[0,32768],SOURCE),
                        (w,[0,0],SOURCE.replace("a.first","a.missing")),
                        (w,[0,0],SOURCE.replace("suggest","activate")),
                        (w,[0,0],SOURCE.replace("[u8;4]","[u8;3]")),
                        ([[32767]*256,[-32767]*256],[0,0],SOURCE.replace("[u8;4]","[u8;256]"))):
            with self.assertRaises(ValueError):
                self.build(x,b,txt)

    def test_agree_on_all_orderings_of_missing_undefined_and_valid(self):
        source="""record Q { votes:[u8;4] } frame q: Q output 2 {
        let v = agree(q.votes)
        emit v.state emit v.value }"""
        rows=np.array(list(product((0,1,254,255),repeat=4)),np.uint8)
        want=[]
        for row in rows.tolist():
            votes=set(row)-{255}
            want.append([min(len(votes),2),next(iter(votes)) if len(votes)==1 else 255])
        for ext, raw in zip((".safetensors",".onnx"), compile_pair(source)):
            out,n,c=Artifact(raw,ext).run(rows)
            np.testing.assert_array_equal(out,want)
            self.assertTrue((n==2).all() and not c.any())

    def test_immutable_rejects_learned_values_but_not_identical_literals(self):
        text = SOURCE.split("frame q:")[0]+"""immutable fn id(n: u16) -> u16 { return n }
        frame q: Q output 48 { let a = probe intent(q.x) print id(0) }"""
        weights, bias = [[0]*4,[0]*4], [0,0]
        self.build(weights,bias,text)
        for arg in ("a.first", "a.second", "a.top_feat", "a.margin", "a.first + 1"):
            with self.assertRaisesRegex(ValueError, "immutable"):
                self.build(weights,bias,text.replace("id(0)", f"id({arg})"))

    def test_binding_does_not_escape_branches(self):
        for body in ("if q.x[0] == 1 { let v = agree(q.x) } print v.value",
                     "let v = agree(q.x) emit v", "let v = agree(q.x) emit v.first",
                     "let v = agree(q.x[0])", "let v = agree(q.x[0:0])"):
            with self.assertRaises(ValueError):
                compile_pair("record Q { x:[u8;3] } frame q: Q output 16 { "+body+" }")
