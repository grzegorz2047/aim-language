from itertools import product
import json
from pathlib import Path
import struct
import unittest

import numpy as np

from aim_lang.records.extensions import Artifact, compile_pair

HERE=Path(__file__).resolve().parents[1]/"examples/use13"


class Use13(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs={p.stem:[Artifact.open(p.with_suffix(ext)) for ext in (".safetensors",".onnx")]
                   for p in HERE.glob("*.aim")}

    def run_rows(self,name,rows):
        x=np.array(rows,np.uint8)
        out=[]
        for model in self.pairs[name]:
            chunks=[]
            for start in range(0,len(x),model.limit):
                chunks.append(model.run(x[start:start+model.limit]))
            out.append(tuple(map(np.concatenate,zip(*chunks))))
        for a,b in zip(*out,strict=True):
            np.testing.assert_array_equal(a,b,strict=True)
        data,sizes,codes=out[0]
        self.assertFalse(codes.any())
        return [r[:n].tobytes() for r,n in zip(data,sizes)]

    def test_artifacts_match_sources_and_catalogue(self):
        catalog=json.loads((HERE/"catalog.json").read_text("utf8"))
        self.assertEqual(set(catalog),{"use13/"+name+".aim" for name in self.pairs})
        for name in self.pairs:
            blobs=compile_pair((HERE/(name+".aim")).read_text("utf8"),HERE)
            for raw,ext in zip(blobs,(".safetensors",".onnx")):
                self.assertEqual(raw,(HERE/(name+ext)).read_bytes(),name)
            self.run_rows(name,[catalog["use13/"+name+".aim"][3]])

    def test_1102_arrival_erasure(self):
        x=[list(struct.pack("<HHHB",1434,1448,arr,q)) for arr in (1476,65535) for q in range(3)]
        self.assertEqual(self.run_rows("odjazd",x),[b"00:08",b"14",b"28",b"00:08",b"14",b"?"])

    def test_111_two_measures_and_unknown(self):
        x=[[16,0,1,58,0,2,4],[6,0,2,210,0,2,4],[1,0,0,210,0,2,4],[16,0,1,58,0,0,4]]
        self.assertEqual(self.run_rows("miary",x),[b"64/8 lyz. = 232/2 g",b"24/8 szkl. = 840/2 g",b"?",b"?"])

    def test_112_explicit_missing_quoted_negated_and_end(self):
        x=[[1,1,0,0,1,4,1],[0,1,0,0,1,4,1],[1,1,1,0,1,4,1],[1,1,0,1,1,4,1],[2,1,0,0,4,4,1]]
        self.assertEqual(self.run_rows("krok",x),[b"2",b"ASK",b"ASK",b"ASK",b"END"])
        self.assertEqual(self.run_rows("podpowiedz",[[1,0,0,0],[0]*4]),[b"0 1 3 0",b"0 1 0 65535"])

    def test_120_wrong_list_id_text_and_disagreement(self):
        row=[2,255,2,1,2,8,0,2,8,0,1]
        xs=[row]
        for i in [7,8,10,1,3]:
            case=row.copy()
            case[i]=1 if i!=10 and i!=3 else 0
            xs.append(case)
        self.assertEqual(self.run_rows("lista",xs),[b"OK",b"CHECK",b"CHECK",b"CHECK",b"ASK",b"ASK"])

    def test_121_every_window_ties_and_missing(self):
        prices=[[1]*24,[254]*24]+[[0 if start<=i<start+12 else 10 for i in range(24)] for start in range(13)]
        out=self.run_rows("okno",prices+[[255]+[5]*23])
        self.assertEqual(out[-1],b"")
        for p,answer in zip(prices,out[:-1]):
            self.assertEqual(struct.unpack("<13H",answer),tuple(sum(p[i:i+12]) for i in range(13)))

    def test_122_undo_restart_and_revocation(self):
        x=[[10,31,done,action,1,1] for done,action in [(0,0),(0,1),(1,2),(0,1),(1,1),(1,0)]]
        self.assertEqual(self.run_rows("cofnij",x),[bytes([n,0]) for n in (10,11,10,11,11,11)])

    def test_130_all_origins_and_replay(self):
        rows=list(product((1,2,255),repeat=3))
        data=[[*votes,c] for votes in rows for c in range(3)]
        result=self.run_rows("talie",data)
        for row,answer in zip(data,result):
            seen=set(row[:3])-{255}
            self.assertEqual(answer,bytes([row[-1] or (next(iter(seen)) if len(seen)==1 else 0)]))
        self.assertEqual(self.run_rows("talie",[[1,2,255,2]]*13000),[b"\2"]*13000)
