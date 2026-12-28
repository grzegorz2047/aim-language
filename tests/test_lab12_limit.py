"""Weryfikacja granic czasu z realnym grafem AIM i niezależnym C."""
import itertools
import json
import random
import shutil
import unittest

from examples.lab12.limit import (HERE,PLAN,C_METHODS,record,cases,oracle,solve,native,
                                   ort_session,run_plan,load_tensors)


def exhaustive(jobs,slot,deadline):
    others=jobs[:slot]+jobs[slot+1:]
    result=0
    for side in itertools.product((0,1),repeat=len(others)):
        a=sum(w for w,x in zip(others,side) if x)
        if a<=deadline:
            result=max(result,min(255,deadline-(sum(others)-a)))
    return result


class LimitTests(unittest.TestCase):
    def test_graph_and_tensor_boundary(self):
        session=ort_session((PLAN/"shop.onnx").read_bytes())
        weights=load_tensors((PLAN/"shop.safetensors").read_bytes())
        def onnx(x):
            return session.run(None,{"input":x})
        def safe(x):
            return run_plan(weights,x)
        for jobs,i,d in (([12,12,8,8,8],0,25),([63,64,127,128],2,128),
                         ([1,255,255],0,255),([1,1],1,65534),([8],0,1),([90,90,90],1,99)):
            row=record(jobs,i,d)
            expected=exhaustive(jobs,i,d)
            self.assertEqual(oracle(row),expected)
            for fn in (onnx,safe):
                for tight in (False,True):
                    answer,calls=solve(row,fn,tight)
                    self.assertEqual(answer,expected)
                    self.assertTrue(1<=calls<=9)
        with self.assertRaises(ValueError):
            solve(row,lambda _:([0],0,0))

    def test_invalid_input(self):
        for args in (([],0,1),([1],-1,5),([256],0,1),([1],0,0),([True],0,2),([2],0,65535)):
            with self.assertRaises(ValueError):
                record(*args)

    @unittest.skipUnless(shutil.which("gcc"),"Brak GCC")
    def test_native_variants(self):
        rng=random.Random(137)
        rows=[record([255]*24,23,d) for d in (1,255,2932,3000,3060,5864,65534)]
        for t in (1,2,4,8,16,32,63,64,65,127,128,191,192,255):
            for d in (1,63,64,65,128,129,255,256,512,1024,1764,3060):
                rows.append(record([t]*20,12,d))
        for _ in range(400):
            times=[rng.randint(1,255) for _ in range(rng.randint(1,24))]
            rows.append(record(times,rng.randrange(len(times)),rng.randint(1,sum(times)+255)))
        for kind in ("home","random","multiples"):
            rows.extend(cases(kind,256,1299))
        expected=bytes(map(oracle,rows))
        with native() as (bind,_):
            for name in C_METHODS:
                self.assertEqual(bind(name,rows)(),expected)
                self.assertEqual(bind(name,[bytes(28)])(),bytes([0]))
                with self.assertRaises(ValueError):
                    bind(name,[b""])

    def test_raw_results(self):
        saved=json.loads((HERE/"final.json").read_bytes())
        for group in saved["groups"]:
            rows=cases(group["name"],saved["records"],group["seed"])
            self.assertEqual(list(map(list,rows)),group["records"])
            self.assertEqual(list(map(oracle,rows)),group["expected"])
            self.assertEqual(group["calls"]["onnx_gcd"],group["calls"]["safe_gcd"])
            for name,stats in group["stats"].items():
                times=sorted(group["samples_us"][name])
                self.assertEqual(len(times),saved["rounds"])
                self.assertEqual(stats["median_us"],times[len(times)//2])
