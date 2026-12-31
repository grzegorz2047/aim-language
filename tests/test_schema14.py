"""AIM 13.2 — z tego samego rekordu otrzymujemy dane, formularz i typowaną propozycję."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from aim_lang.tools.actions import Action
from aim_lang.records.schema import Question, Schema, _integer_rule, decode, register, run

DEMO = Path(__file__).resolve().parents[1]/"demos"/"grocy"
SOURCE = (DEMO/"dostawa.aim").read_text("utf8")
UNITS = decode((DEMO/"units.json").read_text("utf8"))
PACK = decode((DEMO/"pack.json").read_text("utf8"))


def cli(*args):
    parser = argparse.ArgumentParser()
    register(parser.add_subparsers(dest="command", required=True))
    with redirect_stdout(StringIO()) as out:
        assert run(parser.parse_args(list(map(str, args)))) == 0
    return out.getvalue()


class SchemaTest(unittest.TestCase):
    def setUp(self):
        self.schema = Schema(SOURCE, units=UNITS)

    def test_from_cli_csv_json_same_bytes(self):
        expected = [244, 1, 0]
        self.assertEqual(self.schema.encode(PACK), bytes(expected))
        args = ("schema", DEMO/"dostawa.aim", "--units", DEMO/"units.json")
        self.assertEqual(decode(cli(*args, "--values", "@"+str(DEMO/"pack.json")))["bytes"], expected)
        self.assertEqual(decode(cli(*args, "--csv", DEMO/"dostawa.csv"))["rows"], [expected, expected])
        ask = decode(cli(*args, "--values", "@"+str(DEMO/"unknown.json")))
        self.assertEqual((ask["status"], ask["field"]), ("ASK", "quantity"))
        self.assertNotIn("bytes", ask)
        with TemporaryDirectory() as tmp:
            dst = Path(tmp)/"forma.html"
            cli(*args, "--format", "form", "-o", dst)
            with self.assertRaises(FileExistsError):
                cli(*args, "--format", "gbnf", "-o", dst)
            self.assertEqual(dst.read_text("utf8"), self.schema.form())

    @unittest.skipUnless(shutil.which("node"), "Formularz JS wymaga Node")
    def test_form_runs_the_real_script_and_clears_stale_results(self):
        script = self.schema.form().split("<script>")[1].split("</script>")[0]
        js = r"""
const dom = Object.create(null);
const get = id=>dom[id]??={value:"",textContent:""};
new Function("document",require("fs").readFileSync(0,"utf8"))({getElementById:get});
const rows=[];
for(const [value,unit] of [["1","pack"],["500","g"],["007","g"],["33555","pack"],["1","?"],["","g"],["99999999","g"]]){
    get("q0").value=value; get("u0").value=unit;
    get("record").onsubmit({preventDefault(){}});
    rows.push([get("result").textContent,get("payload").textContent]);
}
console.log(JSON.stringify(rows));"""
        out = subprocess.run(["node", "-e", js], input=script, text=True, encoding="utf-8",
                             capture_output=True, timeout=30, check=True)
        rows = decode(out.stdout)
        for text, payload in rows[:2]:
            self.assertEqual(text, "244 1 0")
            self.assertEqual(self.schema.encode(decode(payload)), bytes((244,1,0)))
        self.assertEqual(decode(rows[0][1]), PACK)
        self.assertEqual(rows[2][0], "7 0 0")
        self.assertEqual(decode(rows[2][1]), dict(quantity=dict(value=7,unit="g")))
        self.assertEqual(self.schema.read_csv("quantity,quantity_unit\n007,g"), [b"\7\0\0"])
        self.assertTrue(all(message and payload == "" for message,payload in rows[3:]))

    def test_no_empty_grammar_or_impossible_unit_in_a_narrow_domain(self):
        source = ("record R { t:u8? in 1..11 } decide r:R "
                  "{ propose i from 0..2 check i + 1 >= r.t minimize i else infeasible }")
        for domain, factor in (("1..11",60),("8..10",6)):
            with self.assertRaises(ValueError):
                Schema(source.replace("1..11",domain),units={"t":dict(base="min",conversions={"h":factor})})
        valid = Schema(source.replace("1..11","0..1"),units={"t":dict(base="min")})
        self.assertEqual(valid.encode(dict(t=dict(value=0,unit="min"))), b"\0")
        self.assertNotIn("()", valid.grammar())

    def test_json_and_grammar_boundaries(self):
        spec = self.schema.json_schema()
        self.assertEqual(spec["required"], ["quantity"])
        self.assertFalse(spec["additionalProperties"])
        opts = [opt["properties"] for opt in spec["properties"]["quantity"]["oneOf"]]
        self.assertEqual({o["unit"]["const"]: o["value"]["maximum"] for o in opts},
                         {"pack":33554, "g":16777215, "kg":16777})
        grammar = self.schema.grammar()
        self.assertIn('"\\"pack\\""', grammar)
        self.assertIn("n1 ::= "+_integer_rule(0, 33554)+"\n", grammar)
        for lo,hi in [(0,255),(11,180),(0,65535),(65530,65537),(0,16777215)]:
            pattern = re.compile(_integer_rule(lo,hi).replace('"','').replace(' ',''))
            for v in {*range(-1,500),hi//2,lo-1,lo,hi-1,hi,hi+1,hi*10}:
                self.assertEqual(bool(pattern.fullmatch(str(v))), lo<=v<=hi)
            for raw in ("","00","02","+1","1.5","3e2"):
                self.assertIsNone(pattern.fullmatch(raw))

    def test_missing_values_unknown_units_bad_counters_and_repeated_fields(self):
        for data in ({}, {"quantity":1}, {"quantity":{"value":1}}, {"quantity":{"value":5,"unit":"oz"}}):
            with self.assertRaises(Question):
                self.schema.encode(data)
        for csv in ("quantity\n1", "quantity,quantity_unit\n1,", "quantity,quantity_unit\n,pack"):
            with self.assertRaises(Question):
                self.schema.read_csv(csv)
        for key in ("quantity","value"):
            with self.assertRaises(ValueError):
                decode('{"%s":1,"%s":2}'%(key,key))
        for value in (True, 1.2, "2", 33555, -1):
            with self.assertRaises(ValueError):
                self.schema.encode({"quantity":dict(value=value,unit="pack")})
        for conversions in ({"g":500},{"pack":True},{"pack":-1},{"x<>":5},{"kg":16777216}):
            with self.assertRaises(ValueError):
                Schema(SOURCE, units={"quantity":dict(base="g",conversions=conversions)})

    def test_nested_arrays_csv_and_u24(self):
        schema = Schema("record R { p:u24le, t:[[u16le;2];2] } frame r:R output 1 { emit 0 }")
        for p in (255,256,65535,65536,16777215):
            values = dict(p=p,t=[[1,2],[3,4]])
            raw = p.to_bytes(3,"little")+b"\1\0\2\0\3\0\4\0"
            self.assertEqual(schema.encode(values), raw)
            self.assertEqual(schema.read_csv(f't,p\n"[[1,2],[3,4]]",{p}'), [raw])
        for bad in (dict(p=16777216,t=values["t"]), dict(p=42,t=[[1],[2]]), dict(values,unknown=0)):
            with self.assertRaises(ValueError):
                schema.encode(bad)
        self.assertEqual(schema.json_schema()["properties"]["t"]["items"]["items"]["maximum"],65535)
        decision = Schema("record R { t:u24le? in 65535..65538 } decide r:R "
                          "{ propose i from 0..2 check i + 65535 >= r.t minimize i else infeasible }")
        self.assertEqual(decision.encode(dict(t=65536)),b"\0\0\1")
        with self.assertRaises(ValueError):
            decision.encode(dict(t=65538))


TIMER = """record R { minutes:u8, slot:u8 }
action start(minutes: 1..=180, slot: 2..=4) changes
frame t:R output 1 { propose start(t.minutes,t.slot) }"""


class ActionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.action = Action(Schema(SOURCE, units=UNITS))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"store.db"

    def count(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT COUNT(*) FROM actions WHERE state='done'").fetchone()[0]

    def test_typed_bounds_guard_is_in_both_graphs(self):
        a = Action(Schema(TIMER))
        rows = np.array([[0,1],[1,1],[1,2],[180,4],[181,4],[180,5]],np.uint8)
        for model in a.models:
            out, length, status = model.run(rows)
            self.assertEqual(out[:,0].tolist(),[2,3,1,1,2,3])
            self.assertTrue((length == 1).all() and not status.any())
        self.assertEqual(a.preview(dict(minutes=7,slot=1))["field"],"slot")
        self.assertEqual(a.preview(dict(minutes=7,slot=2))["args"],dict(minutes=7,slot=2))
        refusal = Action(Schema(TIMER.replace("propose start(t.minutes,t.slot)", "if t.slot == 2 { ask minutes }")))
        self.assertEqual(refusal.preview(dict(minutes=1,slot=4))["status"],"REFUSE")

    def test_neither_emit_nor_swapping_can_forge_proposal(self):
        for old,new in (("t.minutes,t.slot","t.slot,t.minutes"), ("1..=180","1..=256"),
                        ("slot: 2","minutes: 2"), ("output 1","output 2"),
                        ("propose start(t.minutes,t.slot)", "emit 1"),
                        ("propose start(t.minutes,t.slot)", 'print "a"'),
                        ("propose start(t.minutes,t.slot)", "ask unknown")):
            with self.subTest(replacement=new), self.assertRaises(ValueError):
                Schema(TIMER.replace(old,new))

    def test_changed_parameters_or_model_revoke_old_proposal(self):
        variants = ((self.action,dict(quantity=dict(value=500,unit="g"))),
                    (self.action,dict(quantity=dict(value=0,unit="pack"))),
                    (self.action,dict(quantity=dict(value=-1,unit="g"))),
                    (Action(Schema(SOURCE.replace("receive","put"),units=UNITS)),PACK),
                    (Action(Schema(SOURCE,units={"quantity":dict(base="g",conversions={"pack":499})})),PACK))
        for action,changed in variants:
            attempt = self.action.submit(self.path, PACK)["id"]
            with self.assertRaises(ValueError):
                action.submit(self.path, changed, confirm=attempt)
            with self.assertRaises(ValueError):
                self.action.submit(self.path, PACK, confirm=attempt)
        self.assertEqual(self.count(),0)

    def test_questions_cancel_pending_and_never_grant(self):
        attempt = self.action.submit(self.path, PACK)["id"]
        for q in (0,None):
            result = self.action.submit(self.path,dict(quantity=dict(value=q,unit="pack")))
            self.assertEqual(result["status"],"ASK")
            self.assertNotIn("id",result)
        with self.assertRaises(ValueError):
            self.action.submit(self.path,PACK,confirm=attempt)
        self.assertEqual(self.count(),0)

    def test_concurrent_retries_and_restart(self):
        attempt = self.action.submit(self.path, PACK)
        self.assertEqual((attempt["status"],attempt["args"],attempt["units"]),
                         ("PROPOSE",{"quantity":500},{"quantity":"g"}))
        self.assertEqual(self.count(),0)
        def confirm(_):
            return self.action.submit(self.path, PACK, confirm=attempt["id"])
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(confirm, range(2)))
        self.assertEqual(sorted(r["replayed"] for r in results), [False,True])
        self.assertTrue(all(r["status"]=="RECORDED" for r in results))
        args = ("action",DEMO/"dostawa.aim","--state",self.path,"--values","@"+str(DEMO/"pack.json"),
                "--units",DEMO/"units.json","--json","--confirm",attempt["id"])
        self.assertTrue(decode(cli(*args))["replayed"])
        self.assertEqual(self.count(),1)
