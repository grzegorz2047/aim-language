from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from aim_lang.learn.diff import compare, expand
from aim_lang.records.extensions import compile_pair
from aim_lang.learn.generations import command, register
from aim_lang.learn.generations_model import CONTROLS, ORDERS, execute, models, simulator, source, verify


def frame(body, fields="h: u16le"):
    return compile_pair(f"record R {{ {fields} }} frame r:R output 1 {{ {body} }}")


class Diff(unittest.TestCase):
    def test_foreign_onnx_identifies_file_and_required_models(self):
        import onnx

        model = frame("emit 1")
        graph = onnx.load_model_from_string(model[1])
        del graph.metadata_props[:]
        with TemporaryDirectory() as work:
            path = Path(work) / "obcy.onnx"
            for kind in (None, "record"):
                if kind:
                    graph.metadata_props.add(key="aim.kind", value=kind)
                path.write_bytes(graph.SerializeToString())
                for left, right in ((path, model), (model, path)):
                    with self.subTest(kind=kind, first=left is path), self.assertRaisesRegex(
                            ValueError, r"obcy\.onnx.*aim diff.*AIM.*record.*frame.*decide"):
                        compare(left, right)

    def test_only_change_in_288_and_limit_in_cli(self):
        old = frame("emit 14")
        new = frame("if r.h == 287 { emit 16 } else { emit 14 }")
        with TemporaryDirectory() as work:
            a, b = Path(work)/"old.onnx", Path(work)/"new.safetensors"
            a.write_bytes(old[1])
            b.write_bytes(new[0])
            parser = ArgumentParser()
            register(parser.add_subparsers(dest="command"))
            for count, code in ((287, 2), (288, 0)):
                with redirect_stdout(StringIO()) as output:
                    rc = command(parser.parse_args(["diff", str(a), str(b), "--limit", str(count),
                                 "--domain", '{"h":[0,288]}', "--deadline", "15", "--json"]))
                self.assertEqual(rc, code)
                result = json.loads(output.getvalue())
                self.assertEqual(result["checked"], count)
                self.assertEqual(result["total"], 288)
                self.assertEqual(result["complete"], count == 288)
                self.assertEqual(result["changed_decisions"], int(count == 288))
            self.assertEqual(next(expand(result))["values"], {"h": 287})

    def test_thirteen_start_times(self):
        a = frame("emit 5", "start:u8")
        b = frame("if r.start >= 10 { emit 6 } else { emit 5 }", "start:u8")
        result = compare(a, b, domain={"start": [0, 13]}, deadline=5)
        self.assertEqual((result["checked"], result["changed_decisions"]), (13, 3))
        self.assertEqual([x["values"]["start"] for x in expand(result)], [10, 11, 12])

    def test_short_report_lossless_across_axes_and_sorted_json(self):
        old = frame("emit 1", "z:u8, a:u8")
        new = frame("if r.z == 4 { emit 2 } else { emit 1 }", "z:u8, a:u8")
        report = compare(old, new, domain={"a": [0, 7], "z": [3, 5]})
        self.assertEqual(len(report["runs"]), 1)
        rebuilt = json.loads(json.dumps(report, sort_keys=True))
        self.assertEqual([row["values"] for row in expand(rebuilt)], [dict(z=4, a=i) for i in range(7)])
        self.assertEqual(report["changed_decisions"], 0)

    def test_decide_catches_lost_tie_with_same_first_choice(self):
        template = ("record R { p:u8? in 0..3 } decide b:R { propose i from 0..2 "
                    "check %s minimize 0 else infeasible }")
        a, b = [compile_pair(template % cond) for cond in ("true", "i == 0 || b.p > 0")]
        report = compare(a, b)
        self.assertEqual((report["total"], report["changed_ties"]), (3, 1))
        row, = expand(report)
        self.assertEqual((row["before"]["choices"], row["after"]["choices"]), ([0, 1], [0]))

    def test_unknown_shortlist_and_refusal(self):
        template = ("record R { cand:[u8;1] } decide b:R { propose i from b.cand limit 1 "
                    "check i < %d minimize i else unknown }")
        r = compare(*(compile_pair(template % n) for n in (1, 2)), domain={"cand[0]": [0, 3]})
        self.assertEqual(r["changed_refusals"], 1)
        self.assertEqual(next(expand(r))["before"]["verdict"], "UNKNOWN")

    def test_invalid_input_status_is_observable(self):
        a = frame("emit 1")
        b = frame("emit 1 / (r.h % 3)")
        report = compare(a, b, domain={"h": [0, 3]})
        self.assertEqual(report["changed_status"], 1)
        self.assertEqual(report["changed_refusals"], 1)

    def test_overbudget_does_not_materialize_domain(self):
        model = frame("emit 1", "x:u16le, y:u16le, z:u16le")
        report = compare(model, model, limit=2)
        self.assertEqual(report["total"], 2**48)
        self.assertEqual(report["last"], (0, 0, 1))
        self.assertFalse(report["complete"])

    def test_rejects_bad_domains_or_types(self):
        a = frame("emit 1")
        for d in ({"h": [0, 0]}, {"x": [0, 2]}, {"h": [0, 65537]}, {"h": [False, 1]}, "order"):
            with self.assertRaises(ValueError):
                compare(a, a, domain=d)
        with self.assertRaises(ValueError):
            compare(a, frame("emit 1", "h:u8"))
        with self.assertRaises(ValueError):
            compare(a, a, limit=0)

    def test_gain_157_to_27_cannot_hide_false_promises(self):
        before, after = [execute(models(compile_pair(source(w))), ORDERS, 1)[:, 0]
                         for w in ((2, 4, 5, 0), (2, 3, 4, 0))]
        report = verify(before, after, [(*x, simulator(x)) for x in CONTROLS])
        self.assertEqual((report["before"], report["after"], report["new_false_yes"]), (157, 27, 2))
        self.assertFalse(report["passes"])
