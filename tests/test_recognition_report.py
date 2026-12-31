"""AIM 5.8. Próby podmiany czytnika, raportu, regresji i integralności kontroli."""

from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from safetensors.numpy import load, save

from aim_lang.core.models import export_classifier
from aim_lang.recognition.program import Reader, _encode, reader_cli
from aim_lang.recognition.report import RejectedUpdate, audit, dataset, disjoint, report, update
from tests.test_recognition import HERE, linear, simple


class Update58(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = simple()
        self.good = self.root / "digit.safetensors"
        self.good.write_bytes(export_classifier(linear(None))[0])
        self.weak = self.root / "empty.onnx"
        self.weak.write_bytes(export_classifier(linear([0] * 10))[1])
        self.data = self.csv("validation", range(1, 9))

    def csv(self, title, labels):
        path = self.root / f"{title}.csv"
        with path.open("w", encoding="utf-8") as file:
            print("group,label,pixels", file=file)
            for i in labels:
                row = [0] * 128
                row[i] = row[64+10-i] = 16
                print(f"author-{i},{i}{10-i}", " ".join(map(str, row)), sep=",", file=file)
        return path

    def artifact(self, suffix=".safetensors", *, good=False, spec=None, name="program"):
        path = self.root / (name + suffix)
        layers = linear(None if good else [0]*10)
        path.write_bytes(_encode(spec or self.spec, layers, suffix))
        return path

    def test_strict_improvement_and_preserved_program(self):
        for suffix in (".safetensors", ".onnx"):
            current = self.artifact(suffix)
            old = current.read_bytes()
            new = self.root / ("new" + suffix)
            result = update(current, self.good, self.data, new)
            self.assertEqual(result["before"]["correct_matches"], 0)
            self.assertEqual(result["after"]["correct_matches"], 8)
            self.assertTrue(result["warnings"])
            self.assertEqual(audit(current, new, require_change=True)["changed_values"], 10)
            self.assertEqual(current.read_bytes(), old)
            with self.assertRaisesRegex(ValueError, "nowy plik"):
                update(current, self.good, self.data, new)
            with self.assertRaisesRegex(ValueError, "identyczne"):
                audit(current, current, require_change=True)

    def test_no_loss_to_earlier_match_and_no_new_error(self):
        good = self.artifact(good=True)
        dest = self.root / "new.safetensors"
        with self.assertRaises(RejectedUpdate) as exc:
            update(good, self.weak, self.data, dest)
        self.assertEqual(exc.exception.result["regressions"], list(range(8)))
        self.assertFalse(dest.exists())
        weak = self.artifact(name="starter")
        self.data.write_text(self.data.read_text("utf-8").replace("1,19,", "1,-,"), "utf-8")
        with self.assertRaises(RejectedUpdate) as exc:
            update(weak, self.good, self.data, dest)
        self.assertEqual(exc.exception.result["new_errors"], [0])
        self.assertFalse(dest.exists())

    def test_reject_one_record_overlaps_and_duplicates(self):
        weak = self.artifact()
        dest = self.root / "copy.safetensors"
        single = self.csv("one", [1])
        with self.assertRaisesRegex(ValueError, "grup"):
            update(weak, self.good, single, dest)
        with self.assertRaisesRegex(ValueError, "grupy"):
            update(weak, self.good, self.data, dest, training=single)
        single.write_text(single.read_text().replace("author-", "other-"))
        with self.assertRaisesRegex(ValueError, "obraz"):
            disjoint(dataset(single, self.spec), dataset(self.data, self.spec))
        with self.assertRaisesRegex(ValueError, "Powtórzony"):
            dataset(self.csv("dup", [1, 1]), self.spec)
        with self.assertRaisesRegex(ValueError, "reguły"):
            single.write_text(single.read_text().replace(",19,", ",29,"))
            dataset(single, self.spec)
        self.assertFalse(dest.exists())

    def test_audit_rejects_replaced_rule_threshold_and_top(self):
        first = self.artifact()
        for change in (dict(remainder=1), dict(top=9), dict(threshold=1), dict(scale=64), dict(limit=7)):
            other = self.artifact(".onnx", spec=replace(self.spec, **change))
            with self.assertRaisesRegex(ValueError, "regułę"):
                audit(first, other)
        for key in ("rule.table", "rule.prior", "quality.exp", "rank.patterns", "rule.threshold"):
            values = load(first.read_bytes())
            values[key] = np.asarray(values[key] + 1)
            header = int.from_bytes(first.read_bytes()[:8], "little")
            metadata = json.loads(first.read_bytes()[8:8+header])["__metadata__"]
            with self.assertRaisesRegex(ValueError, "reguła"):
                Reader.from_bytes(save(values, metadata=metadata), ".safetensors")
        model = onnx.load(self.artifact(".onnx"))
        node = next(n for n in model.graph.node if n.op_type == "Mod")
        node.op_type = "Div"
        with self.assertRaisesRegex(ValueError, "graf"):
            Reader.from_bytes(model.SerializeToString(), ".onnx")

    def test_cli_json_success_and_rejected_update(self):
        overall = report(HERE / "review.aim", HERE / "demo.csv")
        self.assertEqual((overall["correct_matches"], overall["correct_suggestions"]), (1, 1))
        self.assertEqual(overall["wrong_matches"], 0)
        current = self.artifact(good=True)
        with patch("sys.stdout", new=io.StringIO()) as output:
            result = reader_cli(["update", str(current), str(self.weak), "--validate", str(self.data),
                                 "-o", str(self.root / "fail.safetensors"), "--json"])
            self.assertEqual(result, 1)
            rejected = json.loads(output.getvalue())
            self.assertFalse(rejected["ok"])
            self.assertEqual(len(rejected["regressions"]), 8)
        with patch("sys.stdout", new=io.StringIO()) as output:
            self.assertEqual(reader_cli(["demo", str(HERE / "review.aim"), "--json"]), 0)
            lines = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(lines[1]["status"], "CORRECTED")
            self.assertEqual(lines[1]["output"], "")
            self.assertEqual(lines[1]["suggestion"], "202622")


if __name__ == "__main__":
    unittest.main()
