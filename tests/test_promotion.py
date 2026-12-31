"""Weryfikacja przenoszenia wag ostatniej warstwy z pliku stanu do nowego programu."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load, save

from aim_lang.core.audit import audit
from aim_lang.core.compiler import compile_source
from aim_lang.core.contracts import Contract
from aim_lang.core.evaluation import embedded
from aim_lang.core.models import export_classifier, load_artifact
from aim_lang.core.promotion import promote
from aim_lang.core.sparse import output_pair
from aim_lang.core.streaming import Stream


DEMO = Path(__file__).resolve().parents[1] / "examples" / "adaptive"
SOURCE = (DEMO / "calibrate.aim").read_text("utf-8")
VALID = DEMO / "validation.csv"


class PromotionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / "state.safetensors"

    def programs(self, source=SOURCE, *, base=DEMO, title="app", layout="sparse"):
        weights = compile_source(source, base_dir=base, layout=layout, optimize=True)
        pair = output_pair(weights, layout, stream=True)
        for ext, raw in zip(("safetensors", "onnx"), pair, strict=True):
            path = self.root / f"{title}.{ext}"
            path.write_bytes(raw)
            yield path

    def teach(self, program, data=(100, 1), *, final=False):
        stream = Stream.open(program)
        stream.feed(bytes(data), final=final)
        stream.save_state(self.state)

    def test_partial_frame_only_transfers_weights_and_preserves_old_program(self):
        for program in self.programs():
            with self.subTest(program=program.name):
                self.teach(program, (100, 1, 200))
                old_program, old_state = program.read_bytes(), self.state.read_bytes()
                report = promote(program, self.state, name="sensor", validation=[VALID], threshold=80)
                new = Path(json.loads(json.dumps(report, allow_nan=False))["output"])
                self.assertEqual(new, self.root / ("app.learned" + program.suffix))
                self.assertEqual(report["audit"], audit(program, new, name="sensor", require_change=True))
                self.assertEqual(report["audit"]["changed_values"], 4)
                row, = report["validation"]
                self.assertEqual((row["before"]["correct"], row["after"]["correct"]), (9, 11))
                self.assertEqual((row["before"]["accepted"], row["after"]["accepted"]), (8, 9))
                self.assertEqual(row["after"]["accepted_errors"], 0)
                self.assertEqual(program.read_bytes(), old_program)
                self.assertEqual(self.state.read_bytes(), old_state)
                self.assertEqual(Stream.open(program).feed(bytes([100, 255]), final=True), b"0\n")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    Stream.open(new).load_state(self.state)
                # Ostatnia niepełna ramka starego strumienia nie trafia do nowego programu.
                self.state.unlink()
                program.unlink()
                self.assertEqual(Stream.open(new).feed(bytes([100, 255]), final=True), b"1\n")

    def test_rejects_each_regression_even_when_other_dataset_passes(self):
        program = next(self.programs())
        self.teach(program)
        data = self.root / "separate.csv"
        for rows, threshold, reason in [
            ("5,0\n84,0", 90, "trafne ogółem"),
            ("5,0\n65,0", 80, "trafne przyjęte"),
            ("5,0\n145,0", 80, "błędne przyjęte"),
            ("65,0", 80, "nie przyjęto"),
            ("255,3", 80, "label"),
        ]:
            with self.subTest(reason=reason):
                data.write_text(f"signal,label\n{rows}\n", encoding="utf-8")
                files = set(self.root.iterdir())
                with self.assertRaisesRegex(ValueError, reason):
                    promote(program, self.state, name="sensor", validation=[VALID, data],
                            threshold=threshold)
                self.assertEqual(set(self.root.iterdir()), files)

    def test_multiple_datasets_with_explicit_output_and_completed_stream(self):
        second = self.root / "second.csv"
        second.write_text("signal,label\n6,0\n108,1\n", encoding="utf-8")
        for program in self.programs(layout="dense"):
            self.teach(program, final=True)
            out = self.root / ("custom" + program.suffix)
            result = promote(program, self.state, name="sensor", validation=[second, VALID],
                             output=out)
            self.assertEqual(result["output"], str(out))
            self.assertEqual([r["csv"] for r in result["validation"]], [str(second), str(VALID)])
            self.assertEqual(Stream.open(out).feed(bytes([100, 255]), final=True), b"1\n")
            old = out.read_bytes()
            with self.assertRaisesRegex(ValueError, "istnieje"):
                promote(program, self.state, name="sensor", validation=[VALID], output=out)
            self.assertEqual(out.read_bytes(), old)

    def test_rejects_unchanged_wrong_program_and_nonfinite_state(self):
        others = self.programs(SOURCE + 'print "!"', title="other")
        for program, other in zip(self.programs(), others, strict=True):
            self.teach(program, (100, 0))
            with self.assertRaisesRegex(ValueError, "Nie zmieniono"):
                promote(program, self.state, name="sensor", validation=[VALID])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                promote(other, self.state, name="sensor", validation=[VALID])
            with safe_open(str(self.state), framework="numpy") as handle:
                metadata = handle.metadata()
            tensors = load(self.state.read_bytes())
            tensors["state"][-1] = np.nan
            self.state.write_bytes(save(tensors, metadata=metadata))
            with self.assertRaisesRegex(ValueError, "wektor stanu"):
                promote(program, self.state, name="sensor", validation=[VALID])
            self.assertFalse(list(self.root.glob("*.learned.*")))

    def test_rejects_missing_validation_bad_threshold_wrong_format_and_unknown_name(self):
        program = next(self.programs())
        self.teach(program)
        for options in ({"validation": []}, {"threshold": -1}, {"threshold": 101},
                        {"threshold": True}, {"name": "unknown"}, {"output": self.root / "x.onnx"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                promote(program, self.state, **({"name": "sensor", "validation": [VALID]} | options))
        self.assertFalse(list(self.root.glob("*.learned.*")))

    def test_two_learners_only_selected_last_layer_is_committed(self):
        spec = Contract(("signal",), ("low", "high"))
        hidden = (np.ones((1, 1), np.float32), np.zeros(1, np.float32))
        head = (np.zeros((2, 1), np.float32), np.array([1, 0], np.float32))
        (self.root / "base.onnx").write_bytes(export_classifier([hidden, head], spec)[1])
        source = """
            adaptive model first from "base.onnx"
            adaptive model second from "base.onnx"
            immutable model constant from "base.onnx"
            print first(100)
            print second(100)
            print constant(100)
            learn first(1) = 1
            learn second(100) = 1
        """
        test = self.root / "heldout.csv"
        test.write_text("signal,label\n2,0\n105,1\n", encoding="utf-8")
        for program in self.programs(source, base=self.root):
            self.teach(program, (), final=True)
            with self.assertRaisesRegex(ValueError, "adaptive"):
                promote(program, self.state, name="constant", validation=[test])
            result = promote(program, self.state, name="second", validation=[test])
            new = result["output"]
            self.assertEqual(Stream.open(new).feed(final=True), b"010")
            _, model, _ = embedded(load_artifact(new), "second")
            self.assertEqual(set(result["audit"]["changed_tensors"]),
                             {model.prefix + "layers.1." + k for k in ("bias", "weight")})
            self.assertEqual(result["validation"][0]["after"]["correct"], 2)

    def test_strict_gate_and_evidence_for_shared_classifier(self):
        import hashlib
        src = SOURCE.replace("let value:", """
            immutable model ref { input 1 output 2 }
            train ref from "factory.csv" {
                epochs 2 learning_rate 0.3 classes ["spoczynek", "ruch"]
            }
            ensemble together = [sensor,ref]
            print together(10)
            let value:""")
        for program in self.programs(src):
            self.teach(program)
            with self.assertRaisesRegex(ValueError, "spadek trafień klasy"):
                promote(program, self.state, name="sensor", validation=VALID, per_class=True)
            subset = self.root / "subset.csv"
            subset.write_text("signal,label\n2,0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "brak przykładów"):
                promote(program, self.state, name="sensor", validation=subset, per_class=True)
            subset.write_text("signal,label\n2,0\n105,1\n", encoding="utf-8")
            result = promote(program, self.state, name="sensor", validation=subset, per_class=True)
            self.assertEqual(result["ensembles"], ["model.0.members"])
            for k, path in (("program", program), ("state", self.state), ("output", Path(result["output"]))):
                self.assertEqual(result["sha256"][k], hashlib.sha256(path.read_bytes()).hexdigest())
