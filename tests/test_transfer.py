from pathlib import Path
import tempfile
import unittest

import numpy as np
from aim_lang.core.compiler import CompileError, Program, compile_program, compile_source
from aim_lang.core.contracts import Contract
from aim_lang.core.models import export_classifier
from aim_lang.core.runtime import infer, infer_onnx
from aim_lang.core.sparse import output_pair


HERE = Path(__file__).resolve().parents[1] / "examples" / "adaptive"
SOURCE = (HERE / "transfer.aim").read_text("utf8")
DEFS = SOURCE.split("for b in input")[0]


class TransferTests(unittest.TestCase):
    def assert_result(self, src, data, expected):
        for sparse in (True, False):
            w = compile_source(src, base_dir=HERE, layout="sparse" if sparse else "dense",
                               optimize=sparse)
            self.assertEqual(infer(w, data), expected)
            self.assertEqual(infer_onnx(output_pair(w, stream=sparse)[1], data), expected)

    def test_vote_and_threshold(self):
        self.assert_result(SOURCE, bytes([60, 100, 100]), b"010\n011\n111\n")
        self.assert_result(SOURCE.replace("threshold 90", "threshold 100"), b"d", b"010\n")
        self.assert_result(SOURCE.replace("threshold 90", "threshold 0"), b"<", b"011\n")

    def test_teacher_argument_executes_once(self):
        self.assert_result(DEFS + '''
            fn sample() -> u8 { print "X" return 100 }
            teach local from linear(sample()) threshold 90
            print local(100)
        ''', b"", b"X1")

    def test_student_in_shared_ensemble_and_vector(self):
        self.assert_result(DEFS + '''
            ensemble mixed = [linear,local]
            let teach=2 let v:[u8;1]=[100]
            print teach
            print local(100)
            teach local from deep(v) threshold 90
            print local(100) print mixed(100) print deep(100)
        ''', b"", b"20111")

    def test_diagnostics(self):
        for stmt, msg in [
            ("teach local from local(0) threshold 1", "Uczeń"),
            ("ensemble self = [local, linear] teach local from self(0) threshold 5", "Uczeń"),
            ("teach linear from deep(4) threshold 40", "adaptive"),
            ("teach local from mystery(2) threshold 3", "Nauczycielem"),
            ("teach local from reference(0) threshold 101", "threshold"),
            ("teach local from linear(100)", "threshold"),
            ("immutable fn f() {teach local from linear(1) threshold 99}", "immutable"),
        ]:
            with self.subTest(stmt=stmt), self.assertRaisesRegex(CompileError, msg):
                compile_program(Program(DEFS + stmt, HERE), check_only=True)

    def test_incompatible_contract_and_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name, classes, features in [
                ("ok", ("A","B"), ("x",)), ("bad", ("B","A"), ("x",)),
                ("other", ("A","B"), ("z",)), ("wide", ("A","B"), ("x","y")),
                ("missing", None, ("x",))
            ]:
                params = ((np.zeros((2,len(features)), np.float32), np.zeros(2,np.float32)),)
                c = Contract(features, classes) if classes else None
                (d / (name + ".onnx")).write_bytes(export_classifier(params,c)[1])
            for bad in ["bad", "other", "wide", "missing"]:
                src = f'''model teacher from "{bad}.onnx"
                    adaptive model student from "ok.onnx"
                    teach student from teacher(0) threshold 50'''
                with self.subTest(bad=bad), self.assertRaisesRegex(CompileError,"cech"):
                    compile_program(Program(src,d),check_only=True)

    def test_training_contract_must_match(self):
        swapped = SOURCE.replace('["spoczynek", "ruch"]','["ruch", "spoczynek"]', 2)
        with self.assertRaisesRegex(CompileError, "classes"):
            compile_program(Program(swapped, HERE), check_only=True)
