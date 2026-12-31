"""AIM 2.5 — trwały stan strumienia SafeTensors powiązany z SHA-256 programu."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save

from aim_lang.core.compiler import compile_source
from aim_lang.core.contracts import Contract
from aim_lang.core.models import export_classifier
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.replacement import replace
from aim_lang.core.runtime import infer
from aim_lang.core.streaming import Stream


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def build_pair(self, stem, source, *, base_dir=EXAMPLES, layout="dense", optimize=False):
        weights = compile_source(source, base_dir=base_dir, optimize=optimize, layout=layout)
        safe = self.root / f"{stem}.safetensors"
        graph = self.root / f"{stem}.stream.onnx"
        safe.write_bytes(save(weights))
        graph.write_bytes(export_onnx(weights, stream=True))
        return weights, safe, graph

    def make_state(self, path, state, halted=False, metadata=None, extra=None):
        tensors = {"state": state, "halted": halted}
        if extra:
            tensors.update(extra)
        path.write_bytes(save(tensors, metadata=metadata))
        return path

    def valid_meta(self, stream):
        return {
            "aim.state": "1",
            "aim.program_sha256": stream.program_hash,
            "aim.program_format": stream.program_format,
            "aim.width": str(stream.width),
        }

    def test_pause_save_reopen_resume_dense_and_sparse_in_both_formats(self):
        programs = [
            (
                "indicator",
                (EXAMPLES / "indicator" / "indicator.aim").read_text("utf-8"),
                EXAMPLES / "indicator",
                bytes([30, 210, 50]) * 3 + bytes([230, 32, 55]) * 2
                + bytes([128, 128, 128]) + bytes([230, 32, 55]) * 3 + bytes([230, 32]),
                7,
            ),
            (
                "calc",
                (EXAMPLES / "calc.aim").read_text("utf-8"),
                EXAMPLES,
                bytes([10, 250, 255, 1, 7]),
                3,
            ),
            (
                "parity",
                (EXAMPLES / "parity.aim").read_text("utf-8"),
                EXAMPLES,
                b"1011001",
                4,
            ),
            (
                "sort",
                (EXAMPLES / "sort.aim").read_text("utf-8"),
                EXAMPLES,
                bytes([7, 0, 2, 255, 3, 80, 7, 1]),
                5,
            ),
        ]
        for layout in ("dense", "sparse"):
            for name, source, base_dir, data, cut in programs:
                weights, safe, graph = self.build_pair(
                    f"{name}-{layout}", source, base_dir=base_dir,
                    layout=layout, optimize=layout == "sparse",
                )
                expected = infer(weights, data)
                for program in (safe, graph):
                    with self.subTest(program=name, layout=layout, ext=program.suffix):
                        state_file = self.root / f"{name}-{layout}-{program.suffix[1:]}.state"
                        first_stream = Stream.open(program)
                        out1 = first_stream.feed(data[:cut], final=False)
                        self.assertFalse(first_stream.halted)
                        first_stream.save_state(state_file)

                        second_stream = Stream.open(program)
                        second_stream.load_state(state_file)
                        self.assertFalse(second_stream.halted)
                        out2 = second_stream.feed(data[cut:], final=True)
                        self.assertTrue(second_stream.halted)
                        self.assertEqual(out1 + out2, expected)

                        with safe_open(str(state_file), framework="numpy") as reader:
                            self.assertEqual(reader.metadata()["aim.program_sha256"],
                                             hashlib.sha256(program.read_bytes()).hexdigest())
                            self.assertEqual(reader.metadata()["aim.program_format"],
                                             program.suffix[1:])

    def test_initial_state_before_any_feed_and_shared_session(self):
        weights, safe, graph = self.build_pair("parity-init", (EXAMPLES / "parity.aim").read_text("utf-8"))
        expected = infer(weights, b"101")
        for program in (safe, graph):
            with self.subTest(ext=program.suffix):
                state_file = self.root / f"init-{program.suffix[1:]}.aimstate"
                s = Stream.open(program)
                s.save_state(state_file)
                self.assertEqual(s.feed(b"101", final=True), expected)

                reopened = Stream.open(program)
                reopened.load_state(state_file)
                self.assertFalse(reopened.halted)
                self.assertEqual(reopened.feed(b"101", final=True), expected)

                if program == graph:
                    worker = s.fork()
                    worker.load_state(state_file)
                    self.assertEqual(worker.feed(b"111", final=True), infer(weights, b"111"))

    def test_halted_state_is_preserved_for_final_and_early_stop(self):
        programs = [
            ("hello", (EXAMPLES / "hello.aim").read_text("utf-8"), b"abc", False),
            ("early", 'fn main() { for b in input { print b if b == "x" { return } } }', b"axb", False),
            ("parity-done", (EXAMPLES / "parity.aim").read_text("utf-8"), b"101", True),
        ]
        for name, source, data, final in programs:
            weights, safe, graph = self.build_pair(name, source)
            expected = infer(weights, data)
            for program in (safe, graph):
                with self.subTest(program=name, ext=program.suffix):
                    state_file = self.root / f"{name}-{program.suffix[1:]}.state"
                    s = Stream.open(program)
                    self.assertEqual(s.feed(data, final=final), expected)
                    self.assertTrue(s.halted)
                    s.save_state(state_file)

                    resumed = Stream.open(program)
                    resumed.load_state(state_file)
                    self.assertTrue(resumed.halted)
                    self.assertEqual(resumed.feed(b"111", final=True), b"")

    def test_atomic_overwrite_read_only_target_and_source_protection(self):
        _, _, graph = self.build_pair("atomic", (EXAMPLES / "parity.aim").read_text("utf-8"))
        state_file = self.root / "checkpoint.safetensors"
        s = Stream.open(graph)
        s.feed(b"1")
        s.save_state(state_file)
        original = state_file.read_bytes()

        with self.assertRaisesRegex(ValueError, "nadpisywać"):
            s.save_state(graph)

        os.chmod(state_file, 0o444)
        try:
            s.feed(b"1")
            with self.assertRaises(OSError):
                s.save_state(state_file)
            self.assertEqual(state_file.read_bytes(), original)
            self.assertEqual(list(self.root.glob(".aim-state-*")), [])
        finally:
            os.chmod(state_file, 0o666)

        s.save_state(state_file)
        self.assertNotEqual(state_file.read_bytes(), original)
        resumed = Stream.open(graph)
        resumed.load_state(state_file)
        self.assertEqual(resumed.feed(final=True), b"parzysta")

    def test_failed_stream_cannot_save_but_recovers_via_valid_load_state(self):
        _, safe, graph = self.build_pair(
            "checked",
            'let a: [u8; 1] = [7] for b in input { print a[b] }',
        )
        for program in (safe, graph):
            with self.subTest(ext=program.suffix):
                state_file = self.root / f"good-{program.suffix[1:]}.state"
                s = Stream.open(program)
                self.assertEqual(s.feed(b"\x00"), b"7")
                s.save_state(state_file)
                saved_bytes = state_file.read_bytes()

                with self.assertRaises(ValueError):
                    s.feed(b"\x01")
                self.assertTrue(s.failed)
                with self.assertRaisesRegex(ValueError, "błędzie"):
                    s.save_state(state_file)
                self.assertEqual(state_file.read_bytes(), saved_bytes)

                s.load_state(state_file)
                self.assertFalse(s.failed)
                self.assertEqual(s.feed(b"\x00", final=True), b"7")

    def test_load_failure_leaves_in_memory_stream_unchanged(self):
        _, _, graph = self.build_pair("keep", (EXAMPLES / "parity.aim").read_text("utf-8"))
        s = Stream.open(graph)
        s.feed(b"1")
        bad = self.root / "bad.state"
        bad.write_bytes(b"corrupted")
        with self.assertRaises(ValueError):
            s.load_state(bad)
        self.assertFalse(s.failed)
        self.assertFalse(s.halted)
        self.assertEqual(s.feed(final=True), b"nieparzysta")

    def test_unbound_stream_rejects_save_and_load(self):
        weights, safe, graph = self.build_pair("unbound", 'print "ok"')
        dummy = self.root / "dummy.state"
        for stream in (Stream(weights), Stream(Stream.open(graph).session)):
            with self.assertRaisesRegex(ValueError, "Stream.open"):
                stream.save_state(dummy)
            with self.assertRaisesRegex(ValueError, "Stream.open"):
                stream.load_state(dummy)
        self.assertFalse(dummy.exists())

    def test_state_only_replaces_other_state_files_and_fork_starts_fresh(self):
        _, safe, graph = self.build_pair("fresh", (EXAMPLES / "parity.aim").read_text("utf-8"))
        target = self.root / "other.bin"
        for path in (safe, graph):
            base = Stream.open(path)
            base.feed(b"1")
            fresh = base.fork()
            self.assertEqual(fresh.feed(final=True), b"parzysta")
            self.assertEqual(base.feed(final=True), b"nieparzysta")
            for raw in (b"customer data", save({"x": np.zeros(2)}, metadata={"aim.state": "1"})):
                target.write_bytes(raw)
                with self.assertRaises(ValueError):
                    base.save_state(target)
                self.assertEqual(target.read_bytes(), raw)

    def test_fork_and_manual_shared_session_cannot_overwrite_programs(self):
        _, safe, graph = self.build_pair("protect", 'for b in input { print b }')
        _, other_safe, _ = self.build_pair("other-prog", 'print "x"')
        bin_copy = self.root / "program-copy.bin"
        bin_copy.write_bytes(graph.read_bytes())

        for program in (safe, graph):
            with self.subTest(ext=program.suffix):
                original = program.read_bytes()
                base = Stream.open(program)
                base.feed(b"a")
                worker_fork = base.fork()
                self.assertEqual(worker_fork.feed(b"b"), b"b")
                self.assertEqual(base.feed(b"c", final=True), b"c")
                self.assertFalse(worker_fork.halted)
                with self.assertRaises(ValueError):
                    worker_fork.save_state(program)
                self.assertEqual(program.read_bytes(), original)

                if program == graph:
                    worker_manual = Stream(
                        base.session,
                        program_hash=base.program_hash,
                        program_format=base.program_format,
                    )
                    worker_manual.feed(b"a")
                    with self.assertRaises(ValueError):
                        worker_manual.save_state(program)
                    self.assertEqual(program.read_bytes(), original)
                    with self.assertRaises(ValueError):
                        worker_manual.save_state(bin_copy)
                    self.assertEqual(bin_copy.read_bytes(), original)

                other_original = other_safe.read_bytes()
                with self.assertRaises(ValueError):
                    worker_fork.save_state(other_safe)
                self.assertEqual(other_safe.read_bytes(), other_original)

                state_file = self.root / f"fork-{program.suffix[1:]}.state"
                worker_fork.save_state(state_file)
                resumed = base.fork()
                resumed.load_state(state_file)
                self.assertEqual(resumed.feed(b"d", final=True), b"d")

    def test_mismatched_program_hash_format_and_replaced_weights_rejected(self):
        _, safe_a, onnx_a = self.build_pair("same-a", 'print "a"')
        _, safe_b, onnx_b = self.build_pair("same-b", 'print "b"')
        self.assertEqual(Stream.open(safe_a).width, Stream.open(safe_b).width)
        state_safe_a = self.root / "a-safe.state"
        state_onnx_a = self.root / "a-onnx.state"
        Stream.open(safe_a).save_state(state_safe_a)
        Stream.open(onnx_a).save_state(state_onnx_a)

        with self.assertRaisesRegex(ValueError, "SHA-256"):
            Stream.open(safe_b).load_state(state_safe_a)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            Stream.open(onnx_b).load_state(state_onnx_a)
        with self.assertRaisesRegex(ValueError, "format"):
            Stream.open(onnx_a).load_state(state_safe_a)
        with self.assertRaisesRegex(ValueError, "format"):
            Stream.open(safe_a).load_state(state_onnx_a)

        # Updated classifier weights invalidate previously saved state.
        contract = Contract(("x",), ("zero", "one"))
        old_layers = ((np.array([[1], [0]], np.float32), np.array([0, 0], np.float32)),)
        new_layers = ((np.array([[0], [1]], np.float32), np.array([0, 0], np.float32)),)
        (self.root / "cls_old.onnx").write_bytes(export_classifier(old_layers, contract)[1])
        candidate = self.root / "cls_new.safetensors"
        candidate.write_bytes(export_classifier(new_layers, contract)[0])
        _, _, model_onnx = self.build_pair(
            "cls-prog",
            'model m from "cls_old.onnx"\nfor b in input { print m(b) }',
            base_dir=self.root,
        )
        updated_onnx = replace(model_onnx, "m", candidate)
        state_before = self.root / "before-replace.state"
        Stream.open(model_onnx).save_state(state_before)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            Stream.open(updated_onnx).load_state(state_before)

    def test_invalid_and_tampered_state_files_rejected(self):
        _, safe, graph = self.build_pair("tamper", (EXAMPLES / "parity.aim").read_text("utf-8"))
        stream = Stream.open(safe)
        base_state = np.zeros(stream.width, np.float32)
        base_halted = np.array(False, np.bool_)
        base_meta = self.valid_meta(stream)

        cases = [
            ("nan", base_state.copy(), base_halted, base_meta, None),
            ("pos-inf", base_state.copy(), base_halted, base_meta, None),
            ("neg-inf", base_state.copy(), base_halted, base_meta, None),
            ("empty-state", np.empty(0, np.float32), base_halted, base_meta, None),
            ("short-state", np.zeros(stream.width - 1, np.float32), base_halted, base_meta, None),
            ("2d-state", base_state.reshape(1, -1), base_halted, base_meta, None),
            ("float64-state", base_state.astype(np.float64), base_halted, base_meta, None),
            ("uint8-halted", base_state, np.array(0, np.uint8), base_meta, None),
            ("1d-halted", base_state, np.array([False], np.bool_), base_meta, None),
            ("extra-tensor", base_state, base_halted, base_meta, {"extra": np.zeros(1, np.float32)}),
            ("missing-meta", base_state, base_halted, None, None),
            ("extra-meta", base_state, base_halted, {**base_meta, "x": "1"}, None),
            ("bad-version", base_state, base_halted, {**base_meta, "aim.state": "2"}, None),
            ("bad-width", base_state, base_halted, {**base_meta, "aim.width": str(stream.width + 1)}, None),
        ]
        cases[0][1][0] = np.nan
        cases[1][1][0] = np.inf
        cases[2][1][0] = -np.inf

        for label, state, halted, meta, extra in cases:
            with self.subTest(case=label):
                bad = self.root / f"{label}.state"
                self.make_state(bad, state, halted, meta, extra)
                with self.assertRaises(ValueError):
                    stream.load_state(bad)

        # Missing tensor, missing file, directory, corrupted file, and a program file.
        missing_halted = self.root / "no-halted.state"
        missing_halted.write_bytes(save({"state": base_state}, metadata=base_meta))
        corrupt = self.root / "corrupt.state"
        corrupt.write_bytes(b"not safetensors")
        for target in (missing_halted, corrupt, self.root / "absent.state", self.root, safe, graph):
            with self.subTest(target=target.name):
                with self.assertRaises(ValueError):
                    stream.load_state(target)


if __name__ == "__main__":
    unittest.main()
