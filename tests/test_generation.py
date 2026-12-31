"""AIM 6.3–6.5. Zastępowalny opis języka, maska budżetu i dwie implementacje."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from safetensors.numpy import save

from aim_lang.frames.program import ort_session
from aim_lang.generation.program import (PARAMS, assemble, compile_generation, decode_generation, generation_dependencies,
                        parse_generation, prepare_generation, run_generation, shapes)
from aim_lang.generation.lab import audit_generation, trace_generation


HERE = Path(__file__).resolve().parents[1] / "examples" / "generation"
SOURCE = (HERE / "notice.aim").read_text("utf-8")
NOTICE = """generate notice(job: digits[6], minutes: u16, nonce: u8)
using uniform max_bytes 40 seed nonce
immutable grammar {
    choose("Numer zlecenia ", "Zlecenie ")
    copy(job)
    choose(". Planowany czas ", ". Czas pracy ")
    copy(minutes)
    literal(" min.")
    end
}"""


def job(minutes=240, seed=0, ident=b"003124"):
    return list(ident) + [minutes % 256, minutes // 256, seed]


def compare(test, pair, rows):
    safe, raw = pair
    ref = run_generation(safe, rows)
    actual = ort_session(raw).run(None, {"input": rows})
    for left, right in zip(ref, actual, strict=True):
        test.assertEqual(left.dtype, right.dtype)
        np.testing.assert_array_equal(left, right)
    return ref


class GenerationTests(unittest.TestCase):
    def test_six_digits_all_seeds_copy_and_exact_decimal_values(self):
        pair = compile_generation(SOURCE, HERE)
        times = [0, 1, 9, 10, 59, 60, 61, 99, 100, 240, 241, 999, 1000, 9999, 10000, 65535]
        rows = np.array([job(t, seed) for seed, t in product(range(16), times)], np.uint8)
        out, lengths, status, path = compare(self, pair, rows)
        self.assertEqual((out.shape, out.dtype), ((len(rows), 128), np.uint8))
        self.assertTrue(np.all(status == 0) and np.all(path == 1))
        for i, t in enumerate(times * 16):
            line = bytes(out[i, :lengths[i]]).decode()
            self.assertIn("003124.", line)
            self.assertIn(f" {t} min.", line)
            self.assertFalse(out[i, lengths[i]:].any())
        seeds = np.array([job(seed=i) for i in range(256)], np.uint8)
        run = prepare_generation(pair[0])
        result = run(seeds)[0]
        self.assertGreater(len(set(map(bytes, result))), 1)
        np.testing.assert_array_equal(run(seeds[::-1])[0], result[::-1])
        np.testing.assert_array_equal(run(seeds[:1])[0], result[:1])
        self.assertEqual(compare(self, pair, rows[:0])[0].shape, (0, 128))
        for wrong in (rows[:, 1:], rows[0], rows.astype(np.int8), b"", []):
            with self.assertRaises(ValueError):
                run(wrong)

    def test_seeded_negative_scores_after_two_budget_exclusions(self):
        source = """generate g(nonce: u8) using uniform max_bytes 1 seed nonce
                    immutable grammar {choose("AA", "BB", "A", "B") end}"""
        g, _ = parse_generation(source)
        weights = {k: np.zeros(shape, np.int64) for k, shape in shapes(g).items()}
        weights["writer.step"][0, 0] = 127
        weights["writer.output"][0, 3:] = [-32, -1]
        # Only A and B fit. Their scores are -4064 and -127. Treating the
        # excluded slots as the peak would give both allowed words equal mass.
        rows = np.arange(256, dtype=np.uint8).reshape(-1, 1)
        out, lengths, status, path = compare(self, assemble(g, weights), rows)
        self.assertEqual(bytes(out[0]), b"B")
        self.assertEqual(set(map(bytes, out)), {b"A", b"B"})
        self.assertTrue((lengths == 1).all() and (status == 0).all() and (path == 1).all())

    def test_remaining_minimum_must_be_reserved_before_sampling(self):
        pair = compile_generation(NOTICE, HERE)
        rows = np.array([job(seed=i) for i in range(256)], np.uint8)
        out, lengths, status, path = compare(self, pair, rows)
        lines = {bytes(row[:n]).decode() for row, n in zip(out, lengths)}
        self.assertEqual(lines, {"Zlecenie 003124. Planowany czas 240 min.",
                                 "Zlecenie 003124. Czas pracy 240 min."})
        self.assertFalse(status.any())
        self.assertTrue(np.all(path == 1))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "short.aim"
            path.write_text(NOTICE, encoding="utf-8")
            trace = trace_generation(path, job())
            self.assertEqual(trace["steps"][0]["minimum"], 36)
            self.assertFalse(trace["steps"][1]["options"][0]["allowed"])

    def test_grammar_is_generic_ties_and_multibyte_limits(self):
        src = """generate x(a: digits[2], b: u16, c: u16) using uniform max_bytes 12 greedy
                 immutable grammar {choose("Ż", "A") copy(c) literal(" ") copy(a)
                 choose("→") copy(b) end}"""
        rows = np.array([[48, 57, 0, 0, 3, 0], [48, 57, 255, 255, 19, 0]], np.uint8)
        out, lengths, status, path = compare(self, compile_generation(src, HERE), rows)
        self.assertEqual(bytes(out[0, :lengths[0]]).decode(), "Ż3 09→0")
        self.assertEqual(status.tolist(), [0, 2])
        self.assertEqual(path.tolist(), [1, 0])
        self.assertEqual(lengths[1], 0)
        self.assertFalse(out[1].any())
        for size, line in ((10, "Ż3 09→0"), (9, "A3 09→0"), (8, "")):
            pair = compile_generation(src.replace("12 greedy", f"{size} greedy"), HERE)
            out, length, _, _ = compare(self, pair, rows[:1])
            self.assertEqual(bytes(out[0, :length[0]]).decode(), line)

    def test_invalid_id_cannot_be_quoted_even_by_fallback(self):
        src = NOTICE.replace("40 seed", "22 seed") + """
            else template {copy(job) literal(" ") copy(minutes) literal(" min.") end}"""
        rows = [job()]
        for i, value in product(range(6), [0, 10, 32, 46, 47, 58, 65, 255]):
            bad = job()
            bad[i] = value
            rows.append(bad)
        out, lengths, status, path = compare(self, compile_generation(src, HERE), np.array(rows, np.uint8))
        self.assertEqual(bytes(out[0, :lengths[0]]), b"003124 240 min.")
        self.assertEqual(path[0], 2)
        self.assertTrue(np.all(status[1:] == 1))
        self.assertFalse(out[1:].any() or lengths[1:].any() or path[1:].any())

    def test_corrupt_scores_fallback_or_error_never_overflow(self):
        for source, expected in ((SOURCE, (0, 2)), (SOURCE.split("else template")[0], (3, 0))):
            safe, raw = compile_generation(source, HERE)
            g, weights = decode_generation(safe)
            weights[PARAMS[-1]][0] = np.iinfo(np.int64).min
            altered = save(weights, metadata=g.meta())
            graph = onnx.load_model_from_string(raw)
            bias = next(t for t in graph.graph.initializer if t.name == PARAMS[-1])
            bias.CopyFrom(onnx.numpy_helper.from_array(weights[PARAMS[-1]], bias.name))
            out, length, status, path = compare(self, (altered, graph.SerializeToString()),
                                                np.array([job()], np.uint8))
            self.assertEqual((status[0], path[0]), expected)
            self.assertEqual(bool(length[0]), bool(expected[1]))
            self.assertFalse(out[0, length[0]:].any())
            with self.assertRaises(ValueError):
                assemble(g, weights)

    def test_compiler_diagnostics_and_dependency(self):
        self.assertEqual(generation_dependencies(SOURCE, HERE), (HERE / "writer.safetensors",))
        self.assertEqual(generation_dependencies(NOTICE, HERE), ())
        for old, new in (("digits[6]", "digits[0]"), ("digits[6]", "digits[33]"),
                         ("immutable ", ""), ("end", ""), ("end", 'end literal("x")'),
                         ("copy(job)", "copy(nonce)"), ("copy(job)", "copy(job) copy(job)"),
                         ("copy(job)", ""), ("40 seed", "257 seed"), ("40 seed", "0 seed"),
                         ("seed nonce", "seed job"), ("seed nonce", "greedy"),
                         ('"Zlecenie "', '""'), ('"Zlecenie "', '"Numer zlecenia "'),
                         ('"Zlecenie "', '"\\n"'), ('"Zlecenie "', '"\\ud800"'),
                         ('"Zlecenie "', '"' + 'ą'*129 + '"')):
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                compile_generation(NOTICE.replace(old, new), HERE)
        for block in ("""else template { choose("a") end }""", "else template {copy(job) end}",
                      "else template {end}", "garbage"):
            with self.assertRaises(ValueError):
                compile_generation(NOTICE + block, HERE)

    def test_standalone_loop_and_prefixed_composition(self):
        raw = (HERE / "notice.onnx").read_bytes()
        model = onnx.load_model_from_string(raw)
        self.assertTrue(any(op.op_type == "Loop" for op in model.graph.node))
        self.assertEqual({imp.domain for imp in model.opset_import}, {""})
        placed = onnx.compose.add_prefix(model, "ticket.")
        onnx.checker.check_model(placed, full_check=True)
        session = ort_session(placed.SerializeToString())
        rows = np.array([job(seed=9)], np.uint8)
        result = session.run(None, {"ticket.input": rows})
        self.assertEqual(bytes(result[0][0, :result[1][0]]).decode(),
                         "Przyjęliśmy zlecenie 003124. Druk potrwa 240 min. Zachowaj potwierdzenie.")

    def test_audit_covers_rules_fallback_score_tables_and_loop(self):
        reference = HERE / "notice.safetensors"
        self.assertTrue(audit_generation(reference, HERE / "notice.onnx")["ok"])
        with self.assertRaisesRegex(ValueError, "nie zmieniły"):
            audit_generation(reference, HERE / "notice.onnx", require_change=True)
        g, _ = decode_generation(reference.read_bytes())
        weights = {k: np.zeros(shape, np.int64) for k, shape in shapes(g).items()}
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "copy.onnx"
            candidate.write_bytes(assemble(g, weights)[1])
            self.assertTrue(audit_generation(reference, candidate, require_change=True)["changed"])
            for altered in (replace(g, limit=127), replace(g, template=()),
                            replace(g, rules=(*g.rules, ("literal", "!")))):
                candidate.write_bytes(assemble(altered, weights)[1])
                with self.assertRaisesRegex(ValueError, "immutable"):
                    audit_generation(reference, candidate)
            graph = onnx.load_model_from_string(assemble(g, weights)[1])
            loop = next(n for n in graph.graph.node if n.op_type == "Loop")
            loop.attribute[0].g.node[0].op_type = "Identity"
            candidate.write_bytes(graph.SerializeToString())
            with self.assertRaisesRegex(ValueError, "poza wagami"):
                audit_generation(reference, candidate)


if __name__ == "__main__":
    unittest.main()
