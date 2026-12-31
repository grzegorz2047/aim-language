"""8.3–8.5. Porównania modeli i niezależne reguły edycji."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aim_lang.text.editor import Editor, METHODS, _session, apply_edits, edits
from aim_lang.text.model import MARGIN, PAD, onnx_graph, run
from aim_lang.text.profile import plain
from aim_lang.text.train import build, fit
from examples.roadmap.kontekst import PAIRS


HERE = Path(__file__).resolve().parents[1] / "examples/text9"


class RankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Editor(HERE / "model")
        cls.onnx = Editor(HERE / "model", backend="onnx")

    def test_rebuild_and_training(self):
        source = (HERE / "context.aim").read_text("utf8")
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work) / "copy"
            with self.assertRaises(ValueError):
                build(source.replace("margin 32", "margin 0"), HERE, folder)
            manifest = build(source, HERE, folder)
            self.assertGreater(manifest["report"]["context_examples"], 0)
            for name in manifest["files"]:
                self.assertEqual((HERE/"model"/name).read_bytes(), (folder/name).read_bytes())
            with self.assertRaises(FileExistsError):
                build(source, HERE, folder)
            with self.assertRaises(ValueError):
                fit(["Spotkanie w środę."], ["Spotkanie w srode."])

    def test_public_pairs_and_same_candidates(self):
        counts = {method: 0 for method in METHODS}
        for pair in PAIRS:
            hits = {m: [] for m in METHODS}
            for item in pair:
                expected = item.split("[")[1].split("]")[0]
                text = plain(item.replace("[", "").replace("]", ""))
                predictions = self.base.compare(text)
                self.assertEqual(self.onnx.compare(text), predictions)
                options = None
                for name, rows in predictions.items():
                    row = next(r for r in rows if r["original"] == plain(expected))
                    if options is None:
                        options = row["choices"]
                    self.assertEqual(row["choices"], options)
                    self.assertEqual(row["choices"][0], row["original"])
                    self.assertLessEqual(len(options), 8)
                    self.assertEqual(len(set(options)), len(options))
                    hits[name].append(row["suggestion"] == expected)
            for method in METHODS:
                counts[method] += all(hits[method])
        self.assertGreaterEqual(counts["network"], 10)
        self.assertEqual(counts["ngram"], 12)
        self.assertEqual(counts["no_context"], 0)

    def test_batch_boundaries(self):
        text = ("Dzisiaj pada. " * 512) + "W tej sprawie orzekl sad okregowy."
        last = self.base.scan(text)[-2]
        self.assertEqual(last["suggestion"], "sąd")
        self.assertEqual(self.onnx.scan(text)[-2], last)
        self.assertEqual(self.base.scan("sad")[0]["state"], "REVIEW")
        self.assertEqual(self.base.scan("Fhrmvx")[0]["seen"], 0)
        self.assertEqual(self.base.scan(""), [])

    def test_invalid_ids_nongathering_padding(self):
        n = len(self.base.params["prior"])
        invalid = [[-1]+[0]*11, [n]+[0]*11, [0]*4+[-1]*8, [0]*6+[-1, 3]+[0]*4,
                   [0]*11+[-2], [0]*11+[n], [0]*11+[2**31-1]]
        data = np.asarray(invalid, np.int32)
        for instance in (self.base, self.onnx):
            scores, best, action, status = instance.infer(data)
            self.assertTrue((scores == PAD).all() and (best == 0).all())
            self.assertTrue((action == 2).all() and (status == 1).all())
            for bad in [data.astype(np.int64), data[0:0], data[:, :-1], np.zeros((4097,12), np.int32)]:
                with self.assertRaises(ValueError):
                    instance.infer(bad)

    def test_integer_equivalence_including_bad_weights(self):
        rng = np.random.default_rng(902)
        x = rng.integers(0, 12, size=(1024, 12), dtype=np.int32)
        x[0, :] = 1
        x[0, 4] = 2
        for kind in ("zeros", "maximum", "random"):
            p = {"context": np.zeros((12, 16), np.int8), "spelling": np.zeros((12, 16), np.int8),
                 "prior": np.zeros(12, np.int32)}
            for name in p:
                high = 8192 if name == "prior" else 31
                if kind == "maximum":
                    p[name][1:] = high
                elif kind == "random":
                    p[name][1:] = rng.integers(-high, high+1, size=p[name][1:].shape)
            onnx = _session(onnx_graph(p, "test"))
            result = run(p, x)
            for a, b in zip(result, onnx.run(None, {"input": x}), strict=True):
                np.testing.assert_array_equal(a, b, strict=True)
            if kind == "zeros":
                self.assertTrue((result[2] == 2).all())
            if kind == "maximum":
                self.assertEqual(result[0][0, 0], 4*16*31*31 + 8192)
            p["context"][1, 0] = 32
            with self.assertRaises(ValueError):
                onnx_graph(p, "test")

    def test_margin_and_review(self):
        params = deepcopy(self.base.params)
        x = np.asarray([[0]*4 + [0, 1] + [-1]*6], np.int32)
        for margin, expected in ((0, 2), (MARGIN-1, 2), (MARGIN, 1)):
            params["prior"][1] = margin
            self.assertEqual(run(params, x)[2].item(), expected)
        row = self.base.scan("sad")[0]
        self.assertEqual(row["winner"], "sad")
        self.assertEqual(row["suggestion"], "sad")
        self.assertEqual(row["reason"], "tie")
        with self.assertRaises(ValueError):
            apply_edits("sad", [dict(row, replacement="sąd")])
        self.assertEqual(edits("sad", [dict(row, replacement="sąd")]), "sąd")

    def test_offsets_untrusted_selection_and_protected_text(self):
        text = "🍏 W tej sprawie orzekl sad okregowy. https://example.org/sad"
        rows = self.base.scan(text)
        picks = [dict(r, replacement=r["suggestion"]) for r in rows if r["state"] == "SUGGEST"]
        self.assertEqual(apply_edits(text, []), text)
        self.assertEqual(apply_edits(text, list(reversed(picks))),
                         "🍏 W tej sprawie orzekł sąd okręgowy. https://example.org/sad")
        for bad in (picks + picks, [dict(picks[0], start=1)], [dict(picks[0], replacement="x")],
                    [dict(picks[0], start=len(text.encode())-3, end=len(text.encode()), original="sad",
                          replacement="sąd")]):
            with self.assertRaises(ValueError):
                edits(text, bad)
        with self.assertRaises(ValueError):
            apply_edits(text + ".", picks)
