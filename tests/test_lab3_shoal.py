"""Ławica świateł działa bez ekranu, dostępu do sieci i pobierania danych."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load

from aim_lang.core.compiler import compile_source
from examples.lab3 import build, shoal
from aim_lang.core.runtime import infer


HERE = shoal.HERE
ROOT = HERE.parents[1]
MODEL = HERE / "shoal.frame.onnx"


def oracle(sample):
    x, y, vx, vy, jx, jy, fx, fy = (int(b)-128 for b in sample)

    def value(k):
        a, b = shoal.DIRECTIONS[k]
        jelly = max(0, 112 - abs(jx-10*a) - abs(jy-10*b))
        other = max(0, 28 - abs(fx-2*a) - abs(fy-2*b))
        return (x+vx)*a + (y+vy)*b - 52*jelly - 22*other

    return max(range(8), key=value)


class ShoalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.choose = staticmethod(shoal.controller(MODEL))
        cls.sensors = np.loadtxt(HERE / "sensory.csv", delimiter=",", dtype=np.uint8)

    def test_graphs_match_geometry_on_edges_and_random_rows(self):
        edges = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)*255
        data = np.random.default_rng(42).integers(0, 256, (512, 8), dtype=np.uint8)
        # Remis wszystkich kierunków, deterministyczna pierwsza klasa.
        rows = np.vstack((edges, data, np.array([128]*4+[255]*4, dtype=np.uint8)))
        expected = [oracle(row) for row in rows]
        self.assertEqual(expected[-1], 0)
        np.testing.assert_array_equal(self.choose(rows), expected)
        legacy = shoal.controller(build.specialize(HERE))
        np.testing.assert_array_equal(legacy(rows), expected)

    def test_saved_weights_and_csv(self):
        trained = load((HERE / "rudder.safetensors").read_bytes())
        framed = load((HERE / "shoal.frame.safetensors").read_bytes())
        for key, tensor in load(build.encode()).items():
            np.testing.assert_array_equal(tensor, trained[key])
            if key.startswith("layers."):
                np.testing.assert_array_equal(tensor, framed["model.0." + key])
        self.assertEqual((self.choose(self.sensors)+48).tobytes(), b"04263")
        if importlib.util.find_spec("frame_ir"):
            from aim_lang.frames.ir import run_frames

            output, length, status = run_frames(framed, self.sensors)
            self.assertEqual(output.tobytes(), b"04263")
            self.assertTrue(np.all(length == 1) and np.all(status == 0))

    def test_stream_and_incomplete_tail(self):
        program = (HERE / "shoal.aim").read_text(encoding="utf-8")
        weights = compile_source(program, base_dir=HERE, optimize=True, layout="sparse")
        self.assertEqual(infer(weights, self.sensors.tobytes() + b"\x7f"), b"04263!")

    def test_invalid_sensor_shapes(self):
        for rows in (self.sensors.astype(float), self.sensors[:, 1:], self.sensors[:0],
                     self.sensors[0]):
            with self.assertRaises(ValueError):
                self.choose(rows)

    def test_controlled_win_and_timeout(self):
        sim = shoal.Lagoon(self.choose)
        while not sim.finished:
            sim.advance(auto=True)
        self.assertEqual(sim.done, len(shoal.GOALS))
        self.assertLess(sim.tick, shoal.ROUND)
        self.assertTrue(np.isfinite(sim.pos).all())
        before = sim.pos.copy()
        sim.advance()
        np.testing.assert_array_equal(before, sim.pos)
        sim = shoal.Lagoon(self.choose)
        sim.tick = shoal.ROUND - 1
        sim.advance()
        self.assertTrue(sim.finished)
        self.assertEqual(sim.done, 0)

    def test_measured_comparisons(self):
        for filename in ("results.json", "results-frame.json"):
            data = json.loads((HERE / filename).read_text("utf-8"))
            for case in data["results"]:
                stats = case["methods"]
                c = min(v["median_us"] for k, v in stats.items() if k != "onnx")
                self.assertAlmostEqual(case["ratio"], c / stats["onnx"]["median_us"])
                self.assertEqual(len(stats["onnx"]["rounds_us"]), data["rounds"])
                if case["problem"] == "digits":
                    self.assertEqual(case["correct"], 1701)
                else:
                    self.assertEqual(case["goals"], len(shoal.GOALS))

    @unittest.skipUnless(shutil.which("gcc"), "Próba C wymaga GCC.")
    def test_native_reference_on_synthetic_data(self):
        # Osobny proces zwalnia załadowaną DLL przed usunięciem katalogu w Windows.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report"
            dataset = np.zeros((1797, 65), dtype=int)
            dataset[:, 0] = np.arange(len(dataset)) % 17
            np.savetxt(Path(tmp) / "test.csv", dataset, fmt="%d", delimiter=",", header="dummy")
            subprocess.run([sys.executable, "-X", "utf8", str(HERE / "bench_c.py"),
                            "--dataset", tmp, "--output", str(out), "--rounds", "3"],
                           cwd=ROOT, check=True, stdout=subprocess.PIPE, timeout=90)
            rows = json.loads((out / "results.json").read_text("utf-8"))["results"]
            self.assertEqual(rows[0]["problem"], "frames")
            self.assertIn("direct", rows[-1]["methods"])


if __name__ == "__main__":
    unittest.main()
