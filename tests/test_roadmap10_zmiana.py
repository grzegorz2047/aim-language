"""Nocna zmiana. Wyrocznia sprawdza każdą możliwość na osi dwóch dni."""
from itertools import product
from pathlib import Path
import random
import struct
import unittest

import numpy as np

from aim_lang.records.extensions import Artifact, compile_pair


HERE = Path(__file__).resolve().parents[1] / "examples/roadmap10/zmiana"
WIRE = struct.Struct("<HHHHBB")
NIGHT = (1320, 1800, 1425, 15)


def expected(start, finish, pause_start, clock, day, taken):
    if (start >= 1440 or finish not in range(start+1, start+1440) or pause_start >= 2880
            or clock >= 1440 or day > 2 or taken > 2):
        return "REFUSE"
    # Niezależnie od wzoru modulo w AIM rozważ każdy dzień i obie odpowiedzi.
    answers = {}
    for d, yes in product((0, 1), repeat=2):
        if day not in (2, d) or taken not in (2, yes):
            continue
        if not yes:
            answers[0] = finish - start
        elif start <= pause_start < 1440*d + clock <= finish:
            answers[1] = (pause_start - start) + (finish - (1440*d + clock))
    if not answers:
        return "REFUSE"
    if len(set(answers.values())) == 1:
        return f"OK {next(iter(answers.values()))} min"
    return f"ASK Czy była przerwa? TAK {answers[1]} min, NIE {answers[0]} min"


class ShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.safe, cls.onnx = [Artifact.open(HERE / f"zmiana.{ext}") for ext in ("safetensors", "onnx")]

    def compare(self, cases):
        rows = np.frombuffer(b"".join(WIRE.pack(*r) for r in cases), np.uint8).reshape(-1, 10)
        results = []
        step = min(512, self.safe.limit, self.onnx.limit)
        for start in range(0, len(rows), step):
            batch = rows[start:start+step]
            tensors = self.safe.run(batch)
            for x, y in zip(tensors, self.onnx.run(batch), strict=True):
                np.testing.assert_array_equal(x, y, strict=True)
            out, length, status = tensors
            self.assertFalse(status.any())
            results.extend(bytes(row[:size]).decode("utf-8") for row, size in zip(out, length))
        self.assertEqual(len(results), len(cases))
        for row, text in zip(cases, results):
            self.assertEqual(text, expected(*row), row)
        return results

    def test_artifacts_match_source(self):
        pair = compile_pair((HERE / "zmiana.aim").read_text("utf-8"), HERE)
        for blob, ext in zip(pair, ("safetensors", "onnx")):
            self.assertEqual(blob, (HERE / f"zmiana.{ext}").read_bytes())

    def test_only_ask_if_answers_differ(self):
        result = self.compare([NIGHT+(2, 1), NIGHT+(2, 2), NIGHT+(2, 0), NIGHT+(0, 1),
                               NIGHT+(0, 2), NIGHT+(1, 1)])
        self.assertEqual(result, ["OK 450 min", "ASK Czy była przerwa? TAK 450 min, NIE 480 min",
                                  "OK 480 min", "REFUSE", "OK 480 min", "OK 450 min"])

    def test_every_end_minute_and_flag_for_one_shift(self):
        cases = [NIGHT[:3] + tail for tail in product(range(1440), range(3), range(3))]
        texts = self.compare(cases)
        self.assertEqual(len(texts), 12960)
        # 375 możliwych końców po 23:45 do 06:00, każdy z dokładnym i nieznanym dniem.
        self.assertEqual(sum(r.startswith("ASK") for r in texts), 750)

    def test_boundaries_and_new_shifts(self):
        cases = [(0, 1, 0, 1, 2, 1), (0, 1439, 0, 1439, 0, 2),
                 (1439, 2878, 1440, 1438, 1, 1), (0, 1440, 0, 0, 2, 0),
                 (1440, 1450, 0, 0, 0, 0), (1, 1, 0, 1, 2, 0),
                 (1320, 1800, 1425, 1440, 2, 2), (1320, 1800, 2880, 15, 2, 0),
                 NIGHT+(3, 0), NIGHT+(0, 3), (65535,)*4+(255, 255)]
        rng = random.Random(9010)
        for _ in range(1024):
            start = rng.randrange(1440)
            finish = start + rng.randrange(1, 1440)
            pause = rng.randrange(start, finish)
            clock = rng.randrange(pause+1, finish+1) % 1440
            cases.append((start, finish, pause, clock, rng.randrange(3), rng.randrange(3)))
        self.compare(cases)
