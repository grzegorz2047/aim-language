"""Independent enumeration for the two-capacity crate pilot."""

import random
import unittest

from examples.roadmap import crate
from aim_lang.frames.program import FrameProgram


def reference(items, mask):
    selected = [item for bit, item in enumerate(items) if mask & (1 << bit)]
    return tuple(sum(item[i] for item in selected) for i in range(3))


class CratePilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.programs = [FrameProgram(blob, ext)
                        for blob, ext in zip(crate.compile_verifier(), (".safetensors", ".onnx"), strict=True)]

    def test_every_mask_and_proof(self):
        rng = random.Random(603)
        cases = [(crate.ITEMS, 4, 3), ([(1, 1, 9)] * 8, 1, 1),
                 ([(1, 1, 255)] * 8, 255, 255), ([(255, 255, 255)] * 8, 255, 255),
                 (crate.ITEMS, 0, 0)]
        for n in range(9):
            items = [(rng.randint(1, 50), rng.randint(1, 50), rng.randint(1, 255)) for _ in range(n)]
            cases.append((items, 71, 61))
        for items, mass, space in cases:
            masks = range(1 << len(items))
            wanted = []
            valid = []
            for mask in masks:
                kg, litres, points = reference(items, mask)
                if kg <= mass and litres <= space:
                    valid.append((points, -mask, kg, litres))
                    wanted.append(f"{points},{kg},{litres}".encode())
                else:
                    wanted.append(b"-")
            points, neg_mask, kg, litres = max(valid)
            for program in self.programs:
                lines, lengths, status = program.run(crate.payload(items, mass, space, masks))
                self.assertFalse(status.any())
                self.assertEqual([row[:n].tobytes() for row, n in zip(lines, lengths)], wanted)
                self.assertEqual(crate.examine(program, items, mass, space),
                                 dict(verdict="OPTIMAL", checked=len(masks), points=points,
                                      mask=-neg_mask, kg=kg, litres=litres))

    def test_bad_choices_and_incomplete_search(self):
        for program in self.programs:
            for n in range(8):
                rows = crate.payload([(1, 1, 1)] * n, 8, 8, range(256))
                lines, sizes, status = program.run(rows)
                self.assertFalse(status.any())
                for mask in range(256):
                    self.assertEqual(lines[mask, :sizes[mask]].tobytes() == b"!", mask >= (1 << n))
            rows = crate.payload(crate.ITEMS, 4, 3, [0, 0, 8, 7, 6])
            rows[0, 26] = 2
            rows[1, 28] = 255
            lines, sizes, status = program.run(rows)
            self.assertFalse(status.any())
            self.assertEqual([row[:n].tobytes() for row, n in zip(lines, sizes)],
                             [b"!", b"!", b"!", b"-", b"8,4,3"])
            for masks in ([], [7, 8]):
                self.assertEqual(crate.examine(program, crate.ITEMS, 4, 3, masks),
                                 dict(verdict="UNKNOWN", checked=len(masks)))
            self.assertEqual(crate.examine(program, crate.ITEMS, 4, 3, [1] * 8),
                             dict(verdict="FEASIBLE", checked=8, mask=1, kg=4, litres=3, points=7))
            result = crate.examine(program, crate.ITEMS, 4, 3, [1, 6])
            self.assertEqual((result["verdict"], result["points"]), ("FEASIBLE", 8))

    def test_bad_inputs(self):
        for items in ([(1, 2, 3)] * 9, [(2, 0, 3)], [(1, 1, 256)], [(1, 2)], [(1, True, 2)]):
            with self.assertRaises(ValueError):
                crate.examine(self.programs[0], items, 4, 3)
        for mass, space, masks in [(-1, 1, []), (1, 256, [0]), (1, 1, [256]), (1, 1, [-1])]:
            with self.assertRaises(ValueError):
                crate.examine(self.programs[0], [], mass, space, masks)
