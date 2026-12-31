"""Polecenia aim gguf na małym, syntetycznym modelu."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from aim_lang.weights.gguf import read_index
from aim_lang.weights.cli import main
from aim_lang.net.syntax import parse_net
from aim_lang.net.build import build_net
from aim_lang.net.verify import make_session
from tools.gguf_demo24 import demo_bytes


FILTER = "blk.0.ssm_conv1d.weight"


class GGUFCommands(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.model = folder / "wzorzec.gguf"
        self.model.write_bytes(demo_bytes())
        self.archive = folder / "demo.aimgg"
        self.restored = folder / "kopia.gguf"
        self.program = folder / "filtr.aim"

    def invoke(self, action, *args, status=0):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            code = main([action, *map(str, args), "--json"])
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(code, status, out.getvalue())
        result = json.loads(out.getvalue())
        self.assertIs(result["ok"], status == 0)
        if status == 2:
            self.assertTrue(result["error"])
        else:
            self.assertEqual(result["action"], action)
        return result

    def test_discover_rules_and_filters(self):
        result = self.invoke("discover", self.model)
        self.assertEqual((result["tensors"], result["fp32_tensors"]), (4, 3))
        self.assertIs(result["fp32_verified"], True)
        self.assertEqual(result["fp32_values"], 2560)
        self.assertEqual(result["best_rule_exceptions"], 0)
        self.assertEqual(result["best_rule_values"]["-exp(v)"], 512)
        stats = result["filters"]
        self.assertEqual((stats["tested"], stats["skipped"]), (256, 0))
        self.assertEqual((stats["exact"], stats["within_10pct"]), (255, 256))
        delta = stats["patterns"]["delta_1"]
        self.assertEqual(delta["within_10pct"], 65)
        self.assertEqual(delta["best"]["tensor"], FILTER)
        self.assertEqual(delta["best"]["relative_l2"], 0)

    def test_extract_and_run_without_source_model(self):
        result = self.invoke("extract", self.model, "--tensor", FILTER, "--channel", 0,
                             "-o", self.program)
        self.assertEqual(result["pattern"], "delta_1")
        self.assertTrue(result["used_pattern"])
        self.assertTrue(result["weights_identical"])
        self.assertEqual(result["probes_passed"], 6)
        self.assertEqual(result["coefficients"], [1 / 256, 1 / 128, -0.5, 0.5])
        self.model.unlink()
        text = self.program.read_text(encoding="utf-8")
        self.assertIn("vector_f32(", text)
        session = make_session(build_net(parse_net(text), {}))
        # Wkład poprawki to 4/256 + 2/128, samej różnicy to (12 - 6)/2.
        y, = session.run(None, {"x": np.array([[4, 2, 6, 12]], dtype=np.float32)})
        np.testing.assert_array_equal(y, [3.03125])

    def test_pack_verify_and_unpack(self):
        raw = self.model.read_bytes()
        packed = self.invoke("pack", self.model, "--output", self.archive)
        self.assertLess(packed["archive_bytes"], len(raw))
        self.assertEqual(packed["sha256"], sha256(raw).hexdigest())
        self.assertIs(self.invoke("verify", self.archive)["identical"], None)
        verified = self.invoke("verify", self.archive, "--against", self.model)
        self.assertTrue(verified["integrity"])
        self.assertTrue(verified["identical"])
        self.assertIsNone(verified["first_mismatch_byte"])
        self.invoke("unpack", self.archive, "--against", self.model, "-o", self.restored)
        self.assertEqual(self.restored.read_bytes(), raw)

    def test_wrong_reference_distinct_from_corrupt_archive(self):
        self.invoke("pack", self.model, "-o", self.archive)
        other = bytearray(self.model.read_bytes())
        other[-5] ^= 1
        self.model.write_bytes(other)
        report = self.invoke("verify", self.archive, "--against", self.model, status=1)
        self.assertTrue(report["integrity"])
        self.assertFalse(report["identical"])
        self.assertEqual(report["first_mismatch_byte"], len(other) - 5)
        self.invoke("unpack", self.archive, "--against", self.model, "-o", self.restored,
                    status=2)
        self.assertFalse(self.restored.exists())
        self.archive.write_bytes(self.archive.read_bytes()[:-1])
        self.invoke("verify", self.archive, status=2)

    def test_json_for_argument_and_input_errors(self):
        self.invoke("pack", self.model, status=2)
        self.invoke("pack", self.model, "-o", self.archive, "--max-mib", 0, status=2)
        self.invoke("extract", self.model, "--tensor", FILTER, "--channel", 256,
                    "-o", self.program, status=2)
        self.assertFalse(self.archive.exists())
        self.assertFalse(self.program.exists())

    def assert_cli_error(self, argv, expected):
        result = self.invoke(*argv, status=2)
        self.assertEqual(result, {"ok": False, "error": expected})
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            code = main(list(map(str, argv)))
        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), f"aim gguf: {expected}\n")

    def test_missing_file_in_text_and_json(self):
        missing = self.model.with_name("brak pliku.gguf")
        self.invoke("pack", self.model, "-o", self.archive)
        for argv in (["discover", missing], ["verify", self.archive, "--against", missing]):
            with self.subTest(argv=argv):
                self.assert_cli_error(argv, f"Nie znaleziono pliku „{missing}”.")

    def test_directory_instead_of_file_in_text_and_json(self):
        folder = self.model.parent
        self.invoke("pack", self.model, "-o", self.archive)
        for argv in (["discover", folder], ["verify", self.archive, "--against", folder],
                     ["unpack", self.archive, "-o", folder]):
            with self.subTest(argv=argv):
                self.assert_cli_error(argv, f"„{folder}” jest katalogiem. Podaj ścieżkę do pliku.")

    def test_unknown_option_and_pattern_in_text_and_json(self):
        self.assert_cli_error(["discover", self.model, "--js"],
                              "Nieznana opcja lub argument: --js.")
        extract = ["extract", self.model, "--tensor", FILTER, "--channel", 0,
                   "-o", self.program, "--pattern"]
        self.assert_cli_error(extract, "Brak wartości opcji --pattern.")
        self.assert_cli_error(extract + ["delta_99"],
                              "Nieznany wzorzec w opcji --pattern. Listę wzorców wyświetli aim gguf extract --help.")
        self.assertFalse(self.program.exists())

    def test_integer_options_in_text_and_json(self):
        for option, argv in (
                ("--max-mib", ["pack", self.model, "-o", self.archive]),
                ("--channel", ["extract", self.model, "--tensor", FILTER, "-o", self.program])):
            with self.subTest(option=option):
                for args in ([option, "abc"], [f"{option}=1.5"]):
                    self.assert_cli_error(argv + args, f"Opcja {option} wymaga liczby całkowitej.")
                self.assert_cli_error(argv + [option], f"Brak wartości opcji {option}.")
        self.assert_cli_error(["verify", self.archive, "--against"], "Brak wartości opcji --against.")
        self.assert_cli_error(["pack", self.model], "Brakuje wymaganych argumentów: -o/--output.")
        self.assertFalse(self.archive.exists())
        self.assertFalse(self.program.exists())

    def test_skip_nonfinite_and_zero_filters_preserving_channel_numbers(self):
        raw = bytearray(self.model.read_bytes())
        start = next(t.offset for t in read_index(BytesIO(raw)) if t.name == FILTER)
        rows = [(0, -0.0, 0, 0), (1, 2, float("nan"), 4), (float("inf"), 0, 0, 1)]
        for i, row in enumerate(rows):
            struct.pack_into("<4f", raw, start + 16 * i, *row)
        self.model.write_bytes(raw)
        stats = self.invoke("discover", self.model)["filters"]
        self.assertEqual((stats["tested"], stats["skipped"]), (253, 3))
        self.assertEqual(stats["exact"], 253)
        self.assertEqual(stats["patterns"]["delta_1"]["best"]["channel"], 5)
        for i in range(len(rows)):
            with self.subTest(channel=i):
                self.invoke("extract", self.model, "--tensor", FILTER, "--channel", i,
                            "-o", self.program, status=2)
                self.assertFalse(self.program.exists())


if __name__ == "__main__":
    unittest.main()
