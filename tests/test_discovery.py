"""Sprawdź odkrywanie testów, błędy wielu plików i raport dla CI."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aim import discover_tests, run_tests


CLI = Path(__file__).resolve().parents[1] / "aim.py"
VALID = 'import "std:text" test "Łódź" { assert remove_spaces("Ł ó d ź") == "Łódź" }'
BROKEN = 'import "std:text" test "adres" { assert remove_spaces("a b") == "a b" }'


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, name, source):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        return path

    def cli(self, *args, code=0):
        result = subprocess.run([sys.executable, "-X", "utf8", CLI, "test", *args],
                                cwd=self.root, capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(result.returncode, code, (result.stdout, result.stderr))
        return result

    def report(self, *args, code=0):
        result = self.cli(*args, "--json", code=code)
        # Na maszynach wirtualnych ONNX Runtime może zgłosić brak identyfikatora PCI.
        # Tylko ten komunikat biblioteki jest niezależny od raportu AIM.
        for line in result.stderr.splitlines():
            self.assertRegex(line, r"\[W:onnxruntime:Default, device_discovery\.cc:\d+ "
                                   r"GetPciBusId\] Skipping pci_bus_id for PCI path")
        report = json.loads(result.stdout)
        self.assertEqual(report["ok"], code == 0)
        self.assertEqual(report["passed"] + report["failed"], report["total"])
        return report

    def test_default_and_explicit_directory_use_sorted_relative_paths(self):
        self.put("z.test.aim", VALID)
        self.put("testy/b.test.aim", VALID)
        self.put("testy/a.test.aim", VALID)
        for folder in (".git", ".venv", "venv", "build", "dist", "node_modules", "__pycache__", "x.egg-info"):
            self.put(f"{folder}/bad.test.aim", BROKEN)
        for path in ("plain.aim", "bad.test.csv", "testy/.copy.test.aim"):
            self.put(path, BROKEN)
        report = self.report()
        self.assertEqual([f["path"] for f in report["files"]],
                         ["testy/a.test.aim", "testy/b.test.aim", "z.test.aim"])
        self.assertEqual(report["total"], 3)
        self.assertEqual(self.cli("testy").stdout, "2/2 zgodne\n")
        self.assertFalse(any(self.root.rglob("*.onnx")))
        self.assertFalse(any(self.root.rglob("*.safetensors")))

    def test_json_error_path_matches_file_field(self):
        self.put("testy/bledy.test.aim", BROKEN)
        report = self.report(code=1)
        file, = report["files"]
        self.assertEqual(file["errors"], report["errors"])
        self.assertTrue(file["errors"][0].startswith(file["path"] + ":"))

    def test_filter_matches_test_names_across_files_in_unicode(self):
        self.put("inne.test.aim", VALID)
        self.put("Łódź.test.aim", BROKEN)
        self.assertEqual(self.cli("-k", "ŁO\u0301D").stdout, "1/1 zgodne\n")
        report = self.report(".", "-k", "nieistniejący", code=1)
        self.assertEqual(report["total"], 0)
        self.assertIn("nieistniejący", report["errors"][0])
        self.cli("-k", " ", code=2)

    def test_empty_tree_missing_path_and_bad_file_are_errors(self):
        empty = self.report(code=1)
        self.assertEqual(empty["files"], [])
        self.assertIn("*.test.aim", empty["errors"][0])
        self.assertIn("brak.aim", self.report("brak.aim", code=1)["errors"][0])
        self.put("dobry.test.aim", VALID)
        self.put("zly.test.aim", "test")
        result = self.cli(code=1)
        self.assertEqual(result.stdout, "")
        self.assertIn("zly.test.aim", result.stderr)
        self.assertIn("Niepowodzenie", result.stderr)

    def test_multiple_failures_and_syntax_error_do_not_hide_later_results(self):
        self.put("a.test.aim", BROKEN)
        self.put("b.test.aim", 'test "urwany" {')
        self.put("c.test.aim", BROKEN)
        self.put("d.test.aim", VALID)
        report = self.report(code=1)
        self.assertEqual((report["passed"], report["failed"]), (1, 2))
        self.assertEqual([f["passed"] for f in report["files"]], [0, 0, 0, 1])
        for name in ("a", "b", "c"):
            self.assertIn(f"{name}.test.aim", "\n".join(report["errors"]))

    def test_explicit_csv_is_separate_from_discovery(self):
        self.put("program.aim", "print input")
        self.put("dane.csv", '"Łódź","Łódź"\n"1","a"\n"2","b"')
        report = self.report("program.aim", "dane.csv", code=1)
        self.assertEqual((report["passed"], report["failed"]), (1, 2))
        self.assertEqual(len(report["errors"]), 2)
        self.cli("program.aim", "dane.csv", "-k", "x", code=2)

    def test_warnings_do_not_pollute_json_or_fail_a_passing_test(self):
        self.put("lib.aim", 'fn echo(n: u8) -> u8 { let tekst = "nigdy" return n }')
        self.put("testy.test.aim", 'import "lib.aim" test "liczba" { assert echo(1) == 1 }')
        report = self.report()
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["warnings"], report["files"][0]["warnings"])
        self.assertIn("lib.aim", report["warnings"][0])

    def test_skip_links_and_windows_junctions_even_for_a_loop(self):
        good = self.put("real.test.aim", VALID)
        link = self.put("linked.test.aim", BROKEN)
        junction = self.put("folder/fake.test.aim", BROKEN).parent
        lstat = Path.lstat

        def metadata(path):
            if path == link:
                return SimpleNamespace(st_mode=stat.S_IFLNK)
            if path == junction:
                return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)
            return lstat(path)

        with patch.object(Path, "lstat", metadata):
            self.assertEqual(discover_tests(self.root), ([good], []))
            self.assertTrue(discover_tests(link)[1])
            self.assertTrue(discover_tests(junction)[1])
        if sys.platform != "win32":
            (self.root / "loop").symlink_to(self.root, target_is_directory=True)
            (self.root / "copy.test.aim").symlink_to(good)
            self.assertEqual(set(discover_tests(self.root)[0]), {good, link, junction / "fake.test.aim"})

    def test_directory_error_does_not_skip_other_files(self):
        good = self.put("real.test.aim", VALID)
        denied = self.put("denied/bad.test.aim", BROKEN).parent
        iterdir = Path.iterdir

        def read(path):
            if path == denied:
                raise PermissionError("Odmowa dostępu do denied")
            return iterdir(path)

        with patch.object(Path, "iterdir", read):
            self.assertEqual(discover_tests(self.root), ([good], ["Odmowa dostępu do denied"]))

    def test_runtime_failure_keeps_json_and_later_files(self):
        self.put("a.test.aim", VALID)
        self.put("b.test.aim", VALID)
        args = SimpleNamespace(source=self.root, cases=None, match=None, json=True)
        output = StringIO()
        results = [RuntimeError("silnik"), (1, 1, [])]
        with patch("program_tests.run_units", side_effect=results), redirect_stdout(output):
            self.assertEqual(run_tests(args), 1)
        report = json.loads(output.getvalue())
        self.assertFalse(report["ok"])
        self.assertIn("RuntimeError", report["errors"][0])
        self.assertEqual(report["files"][1]["passed"], 1)
