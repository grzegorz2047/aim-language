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

    def test_bad_csv_is_visible_without_running_it_even_with_filter(self):
        self.put("sklep/suma.test.aim", VALID)
        for path in ("taryfy.aim", "wysylka.aim", "wysylka.test.csv"):
            source = (CLI.parent / "demos" / "jezyk181" / path).read_text(encoding="utf-8")
            self.put("sklep/" + path, source.replace('"950 gr"', '"951 gr"') if path.endswith(".csv") else source)

        report = self.report("sklep")
        self.assertEqual((report["passed"], report["total"], report["warnings"]), (1, 1, []))
        entry, = report["skipped"]
        self.assertEqual(entry["kind"], "csv")
        self.assertEqual(entry["path"], "sklep/wysylka.test.csv")
        self.assertEqual(entry["args"], ["aim", "test", "sklep/wysylka.aim", entry["path"]])
        self.assertEqual(self.report("sklep", "-k", "ŁÓDŹ")["skipped"], [entry])
        self.assertEqual(self.report("sklep", "-k", "brak", code=1)["skipped"], [entry])
        text = self.cli("sklep")
        self.assertEqual(text.stdout, "1/1 zgodne, pominięte zestawy: 1\n")
        self.assertIn(" ".join(entry["args"]), text.stderr)
        failure = self.report(*entry["args"][2:], code=1)
        self.assertEqual((failure["passed"], failure["total"], failure["skipped"]), (4, 5, []))

    def test_overlapping_folders_empty_roots_and_explicit_files(self):
        self.put("a/dobry.test.aim", VALID)
        self.put("b/bez-programu.TEST.CSV", '"A","A"')
        self.put("b/bez-programu.aim/kopia.txt", "")
        for name in (".ukryty", "dist", "build", ".venv", "venv", "node_modules", "__pycache__", "x.egg-info"):
            self.put(name + "/ukryty.test.csv", "")
        entry, = self.report(".", str(self.root), "a")["skipped"]
        self.assertIsNone(entry["args"])
        self.assertIn("bez-programu.aim", entry["reason"])
        self.assertEqual(self.report("b", code=1)["skipped"], [entry])
        mixed = self.report("b", "a", code=1)
        self.assertEqual((mixed["total"], mixed["skipped"]), (1, [entry]))
        self.assertEqual(self.report("a/dobry.test.aim")["skipped"], [])

    def test_args_are_argv_relative_to_invocation_not_scan_root(self):
        self.put("-k & Łódź/a.test.aim", VALID)
        self.put("-k & Łódź/x.aim", "print input")
        self.put("-k & Łódź/x.test.csv", '"Łódź","Łódź"')
        args = self.report()["skipped"][0]["args"]
        self.assertEqual(args, ["aim", "test", "./-k & Łódź/x.aim", "./-k & Łódź/x.test.csv"])
        self.assertEqual(self.report(*args[2:])["passed"], 1)
        below = self.root / "praca"
        below.mkdir()
        result = subprocess.run([sys.executable, "-X", "utf8", CLI, "test", "..", "--json"],
                                cwd=below, capture_output=True, encoding="utf-8", check=True, timeout=60)
        nested = json.loads(result.stdout)["skipped"][0]["args"]
        self.assertEqual(nested[2:], ["../-k & Łódź/x.aim", "../-k & Łódź/x.test.csv"])

    def test_assistant_needs_conversations_and_binding_needs_cases(self):
        self.put("ok.test.aim", VALID)
        self.put("pomoc.aim", "\ufeff# wstęp\n\nassistant Doradca {}")
        self.put("pomoc.test.csv", "")
        self.put("rozmowy.json", "{}")
        self.put("binding.json", (CLI.parent / "demos/paczka22/binding.json").read_text(encoding="utf-8"))
        report = self.report()
        csv, = report["skipped"]
        self.assertIn("assistant", csv["reason"])
        self.assertIsNone(csv["args"])
        binding, assistant = report["hints"]
        self.assertEqual(binding["args"], ["aim", "bind", "binding.json", "--check"])
        self.assertEqual(assistant["kind"], "assistant")
        self.assertIsNone(assistant["args"])
        self.assertIn("ROZMOWY.json", self.cli().stderr)
        explicit = self.report("ok.test.aim")
        self.assertEqual((explicit["skipped"], explicit["hints"]), ([], []))

    def test_limit_for_automatic_reads_including_one_long_line(self):
        self.put("ok.test.aim", VALID)
        # Zawartość źródeł nie jest kompilowana przy zbieraniu podpowiedzi.
        for stem in ("duzy", "sam"):
            with self.put(stem + ".aim", "").open("wb") as stream:
                stream.truncate(150_000_000)
        self.put("duzy.test.csv", "")
        result = self.report()
        self.assertEqual((result["passed"], result["total"]), (1, 1))
        self.assertEqual([x["path"] for x in result["skipped"]], ["duzy.test.csv"])
        self.assertEqual([x["path"] for x in result["hints"]], ["sam.aim"])
        for entry in result["skipped"] + result["hints"]:
            self.assertIn("1 MiB", entry["reason"])
            self.assertIsNone(entry["args"])

    def test_no_pasteable_cmd_metacharacters_and_no_raw_control_codes(self):
        from contextlib import redirect_stderr
        from aim_lang.assistant.discovery import print_suggestions

        for char in "&|<>^%!()":
            path = "moj" + char + "plik.aim"
            row = dict(kind="csv", path=path, args=["aim", "test", path, "dane.test.csv"], reason="CSV")
            text = StringIO()
            with patch("aim_lang.assistant.discovery.os.name", "nt"), redirect_stderr(text):
                print_suggestions([row], [])
            self.assertIn("aim.cmd", text.getvalue())
            self.assertNotIn("aim test ", text.getvalue())
            self.assertEqual(row["args"][2], path)
        self.put("ok.test.aim", VALID)
        self.put("a\u009b\u202e.test.csv", "")
        terminal = self.cli().stderr
        self.assertNotIn("\u009b", terminal)
        self.assertNotIn("\u202e", terminal)

    def test_unreadable_source_and_unit_filename_are_distinguished(self):
        from aim_lang.assistant.discovery import additional_tests
        paths = {p: p for p in map(Path, ("a.aim", "a.test.csv", "x.test.aim", "x.test.test.csv"))}
        with patch("aim_lang.assistant.sources._read", side_effect=PermissionError("odmowa")):
            skipped, hints = additional_tests(paths)
        self.assertEqual(hints, [])
        self.assertIsNone(skipped[0]["args"])
        self.assertIn("odmowa", skipped[0]["reason"])
        self.assertIsNone(skipped[1]["args"])
        self.assertIn("jednostkowych", skipped[1]["reason"])

    def test_powershell_quotes_unusual_filenames(self):
        from aim_lang.assistant.discovery import _quote
        with patch("aim_lang.assistant.discovery.os.name", "nt"):
            self.assertEqual(_quote("zestaw/test.aim"), "zestaw/test.aim")
            self.assertEqual(_quote("@x.aim"), "'@x.aim'")
            for mark in "'\u2018\u2019\u201a\u201b":
                self.assertEqual(_quote(f"a{mark}b.aim"), f"'a{mark}{mark}b.aim'")

    def test_invalid_binding_and_cases_never_suggest_a_broken_command(self):
        self.put("ok.test.aim", VALID)
        original = (CLI.parent / "demos/dojazd221/binding.json").read_text(encoding="utf-8")
        for i, patch_ in enumerate(({"program": None}, {"fields": []}, {"manifest": 2},
                                    {"fields": {"x": None}}, {"program": "../obcy.aim"})):
            bad = json.dumps({**json.loads(original), **patch_})
            for folder in (f"sam{i}", f"para{i}"):
                self.put(folder + "/binding.json", bad)
            self.put(f"para{i}/przypadki.json", '{"tests":[null]}')
        self.put("dane/binding.json", original)
        self.put("dane/przypadki.json", '{"tests":[null]}')
        report = self.report()
        self.assertEqual((report["passed"], report["total"], report["errors"]), (1, 1, []))
        self.assertEqual((len(report["skipped"]), len(report["hints"])), (6, 5))
        for item in report["skipped"] + report["hints"]:
            self.assertEqual(item["kind"], "binding")
            self.assertIsNone(item["args"])
            self.assertTrue(item["reason"])
        self.assertIn("Test 1", report["skipped"][0]["reason"])

    def test_cycles_require_no_inferred_json_order_or_access_to_the_program(self):
        demo = CLI.parent / "demos/dojazd221"
        self.put("ok.test.aim", VALID)
        cases = (demo / "przypadki.json").read_text(encoding="utf-8")
        for key in ("via", "when"):
            for name in ("petla", "para", "poprawny"):
                cfg = json.loads((demo / "binding.json").read_bytes())
                fields = cfg["fields"]
                if name == "petla":
                    fields["punkt"][key] = "punkt"
                elif name == "para":
                    other = "when" if key == "via" else "via"
                    fields["drugi"] = {**fields["punkt"], other: "punkt"}
                    fields["punkt"][key] = "drugi"
                else:
                    cfg["fields"] = dict(reversed(fields.items()))
                self.put(f"{key}/{name}/binding.json", json.dumps(cfg))
                if key == "via":
                    self.put(f"{key}/{name}/przypadki.json", cases)
        report = self.report()
        for entries in (report["skipped"], report["hints"]):
            self.assertEqual(len(entries), 3)
            for entry in entries:
                if "poprawny" in entry["path"]:
                    self.assertIsNotNone(entry["args"])
                else:
                    self.assertIsNone(entry["args"])
                    self.assertIn("Cykl zależności via/when", entry["reason"])
                    self.assertIn("punkt", entry["reason"])

    def test_bad_neighbors_and_links_do_not_interfere_with_units(self):
        self.put("ok.test.aim", VALID)
        for i, body in enumerate(("{", "null", "[]", "{}", '{"version":22,"version":22}')):
            self.put(f"x{i}/binding.json", body)
            self.put(f"x{i}/przypadki.json", "{}")
        self.put("binding.json", (CLI.parent / "demos/dojazd221/binding.json").read_text(encoding="utf-8"))
        self.put("przypadki.json", "{")
        self.put("bad.aim", "").write_bytes(b"\xff")
        self.put("bad.test.csv", "")
        if sys.platform != "win32":
            (self.root / "link.test.csv").symlink_to("bad.test.csv")
            (self.root / "link.aim").symlink_to("bad.aim")
            (self.root / "dane.aim").symlink_to("ok.test.aim")
            self.put("dane.test.csv", "")
        report = self.report()
        self.assertEqual((report["passed"], report["hints"]), (1, []))
        self.assertEqual(len(report["skipped"]), 7 if sys.platform == "win32" else 8)
        for entry in report["skipped"]:
            self.assertTrue(entry["reason"])
            self.assertIsNone(entry["args"])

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
        with patch("aim_lang.core.program_tests.run_units", side_effect=results), redirect_stdout(output):
            self.assertEqual(run_tests(args), 1)
        report = json.loads(output.getvalue())
        self.assertFalse(report["ok"])
        self.assertIn("RuntimeError", report["errors"][0])
        self.assertEqual(report["files"][1]["passed"], 1)
