"""AIM 22.1 · Zgoda na konkretną zawartość samodzielnego formularza."""
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from aim_lang.assistant import binding
from aim_lang.assistant import binding_pack as export


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demos" / "dojazd221"
INCLUDE = ("przesylka", "zmiany", "punkt")


def write(path, obj):
    path.write_bytes(json.dumps(obj, ensure_ascii=False).encode())


class PackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for name in ("binding.json", "dojazd.aim", "manifest.json", "zmiany.csv", "punkt.csv", "przesylka.csv"):
            copyfile(DEMO / name, self.folder / name)
        self.source = self.folder / "binding.json"
        self.program = self.folder / "dojazd.aim"
        self.manifest = self.folder / "manifest.json"
        self.output = self.folder / "odbiór.html"

    def files(self):
        return {p.name: p.read_bytes() for p in self.folder.iterdir()}

    def preview(self, **kw):
        return export.pack(self.source, self.output, INCLUDE, preview=True, **kw)

    def save(self, code, **kw):
        return export.pack(self.source, self.output, INCLUDE, confirm=code, **kw)

    def payload(self):
        text = self.output.read_text("utf8")
        match = re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S)
        self.assertIsNotNone(match)
        return json.loads(match[1])

    def test_preview_no_writes_export_without_executing_or_publishing_sample_values(self):
        before = self.files()
        with patch.object(binding, "_run") as run:
            preview = self.preview()
            self.assertRegex(preview["confirm"], r"^[0-9a-f]{24}$")
            self.assertEqual(preview, self.preview())
            self.assertEqual([s["id"] for s in preview["sources"]], sorted(INCLUDE))
            self.assertEqual(before, self.files())
            saved = self.save(preview["confirm"])
            run.assert_not_called()
        self.assertEqual(saved["bytes"], self.output.stat().st_size)
        self.assertEqual(self.files(), before | {self.output.name: self.output.read_bytes()})
        page = self.payload()
        self.assertIsNone(page["stop"])
        self.assertNotIn("confirm", page)
        self.assertEqual(b64decode(page["model"]["wasm"])[:4], b"\x00asm")
        self.assertEqual(page["manifest_sha256"], sha256(self.manifest.read_bytes()).hexdigest())
        self.assertEqual({row["name"] for row in page["layout"] if row["user"]}, {"dojazd", "wyjscie"})
        real = binding.bind(self.source, {"wyjscie": "17:40", "dojazd": "35"}, today=page["built"])
        facts = {"otwarcie", "zamkniecie", "punkt", "termin"}
        self.assertEqual(page["fixed"], {k: real["fields"][k] for k in facts})
        self.assertEqual(page["proof"], {k: real["evidence"][k] for k in facts})
        self.assertEqual(page["proof"]["termin"]["replaced"][0]["by"], ["T2"])
        self.assertEqual(page["proof"]["zamkniecie"]["omitted"][0]["claim_id"], "R2")

    def test_must_select_exact_sources_and_one_approval_mode(self):
        before = self.files()
        for selected in (None, [], INCLUDE[:-1], (*INCLUDE, "punkt"), (*INCLUDE, "inne")):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                export.pack(self.source, self.output, selected, preview=True)
        code = self.preview()["confirm"]
        for opts in ({}, dict(preview=True, confirm=code), dict(confirm=""), dict(confirm="0"*24),
                     dict(confirm=code, title="Inna treść")):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                export.pack(self.source, self.output, INCLUDE, **opts)
        self.assertEqual(self.files(), before)

    def test_old_code_cannot_approve_new_versions_or_a_changed_page(self):
        code = self.preview()["confirm"]
        for file in (self.source, self.manifest, self.program, self.folder / "punkt.csv"):
            with self.subTest(name=file.name):
                old = file.read_bytes()
                file.write_bytes(old + b"\n")
                changed = self.files()
                with self.assertRaises(ValueError):
                    self.save(code)
                self.assertEqual(self.files(), changed)
                file.write_bytes(old)
        with patch.object(export, "TEMPLATE", export.TEMPLATE + "\n"), self.assertRaises(ValueError):
            self.save(code)
        self.assertFalse(self.output.exists())
        # Również poprawna, ponownie podpisana wersja źródła wymaga nowej zgody.
        path = self.folder / "punkt.csv"
        path.write_bytes(path.read_bytes().replace(b"09:00", b"09:30"))
        meta = json.loads(self.manifest.read_bytes())
        next(s for s in meta["sources"] if s["id"] == "punkt")["sha256"] = sha256(path.read_bytes()).hexdigest()
        write(self.manifest, meta)
        with self.assertRaises(ValueError):
            self.save(code)
        self.assertFalse(self.output.exists())
        self.save(self.preview()["confirm"])
        self.assertEqual(self.payload()["fixed"]["otwarcie"]["value"], 570)

    def test_change_during_wasm_compilation_stops_export(self):
        code = self.preview()["confirm"]
        compile_plan = export.compile_plan
        previous = self.manifest.read_bytes()

        def mutate(*args, **kw):
            result = compile_plan(*args, **kw)
            self.manifest.write_bytes(previous + b"\n")
            return result

        with patch.object(export, "compile_plan", mutate), self.assertRaises(ValueError):
            self.save(code)
        self.assertEqual(self.manifest.read_bytes(), previous + b"\n")
        self.assertFalse(self.output.exists())

    def test_never_overwrite_an_existing_file_or_non_html_target(self):
        self.output.write_bytes(b"istniejacy dokument")
        before = self.files()
        code = self.preview()["confirm"]
        with self.assertRaises((ValueError, FileExistsError)):
            self.save(code)
        with self.assertRaises(ValueError):
            export.pack(self.source, self.program, INCLUDE, confirm=code)
        self.assertEqual(self.files(), before)

    def test_private_rows_paths_comments_and_other_scopes_do_not_enter_payload(self):
        # Dokładamy zarówno osobny dokument, jak i niepowiązane dane do używanego źródła.
        meta = json.loads(self.manifest.read_bytes())
        shared = self.folder / "punkt.csv"
        shared.write_bytes(shared.read_bytes() + (
            "D1,inne,otwarcie,Rynek 8,*,,,INNY_ZAKRES,text,\n"
            "D2,miasto,otwarcie,Inna 1,*,,,INNY_PUNKT,text,\n"
            "D3,miasto,zamkniecie,Rynek 8,*,2030-01-01,,INNY_DZIEN,text,\n"
        ).encode())
        included = next(s for s in meta["sources"] if s["id"] == "punkt")
        included.update(sha256=sha256(shared.read_bytes()).hexdigest(), scopes=["miasto", "inne"])
        private = self.folder / "WEWNETRZNY_PLIK.csv"
        private.write_bytes(shared.read_bytes().splitlines()[0] + b"\nS1,inne,otwarcie,Rynek 8,*,,,POZA_PROJEKTEM,text,\n")
        meta["sources"].append(dict(id="TAJNE_ZRODLO", path=private.name, scopes=["inne"], rank=5,
                                    checked="2025-01-01", expires="2099-12-31",
                                    sha256=sha256(private.read_bytes()).hexdigest()))
        write(self.manifest, meta)
        self.program.write_bytes(b"# NOTATKA_AUTORA\n" + self.program.read_bytes())
        with self.assertRaises(ValueError):
            export.pack(self.source, self.output, (*INCLUDE, "TAJNE_ZRODLO"), preview=True)
        title = 'Odbiór </script><script>przyklad()</script>'
        report = self.preview(title=title)
        self.save(report["confirm"], title=title)
        page = self.payload()
        self.assertEqual(page["title"], title)
        self.assertEqual([s["id"] for s in page["sources"]], sorted(INCLUDE))
        html = self.output.read_text("utf8")
        self.assertIn("Content-Security-Policy", html)
        for secret in ("INNY_ZAKRES", "INNY_PUNKT", "INNY_DZIEN", "NOTATKA_AUTORA", "POZA_PROJEKTEM",
                       "WEWNETRZNY_PLIK", "TAJNE_ZRODLO", self.folder.name, title, report["confirm"]):
            self.assertNotIn(secret, html)

    def test_other_program_without_sources_and_without_results(self):
        self.program.write_bytes(b'''record Termin {
            tryb: u8 in 1..=2,
            dni: u16le scale 1 unit "days" in 2.0..=30.0
        }
        frame p: Termin output 1 {
            if p.tryb == 1 && p.dni >= 7.0 { emit 1 }
            else { emit 0 }
        }
        ''')
        cfg = json.loads(self.source.read_bytes())
        cfg.update(item="rezerwacja", fields={
            "tryb": {"user": True, "type": "enum", "values": {"zwykly": 1, "pilny": 2}},
            "dni": {"user": True, "type": "integer"}})
        del cfg["interval"], cfg["results"]
        write(self.source, cfg)
        write(self.manifest, dict(version=19, units={"czas": "days"}, sources=[]))
        report = export.pack(self.source, preview=True)
        self.assertTrue(report["warnings"])
        export.pack(self.source, self.output, confirm=report["confirm"])
        data = self.payload()
        self.assertIsNone(data["stop"])
        self.assertEqual((data["sources"], data["proof"], data["fixed"], data["results"]), ([], {}, {}, {}))
        self.assertEqual(data["model"]["input"], 3)
        self.assertEqual(data["model"]["output"], 1)
        self.assertEqual(data["layout"][0]["values"], {"zwykly": 1, "pilny": 2})
        self.assertEqual((data["layout"][1]["low"], data["layout"][1]["unit"]), (2, "days"))

    def test_refusal_retains_proof_without_inventing_facts(self):
        cfg = json.loads(self.source.read_bytes())
        cfg["item"] = "nieznana"
        write(self.source, cfg)
        report = self.preview()
        self.assertTrue(any("NO_CLAIM" in s for s in report["warnings"]))
        self.save(report["confirm"])
        payload = self.payload()
        self.assertEqual(payload["stop"], {"decision": "ASK", "reason": "NO_CLAIM", "field": "punkt"})
        self.assertEqual(payload["fixed"], {})
        self.assertEqual(list(payload["proof"]), ["punkt"])
        self.assertEqual(payload["proof"]["punkt"]["claims"], [])

    def test_labels_in_preview_are_exactly_the_public_text(self):
        cfg = json.loads(self.source.read_bytes())
        field = cfg["fields"]["wyjscie"]
        for invalid in [None, "", 42, "od\ndo"]:
            field["label"] = invalid
            write(self.source, cfg)
            with self.assertRaisesRegex(ValueError, "label"):
                self.preview()
        field["label"] = "</script><script>window.bad=1</script>"
        write(self.source, cfg)
        preview = self.preview()
        self.save(preview["confirm"])
        data = self.payload()
        for key in ("layout", "fixed", "proof", "results", "stop"):
            self.assertEqual(preview["published"][key], data[key])
        self.assertIn(field["label"], [r["label"] for r in data["layout"]])
        self.assertNotIn(field["label"], self.output.read_text("utf8"))

    def test_missing_and_expired_sources_do_not_export(self):
        meta = json.loads(self.manifest.read_bytes())
        meta["sources"][0]["expires"] = "2025-01-01"
        write(self.manifest, meta)
        (self.folder / "punkt.csv").unlink()
        with self.assertRaises(ValueError) as failure:
            self.preview()
        for value in ("STALE_SOURCE", "UNREAD_SOURCE", "przesylka", "punkt"):
            self.assertIn(value, str(failure.exception))
        self.assertFalse(self.output.exists())

    def test_cli_preview_and_confirm_from_another_directory(self):
        args = [sys.executable, "-X", "utf8", str(ROOT / "aim.py"), "pack", self.source.name,
                "--json", "--title", "Mój dojazd", "-o", self.output.name]
        for source in INCLUDE:
            args.extend(["--include", source])

        def invoke(*extra):
            cmd = subprocess.run([*args, *extra], cwd=self.folder, capture_output=True,
                                 encoding="utf8", timeout=90)
            self.assertEqual(cmd.returncode, 0, cmd.stdout + cmd.stderr)
            return json.loads(cmd.stdout)

        report = invoke("--preview")
        self.assertFalse(self.output.exists())
        saved = invoke("--confirm", report["confirm"])
        self.assertEqual(self.output.stat().st_size, saved["bytes"])
        self.assertEqual(self.payload()["title"], "Mój dojazd")


if __name__ == "__main__":
    unittest.main()
