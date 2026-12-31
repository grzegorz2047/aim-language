"""A short-lived change during bind must not mix two revisions in one public page."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from aim_lang.assistant import binding_pack as export
from demos.paczka22.scenarios import DAY, scenario


class PackSnapshotTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        scenario(self.root, 0, 0)
        self.config = self.root / "binding.json"
        self.program = self.root / "odbior.aim"
        self.manifest = self.root / "manifest.json"
        self.output = self.root / "odbior.html"
        self.include = ["paczka", "punkty", "zmiany"]

    @contextmanager
    def swapped(self, replacements):
        originals = {path: path.read_bytes() for path in replacements}
        try:
            for path, alternate in replacements.items():
                self.assertNotEqual(alternate, originals[path])
                path.write_bytes(alternate)
            yield
        finally:
            for path, raw in originals.items():
                path.write_bytes(raw)

    def verify_refusal(self, replacements):
        bind = export.binding.bind
        # The alternate project is valid in isolation. Only its revision is wrong.
        with self.swapped(replacements):
            prepared = bind(self.config, {"przyjazd": "18:15"}, today=DAY, prepare_only=True)
            self.assertEqual(prepared["decision"], "READY")

        def temporary_change(*args, **kwargs):
            # Neither outer capture sees the change.
            with self.swapped(replacements):
                return bind(*args, **kwargs)

        before = {path: path.read_bytes() for path in replacements}
        preview = export.pack(self.config, self.output, self.include, preview=True)
        for options in ({"preview": True}, {"confirm": preview["confirm"]}):
            with self.subTest(stage=next(iter(options))):
                with patch.object(export.binding, "bind", side_effect=temporary_change) as intercepted:
                    with self.assertRaisesRegex(ValueError, "zmieni"):
                        export.pack(self.config, self.output, self.include, **options)
                    intercepted.assert_called_once()
                self.assertFalse(self.output.exists())
                self.assertEqual({path: path.read_bytes() for path in replacements}, before)

    def test_temporarily_replaced_manifest_and_matching_source(self):
        source = self.root / "paczka.csv"
        changed = source.read_bytes().replace(b"19:30", b"20:35")
        data = json.loads(self.manifest.read_bytes())
        packet = next(row for row in data["sources"] if row["id"] == "paczka")
        packet["sha256"] = sha256(changed).hexdigest()
        self.verify_refusal({source: changed, self.manifest: json.dumps(data).encode()})

    def test_temporarily_replaced_program_with_same_layout(self):
        changed = self.program.read_bytes().replace(b"emit 1 ", b"emit 9 ")
        self.verify_refusal({self.program: changed})

    def test_temporarily_changed_config_with_same_scope_and_day(self):
        data = json.loads(self.config.read_bytes())
        data["results"]["1"] = "Inna wersja komunikatu."
        self.verify_refusal({self.config: json.dumps(data).encode()})


if __name__ == "__main__":
    unittest.main()
