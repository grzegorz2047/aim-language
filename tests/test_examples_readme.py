"""Spis przykładów: każdy program i folder ma opis, a linki i pierwsze polecenie działają."""

import re
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


class ExamplesReadmeTests(unittest.TestCase):
    def test_every_example_is_listed_in_both_languages(self):
        expected = {p.name for p in EXAMPLES.glob("*.aim")}
        # Liczą się foldery z plikami, bo zbudowanie strony może zostawić puste.
        expected |= {p.name for p in EXAMPLES.iterdir() if p.name != "__pycache__" and p.is_dir()
                     and any(f.is_file() and "__pycache__" not in f.parts for f in p.rglob("*"))}
        rows = []
        for name in ("README.md", "README.pl.md"):
            text = (EXAMPLES / name).read_text("utf-8")
            links = re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", text)
            missing = [x for x in links if "://" not in x and not (EXAMPLES / x).exists()]
            self.assertEqual(missing, [], name)
            rows.append(re.findall(r"^\| \[[^]]+\]\(([^)]+)\)", text, re.M))
            self.assertEqual({row.split("/")[0] for row in rows[-1]}, expected, name)
        self.assertEqual(*rows)

    def test_first_command_works(self):
        for name in ("README.md", "README.pl.md"):
            command = re.search(r"^aim (run .+)$", (EXAMPLES / name).read_text("utf-8"), re.M)[1].split()
            result = subprocess.run([sys.executable, "-X", "utf8", "aim.py", *command], cwd=ROOT,
                                    capture_output=True, encoding="utf-8", timeout=60)
            self.assertEqual((result.returncode, result.stdout.strip()), (0, "Cześć, Ola!"), result.stderr)


if __name__ == "__main__":
    unittest.main()
