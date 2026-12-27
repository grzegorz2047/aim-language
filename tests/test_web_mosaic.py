"""Desktop ↔ browser compatibility. The Playwright round trip is an explicit release test."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from examples.lab5.mosaic import Matcher, Project, SWATCHES, SYMBOLS, counts


NODE = shutil.which("node")
BRIDGE = """
import {readFileSync} from 'node:fs';
import {correct, palette, readProject, serialize, withEdits} from './site/project.mjs';
const request = JSON.parse(readFileSync(0,'utf8'));
const base = readProject(Buffer.from(request.source));
const p = withEdits({...base, original: Uint8Array.from(request.original)},base.edits);
const first = correct(p,0,palette.findIndex(c=>c.symbol===request.symbol));
console.log(JSON.stringify({palette:palette.map(c=>[c.name,c.hex,c.symbol]),
                            project:serialize({...first,level:2})}));
"""


def exchange(test, browser=False, firefox=False):
    model = Matcher()
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "próba.mozaika"
        target = Path(folder) / "wynik.mozaika"
        image = np.random.default_rng(814).integers(0, 256, (27, 40, 3), dtype=np.uint8)
        allowed = [int(i % 5 != 4) for i in range(24)]
        project = Project(model, image, edge=40, level=1, allowed=allowed)
        for cell in ((1, 2), (26, 39)):
            project.correct(cell, 2 if project.original[cell] != 2 else 3)
        project.save(source)
        new_color = 0 if project.original[0, 0] else 1
        data = dict(source=source.read_text(encoding="utf-8"), symbol=SYMBOLS[new_color],
                    original=project.original.ravel().tolist(), inputIds=project.ids.ravel().tolist())
        project.correct((0, 0), new_color)
        project.configure(level=2)
        data["outputIds"] = project.ids.ravel().tolist()
        cmd = [NODE, "--input-type=module", "-e", BRIDGE]
        if browser:
            cmd = [NODE, "site/check-studio.mjs", "--exchange"]
            if firefox:
                cmd.append("--firefox")
        result = subprocess.run(cmd, input=json.dumps(data).encode(), cwd=ROOT, timeout=150,
                                check=True, stdout=subprocess.PIPE)
        response = json.loads(result.stdout)
        if browser:
            test.assertEqual(response["ids"], data["outputIds"])
        else:
            test.assertEqual(response["palette"], [[*swatch, k] for swatch, k in zip(SWATCHES, SYMBOLS)])
        target.write_bytes(response["project"].encode())
        loaded = Project.load(model, target)
        test.assertEqual(loaded.state(), project.state())
        test.assertEqual(len(loaded.edits), 3)
        np.testing.assert_array_equal(loaded.image, image)
        np.testing.assert_array_equal(loaded.ids, project.ids)
        np.testing.assert_array_equal(counts(loaded.ids), counts(project.ids))
        project.save(source)
        test.assertEqual(target.read_bytes(), source.read_bytes())


class WebMosaicTests(unittest.TestCase):
    @unittest.skipUnless(NODE, "Node.js is optional for desktop tests")
    def test_desktop_and_web_project_bytes(self):
        exchange(self)


if __name__ == "__main__":
    if "--browser" in sys.argv:
        parser = argparse.ArgumentParser(description="Check desktop and browser project exchange")
        parser.add_argument("--browser", required=True, action="store_true")
        parser.add_argument("--firefox", action="store_true")
        args = parser.parse_args()
        if not NODE:
            parser.error("Install Node.js and the dependencies in site/")
        exchange(unittest.TestCase(), browser=True, firefox=args.firefox)
        print("Desktop /", "Firefox" if args.firefox else "Chromium",
              "/ desktop OK, 1080 cells in both directions, 3 edits and identical project bytes.")
    else:
        unittest.main()
