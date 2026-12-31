"""Portable-model feasibility test for the AIM 8 proposal. Run from the repository."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from aim_lang.records.extensions import Artifact, FORMATS
from examples.lab5.mosaic import records
from examples.lab6.organizer import Organizer
from aim_lang.planning.planner import encode_jobs

NOTES = ("Zamów wodę do piątku.", "Czy to jest gotowe?", "Środa o 09:00.",
         "S\u0301roda o 09:00.", "Termin 28:99", "Spotkanie 9:15Ł", "Sala Ł12:30", "O ١:٣٠.",
         "O ١:3٠.", "Sala 12:30_1", "Dzień 9:15.", "Wpis 1.09ł", "(1.09.2025)",
         "_1.09", "Termin 9:15s\u0301", "Termin 23:59!", "Pora Ⅲ12:30", "📅12:30")
EXPECTED_TIMES = (1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1)


def cases():
    def order(jobs, limit, number=b"003124"):
        data = number + b"\x09" + encode_jobs(jobs, limit)
        return np.frombuffer(data, np.uint8)

    rng = np.random.default_rng(72)
    pixels = rng.integers(0, 256, (42, 56, 3), dtype=np.uint8)
    invalid = records(pixels[:1, :3])
    invalid[1, 6:] = 0
    return {
        "pipeline/ticket": [order([3,3,2,2,2], 8), order([3,3,2,2,2], 5), order([], None),
                            order([1], 65534), order([255]*24, None), order([1], None, b"00000A")],
        "lab5/mosaic": [records(pixels, 2), records(pixels[:1, :1], 0, (0,)*23 + (1,)), invalid]
    }


def digest(output):
    """Compare dtype and shape as well as every byte of the little-endian port."""
    little = np.asarray(output, dtype=output.dtype.newbyteorder("<"))
    return [output.dtype.name, list(output.shape), hashlib.sha256(little.tobytes()).hexdigest()]


def inputs():
    models = []
    for stem, batches in cases().items():
        a, b = [Artifact.open(ROOT / "examples" / (stem + ext)) for ext in FORMATS]
        rows = []
        for batch in batches:
            expected = list(map(digest, a.run(batch)))
            if list(map(digest, b.run(batch))) != expected:
                raise ValueError(f"{stem} — niezgodność ONNX i SafeTensors.")
            rows.append(dict(values=batch.flatten().tolist(), shape=list(batch.shape), ports=expected))
        models.append(dict(stem=stem, rows=rows))
    labels = ["Informacja", "Zadanie", "Decyzja", "Pytanie"]
    notes = Organizer().process("\n".join(NOTES), sentences=False)
    if tuple(n.timed for n in notes) != EXPECTED_TIMES:
        raise ValueError("Oznaczenia czasu w Pythonie nie pasują do wzorca kontrolnego.")
    return dict(models=models, notes=[dict(text=n.text, label=labels[n.label], timed=n.timed) for n in notes])


if __name__ == "__main__":
    result = subprocess.run(["node", str(HERE / "porty.mjs")], cwd=ROOT, timeout=120,
                            input=json.dumps(inputs()).encode("utf8"))
    raise SystemExit(result.returncode)
