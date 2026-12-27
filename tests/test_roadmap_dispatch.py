"""Model planowania i druk potwierdzenia w jednej sesji ONNX."""

from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from safetensors.numpy import load

from examples.roadmap import dispatch
from frame_io import ort_session
from planner import encode_jobs
from planner_graph import run_plan


def message(result, count, end):
    verdict, _, a, b, finish = result
    if verdict == 0:
        return "Brak rozstrzygnięcia. Uruchom planowanie dokładne.\n"
    if verdict == 2:
        return f"Nie można dotrzymać terminu {end} min. Ustal późniejszy termin.\n"
    if not count:
        return "Kolejka jest pusta.\n"
    line = (f"Liczba zleceń {count}. Drukarka A pracuje {a} min, B pracuje {b} min. "
            f"Koniec za {finish} min.")
    if end is not None:
        line += " Bez zapasu." if end == finish else f" Zapas {end-finish} min."
    return line + "\n"


class DispatchPilot(unittest.TestCase):
    def test_build_cli_and_protect_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "Potwierdzenie zamówienia.onnx"
            command = [sys.executable, "-I", str(dispatch.HERE / "dispatch.py"),
                       "--export", str(target), "--jobs", "3", "3", "2", "2", "2", "--deadline", "8"]
            answer = subprocess.check_output(command, cwd=tmp, timeout=60)
            self.assertEqual(answer.decode(), message([1, 0, 6, 6, 6], 5, 8))
            code = target.read_bytes()
            onnx.checker.check_model(onnx.load_model_from_string(code), full_check=True)
            # A second export must not destroy an existing customer's file.
            target.write_bytes(b"keep")
            for args in (command, command[:3] + ["--jobs", "0"],
                         command[:3] + ["--jobs", "1", "--deadline", "65535"]):
                result = subprocess.run(args, cwd=tmp, capture_output=True, timeout=60)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
                self.assertNotIn(b"Traceback", result.stderr)
            self.assertEqual(target.read_bytes(), b"keep")

    def test_graph_keeps_proof_and_message(self):
        rng = Random(607)
        cases = [([], 0), ([], None), ([3, 3, 2, 2, 2], 8), ([3, 3, 4], 5), ([3, 3, 4], 6), ([3, 3, 4], 7),
                 ([1, 3, 3, 3, 5, 5], None), ([255]*24, 3060), ([255]*24, 3059), ([1], 65534)]
        for _ in range(60):
            jobs = [rng.randint(1, 255) for _ in range(rng.randint(0, 24))]
            cases.append((jobs, rng.choice([None, 0, (sum(jobs)+1)//2, 256, 300, 65534])))
        paths = set()
        for mode, name in dispatch.SOURCES.items():
            weights = load((dispatch.PROJECT / (name + ".safetensors")).read_bytes())
            models = [dispatch.build(mode)]
            if mode == "exact":
                models.append((dispatch.HERE / "dispatch.onnx").read_bytes())
            for raw in models:
                graph = onnx.load_model_from_string(raw)
                onnx.checker.check_model(graph, full_check=True)
                self.assertFalse(any(item.key == "aim.kind" for item in graph.metadata_props))
                session = ort_session(raw)
                for jobs, end in cases:
                    record = np.frombuffer(encode_jobs(jobs, end), np.uint8)
                    wanted, path, status = run_plan(weights, record)
                    result = session.run(None, {"input": record})
                    values, taken, code, line, length, error = result
                    paths.add(taken.item())
                    self.assertEqual((values.tolist(), int(taken), int(code), int(error)),
                                     (wanted.tolist(), path, status, 0))
                    self.assertEqual(line.shape, (144,))
                    self.assertEqual(line[:length.item()].tobytes().decode("utf8"),
                                     message(wanted, len(jobs), end))
                    self.assertFalse(line[length.item():].any())
                for prefix in ([25], [2, 1, 0], [1, 1, 1]):
                    record = np.zeros(27, np.uint8)
                    record[:len(prefix)] = prefix
                    _, _, status, line, length, error = session.run(None, {"input": record})
                    self.assertEqual((int(status), int(error), int(length)), (1, 1, 0))
                    self.assertFalse(line.any())
        self.assertEqual(paths, set(range(6)))

    def test_run_copied_graph_outside_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            for file in ("dispatch.py", "dispatch.onnx"):
                shutil.copyfile(dispatch.HERE / file, Path(tmp) / file)
            result = subprocess.check_output(
                [sys.executable, "-I", "dispatch.py", "--jobs", "3", "3", "4", "--deadline", "5"],
                cwd=tmp, timeout=60)
            self.assertEqual(result.decode(), message([2, 0, 0, 0, 0], 3, 5))
