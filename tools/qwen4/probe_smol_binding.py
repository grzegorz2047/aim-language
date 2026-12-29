"""Isolated DirectML replay probes with two live, equal-shaped bindings.

The final call deliberately changes only one bound OrtValue. Never use that
operation in normal inference. No buffer is released while its graph is live.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.atomic import write_report


CASES = ("input", "output")
WIDTH = 64
CONTROLS = (True, True, False, False, False, False)
TIMEOUT = 60


def _model():
    import numpy as np
    from onnx import helper, numpy_helper, TensorProto as T

    # Positive integer outputs well within exact FP32 range. The cyclic
    # permutation prevents the projection from reducing to an identity.
    eye = np.eye(WIDTH, dtype="f4")
    weights = 2 * eye + np.roll(eye, 1, axis=1)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["X", "W"], ["Y"], name="projection")], "binding",
        [helper.make_tensor_value_info("X", T.FLOAT, [1, WIDTH])],
        [helper.make_tensor_value_info("Y", T.FLOAT, [1, WIDTH])],
        [numpy_helper.from_array(weights, "W")])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


def _sample(step):
    import numpy as np

    a = (np.arange(WIDTH, dtype="f4") + (step + 1) * 100).reshape(1, WIDTH)
    b = a + 2000
    return a, b, np.full_like(a, -700-step), np.full_like(a, -900-step)


def _hash(value):
    import numpy as np

    if value.dtype != np.float32 or value.shape != (1, WIDTH) or not np.isfinite(value).all():
        raise ValueError("Invalid FP32 readback")
    return sha256(value.tobytes()).hexdigest()


def _expected(case, step):
    import numpy as np

    a, b, y, z = _sample(step)
    # Independent reference, without invoking the model or any matrix library.
    ya, yb = (_hash(2 * x + np.roll(x, 1, axis=1)) for x in (a, b))
    empty_y, empty_z = _hash(y), _hash(z)
    original = [ya, empty_z]
    changed = [yb, empty_z] if case == "input" else [empty_y, ya]
    return original, changed, [empty_y, empty_z]


class _Trial:
    def __init__(self, session, case):
        import numpy as np
        import onnxruntime as ort

        self.case = case
        self.session = session
        self.buffers = [ort.OrtValue.ortvalue_from_numpy(np.zeros((1, WIDTH), "f4"), "dml", 0)
                        for _ in range(4)]
        a, b, y, z = self.buffers
        self.original = self._bind(a, y)
        self.changed = self._bind(b, y) if case == "input" else self._bind(a, z)

    def _bind(self, x, y):
        binding = self.session.io_binding()
        binding.bind_ortvalue_input("X", x)
        binding.bind_ortvalue_output("Y", y)
        return binding

    def run(self):
        import onnxruntime as ort

        rows = []
        for i, control in enumerate(CONTROLS):
            # Distinct contents for A, B, Y and Z on every call. Read back both
            # outputs to distinguish a stale target from an unchanged buffer.
            for value, data in zip(self.buffers, _sample(i), strict=True):
                value.update_inplace(data)
            opts = ort.RunOptions()
            opts.add_run_config_entry("gpu_graph_id", "-1" if control else "0")
            alternate = i in (1, 5)
            self.session.run_with_iobinding(self.changed if alternate else self.original, opts)
            actual = [_hash(value.numpy()) for value in self.buffers[2:]]
            if i < 5 and actual != _expected(self.case, i)[int(alternate)]:
                raise ValueError(f"Incorrect fixed-binding control or replay at call {i}")
            rows.append(actual)
        return rows


def _worker(case, nonce, path):
    if os.name == "nt":
        import ctypes
        # Do not let a native error dialog hold the unattended child open.
        kernel = ctypes.WinDLL("kernel32")
        kernel.SetErrorMode(kernel.GetErrorMode() | 0x0001 | 0x0002)
    from tools.qwen4 import probe_smol_generation as smol
    from tools.qwen4.probe_smol_reference import audit_profile, replay_observed

    with smol.gpu._profile_directory(path.parent) as tmp:
        session = smol._session(_model().SerializeToString(), 0, tmp / "binding", capture=True)
        trial = _Trial(session, case)
        try:
            results = trial.run()
        finally:
            trace = Path(session.end_profiling())
        # Destroy the session while all four input/output allocations are alive.
        trial.original = trial.changed = trial.session = None
        del session
        placement = audit_profile(json.loads(trace.read_text("utf8")), list(CONTROLS))
        before_switch = dict(node_counts=placement["node_counts"][:-1], controls=placement["controls"][:-1])
        if not replay_observed(before_switch):
            raise ValueError("Missing recording or repeated replays before the binding change")
    write_report(path, dict(case=case, nonce=nonce, ort=smol.ort.__version__, provider=smol.gpu.PROVIDER,
                            device=0, outputs_sha256=results, placement=placement))


def _classify(data, case, nonce):
    if (data["case"] != case or data["nonce"] != nonce or data["provider"] != "DmlExecutionProvider"
            or data["device"] != 0 or not data["ort"]):
        raise ValueError("Unexpected child identity or provider")
    rows, placement = data["outputs_sha256"], data["placement"]
    counts = placement["node_counts"]
    if (placement["controls"] != list(CONTROLS) or placement["heavy_on_gpu"] is not True
            or len(counts) != 6 or any(type(n) is not int or n < 0 for n in counts)
            or not all(counts[:3]) or any(counts[3:5]) or len(rows) != 6
            or any(len(pair) != 2 or any(not isinstance(s, str) or len(s) != 64
                   or s.strip("0123456789abcdef") for s in pair) for pair in rows)):
        raise ValueError("Incomplete fixed-binding GPU evidence")
    if any(rows[i] != _expected(case, i)[int(i == 1)] for i in range(5)):
        raise ValueError("Fixed-binding output mismatch")
    original, requested, untouched = _expected(case, 5)
    last = rows[-1]
    if last == original:
        outcome = "original_" + case
    elif last == requested:
        outcome = "requested_binding"
    elif last == untouched:
        outcome = "no_write"
    else:
        outcome = "unexpected"
    return dict(**data, outcome=outcome, stable_io_verified=True,
                switch_without_nodes=counts[-1] == 0,
                switch_expected=dict(original=original, requested=requested, untouched=untouched))


def _isolate(case, parent):
    nonce = uuid.uuid4().hex
    with TemporaryDirectory(dir=parent) as tmp:
        path = Path(tmp) / "child.json"
        cmd = [sys.executable, "-I", "-B", "-X", "utf8", "-X", "faulthandler",
               str(Path(__file__).resolve()), "--worker", case, "--nonce", nonce, "--output", str(path)]
        with (Path(tmp) / "child.log").open("w+b") as log:
            done = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  cwd=tmp, shell=False, close_fds=True, timeout=TIMEOUT,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if done.returncode:
                log.seek(max(0, log.tell()-2048))
                tail = log.read(2048).decode("utf8", errors="replace")
                raise RuntimeError(f"{case} child exit {done.returncode:#x} {tail}")
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1 << 20:
            raise ValueError("Missing or invalid child report")
        return _classify(json.loads(path.read_text("utf8")), case, nonce)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    p.add_argument("--nonce", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        p.error("Expected a new report in an existing directory")
    if args.worker or args.nonce:
        if not args.worker or not args.nonce or not sys.flags.isolated:
            p.error("Internal child command requires an isolated interpreter")
        _worker(args.worker, args.nonce, args.output)
        return 0
    report = dict(complete=False, stable_io_verified=False, optimization_accepted=False, cases={},
                  scope="Synthetic FP32 MatMul. Two isolated processes. Two ID -1 controls, a "
                        "recording and two stable replays, then one deliberate binding change. "
                        "An observed previous target never authorizes rebinding in production.")
    try:
        for case in CASES:
            result = _isolate(case, args.output.resolve().parent)
            report["cases"][case] = result
            if result["outcome"] in ("unexpected", "no_write"):
                raise ValueError(f"Unresolved {case} binding behavior")
        report.update(complete=True, stable_io_verified=True)
        code = 0
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc), case=case)
        print(f"Binding probe failed: {exc}", file=sys.stderr)
        code = 1 if isinstance(exc, ValueError) else 2
    try:
        write_report(args.output, report)
    except (OSError, ValueError) as exc:
        print(f"Cannot save binding report: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
