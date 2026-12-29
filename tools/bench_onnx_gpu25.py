"""Paired DirectML timing of original and AIM-rebuilt fixed-shape FP32 graphs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort


PROVIDER = "DmlExecutionProvider"


def session(blob, device, profile=None):
    if PROVIDER not in ort.get_available_providers():
        raise RuntimeError("Brak DirectML w tym środowisku ONNX Runtime.")
    opt = ort.SessionOptions()
    opt.enable_mem_pattern = False
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if profile is not None:
        opt.enable_profiling = True
        opt.profile_file_prefix = str(profile)
    s = ort.InferenceSession(blob, sess_options=opt, providers=[(PROVIDER, {"device_id": str(device)})])
    s.disable_fallback()
    if s.get_providers()[0] != PROVIDER:
        raise RuntimeError("Sesja nie korzysta z DirectML.")
    return s


def checked(blob, device, inputs):
    # Profilowanie ma osobną sesję, żeby nie dopisywać zdarzeń podczas pomiaru.
    with TemporaryDirectory() as tmp:
        s = session(blob, device, Path(tmp) / "trace")
        x, = s.get_inputs()
        if x.type != "tensor(float)" or not all(type(d) is int and d > 0 for d in x.shape):
            raise ValueError("Oczekiwano jednego statycznego wejścia FP32.")
        if not inputs:
            rng = np.random.default_rng(25)
            inputs.extend(rng.standard_normal(x.shape, dtype=np.float32) for _ in range(16))
        outputs = []
        for sample in inputs:
            y, = s.run(None, {x.name: sample})
            if y.dtype != np.float32 or not np.isfinite(y).all():
                raise ValueError("Oczekiwano jednego skończonego wyniku FP32.")
            outputs.append((y.shape, sha256(y.tobytes()).hexdigest()))
        events = json.loads(Path(s.end_profiling()).read_text(encoding="utf-8"))
    nodes = [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    if not nodes or any(e.get("args", {}).get("provider") != PROVIDER for e in nodes):
        raise RuntimeError("Brak potwierdzenia wykonania wszystkich operacji na GPU.")
    return x.name, outputs, sorted({e["name"] for e in nodes})


def measure(s, feeds):
    start = perf_counter_ns()
    for feed in feeds:
        s.run(None, feed)  # wynik wraca do pamięci hosta
    return (perf_counter_ns() - start) / len(feeds)


def benchmark(paths, device):
    blobs = [p.read_bytes() for p in paths]
    inputs = []
    checks = [checked(b, device, inputs) for b in blobs]
    if checks[0][1] != checks[1][1]:
        raise ValueError("Niezgodne bity wyników. Pomiar przerwany.")
    feeds = [[{name: x} for x in inputs] for name, _, _ in checks]
    series = []
    # Odwracamy zarówno kolejność inicjalizacji sesji, jak i pomiaru w parach.
    for order in ((0, 1), (1, 0), (0, 1), (1, 0)):
        sessions = {i: session(blobs[i], device) for i in order}
        for i in order:
            measure(sessions[i], feeds[i])
        pairs = []
        for j in range(16):
            times = [0, 0]
            for i in (order if j % 2 == 0 else order[::-1]):
                times[i] = measure(sessions[i], feeds[i])
            pairs.append(times)
        del sessions
        a, b = map(median, zip(*pairs))
        series.append(dict(original_ns=a, aim_ns=b, ratio=b/a, pairs_ns=pairs))
    ratios = [r["ratio"] for r in series]
    status = ("pass" if max(ratios) <= 1 else "slower" if min(ratios) > 1 else "inconclusive")
    return dict(ort=ort.__version__, provider=PROVIDER, device=device, inputs=len(inputs),
                files=[dict(path=str(p), sha256=sha256(b).hexdigest(), kernels=c[2])
                       for p, b, c in zip(paths, blobs, checks, strict=True)],
                outputs_bitwise_equal=True, series=series, status=status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rebuilt", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = benchmark((args.original, args.rebuilt), args.device)
    with args.report.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(report["status"], [round(s["ratio"], 5) for s in report["series"]])
    raise SystemExit(0 if report["status"] == "pass" else 1)
