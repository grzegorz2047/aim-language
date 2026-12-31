"""Inspect AIM artifacts and measure a source program in a fresh process."""
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np


def describe(weights, size):
    from .runtime import prepare_cell, steps_per_token

    clean = {k: v for k, v in weights.items() if not k.endswith((".idle", ".labels"))}
    h, w, b, v, _ = prepare_cell(clean)
    sparse = "W" not in weights
    wv = (w.values, v.values) if sparse else (w, v)
    return dict(kind="program", file_bytes=size, state=h.size, neurons=b.size,
                layout="sparse" if sparse else "dense",
                connections=int(np.prod(w.shape)) + int(np.prod(v.shape)),
                nonzero=sum(int(np.count_nonzero(m)) for m in wv),
                steps_per_token=steps_per_token(weights),
                learned_parameters=sum(t.size for k, t in weights.items() if ".layers." in k))


def inspect_file(path):
    from .models import load_classifier

    ext = path.suffix.lower()
    raw = path.read_bytes()
    if b"aim.kind" in raw:
        from aim_lang.frames.program import frame_spec, metadata
        meta = metadata(raw, ext)
        if meta.get("aim.kind") == "plan":
            from aim_lang.planning.planner import inspect_plan
            return inspect_plan(raw, ext)
        if meta.get("aim.kind") == "frames":
            return dict(kind="frames", file_bytes=len(raw), format_version="4", **frame_spec(meta))
    try:
        if ext == ".safetensors":
            from .contracts import load_tensors
            from safetensors import safe_open
            weights = load_tensors(raw)
            with safe_open(str(path), framework="numpy") as handle:
                version = (handle.metadata() or {}).get("aim.format")
        elif ext == ".onnx":
            import onnx
            proto = onnx.load_model_from_string(raw)
            version = next((p.value for p in proto.metadata_props if p.key == "aim.format"), None)
            if any(onnx.external_data_helper.uses_external_data(t) for t in proto.graph.initializer):
                raise ValueError("Oczekiwano samodzielnego pliku ONNX.")
            weights = {t.name: onnx.numpy_helper.to_array(t) for t in proto.graph.initializer}
        else:
            raise ValueError("Oczekiwano formatu .safetensors lub .onnx.")
    except Exception as error:
        raise ValueError(f"Niepoprawny model {path}: {error}") from error
    if "h0" in weights:
        try:
            report = dict(describe(weights, len(raw)), format_version=version)
            if version == "3":
                from .contracts import KEY, decode, program_entries, read_onnx_contract
                schema = weights.get(KEY) if ext == ".safetensors" else read_onnx_contract(proto)
                entries = program_entries(decode(schema)) if schema is not None else {}
                report["policies"] = {name: mode for name, (_, _, mode) in entries.items()}
                report["control_state"] = weights["h0"].size
                report["learning_state"] = report["state"] - report["control_state"]
            return report
        except KeyError as error:
            raise ValueError(f"Brak tensora AIM {error}.") from error
    options = {}
    if b"aim.kind" in raw and meta.get("aim.kind") == "classifier":
        from aim_lang.frames.compiler import _load_layers
        layers, contract = _load_layers(path)
        options["batch"] = meta["aim.batch"]
    else:
        layers, contract = load_classifier(path)
    return dict(kind="classifier", file_bytes=len(raw), **options,
                contract=contract.describe() if contract else None,
                layers=[layers[0][0].shape[1], *(w.shape[0] for w, _ in layers)],
                learned_parameters=sum(w.size + b.size for w, b in layers))


def peak_bytes():
    """OS high water mark for the whole worker, including native allocations."""
    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), ("peak", c.c_size_t),
                        ("remaining", c.c_size_t * 7)]

        kernel = c.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = w.HANDLE
        read = c.WinDLL("psapi").GetProcessMemoryInfo
        read.argtypes = [w.HANDLE, c.POINTER(Counters), w.DWORD]
        counters = Counters()
        counters.cb = c.sizeof(counters)
        if not read(kernel.GetCurrentProcess(), c.byref(counters), counters.cb):
            raise OSError("Nie udało się odczytać szczytowej pamięci procesu.")
        return int(counters.peak)
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def measured(fn):
    start = time.perf_counter_ns()
    result = fn()
    return result, round((time.perf_counter_ns() - start) / 1e6, 4)


def measure(path, data, repeat, optimize, layout=None):
    import onnx
    import onnxruntime as ort
    import safetensors
    from safetensors.numpy import load
    from .sparse import save_program
    from .compiler import compile_source
    from .onnx_export import export_onnx
    from .runtime import infer, _check_status

    if path.suffix.lower() != ".aim":
        raise ValueError("Profilowanie wymaga pliku .aim.")
    source = path.read_text("utf-8-sig")
    weights, compile_ms = measured(lambda: compile_source(
        source, base_dir=path.parent, optimize=optimize, layout=layout))
    safe, safe_export = measured(lambda: save_program(weights))
    graph, onnx_export = measured(lambda: export_onnx(weights))
    loaded, safe_start = measured(lambda: load(safe))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session, onnx_start = measured(lambda: ort.InferenceSession(
        graph, opts, providers=["CPUExecutionProvider"]))
    feeds = {"input": np.frombuffer(data, np.uint8)}

    def run_graph():
        result, *status = session.run(None, feeds)
        if status:
            _check_status(status[0].item())
        return result.tobytes()

    expected = infer(loaded, data)
    if run_graph() != expected:
        raise ValueError(f"Niezgodny wynik ONNX w {path}.")

    def timing(fn, size, export, start):
        samples = []
        for _ in range(repeat):
            result, elapsed = measured(fn)
            if result != expected:
                raise ValueError("Wynik zmienił się pomiędzy powtórzeniami.")
            samples.append(elapsed)
        return dict(file_bytes=size, export_ms=export, load_ms=start,
                    median_ms=statistics.median(samples), samples_ms=samples)

    info = describe(weights, len(safe))
    info.pop("file_bytes")
    return dict(source=str(path), optimized=optimize, repeat=repeat,
                input_hex=data.hex(), output_bytes=len(expected), program=info,
                compile_ms=compile_ms,
                safetensors=timing(lambda: infer(loaded, data), len(safe), safe_export, safe_start),
                onnx=timing(run_graph, len(graph), onnx_export, onnx_start),
                peak_process_bytes=peak_bytes(),
                platform=platform.platform(), cpu=platform.processor() or platform.machine(),
                python=platform.python_version(), numpy=np.__version__, onnx_version=onnx.__version__,
                onnxruntime=ort.__version__, safetensors_version=safetensors.__version__)


def _entry():
    """Plik uruchamiający AIM. Polecenie z pip w Windows to aim.exe, nie skrypt Pythona."""
    root = Path(__file__).parents[2]
    script = root / "aim.py"
    return script if script.is_file() else root  # archiwum .pyz


def profile(args):
    from aim_lang.frames.program import require_sequential

    if not 1 <= args.repeat <= 1000:
        raise ValueError("Liczba powtórzeń musi należeć do zakresu 1…1000.")
    for path in args.sources:
        require_sequential(path, "profile")
    reports = []
    for path in args.sources:
        cmd = [sys.executable, str(_entry()), "profile", str(path),
               "--repeat", str(args.repeat), "--worker"]
        if args.layout:
            cmd.extend(["--layout", args.layout])
        if args.optimize:
            cmd.append("-O")
        p = subprocess.run(cmd, input=bytes(args.bytes), capture_output=True,
                           env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        if p.returncode:
            raise ValueError(p.stderr.decode("utf-8", "replace").strip())
        reports.append(json.loads(p.stdout))
    if args.json:
        print(json.dumps(reports, ensure_ascii=False, indent=2))
    else:
        for report in reports:
            print(f"{report['source']}  kompilacja {report['compile_ms']} ms, "
                  f"szczyt RAM procesu {report['peak_process_bytes']} B")
            for key in ("safetensors", "onnx"):
                item = report[key]
                print(f"  {key}  {item['file_bytes']} B, start {item['load_ms']} ms, "
                      f"mediana {item['median_ms']:.4f} ms")
