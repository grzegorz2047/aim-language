"""Test DirectML dla grafów z osadzonymi wagami, także dla sekwencji ze stanem na hoście."""

import argparse
from contextlib import contextmanager, suppress
import gc
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from traceback import clear_frames

try:
    import numpy as np
    import onnx
    import onnxruntime as ort
except (ImportError, OSError) as exc:
    if __name__ != "__main__":
        raise
    print(f"Nie można załadować zależności testu GPU: {exc}", file=sys.stderr)
    raise SystemExit(2) from None


PROVIDER = "DmlExecutionProvider"
ENABLE_MEM_PATTERN = False
READ_CONFIG_FROM_MODEL = False
DESCRIPTION_KEYS = frozenset({"author", "version", "description", "license", "license_url"})


def _require_inline(message):
    # Przejdź również po atrybutach, podgrafach, tensorach rzadkich i funkcjach.
    if isinstance(message, onnx.TensorProto):
        if message.external_data or message.data_location != onnx.TensorProto.DEFAULT:
            raise ValueError("Test GPU wymaga osadzonych wag ONNX. Nie obsługuje external_data.")
        return
    for field, value in message.ListFields():
        if field.message_type is not None:
            if hasattr(value, "ListFields"):
                _require_inline(value)
            else:
                for child in value:
                    _require_inline(child)


def _models(paths):
    # Sprawdź obie kopie przed pierwszą sesją. ORT dostaje wyłącznie sprawdzone bajty.
    blobs = [p.read_bytes() for p in paths]
    for blob in blobs:
        _require_inline(onnx.ModelProto.FromString(blob))
    return blobs


def _messages(message):
    """Odwiedź też podgrafy i funkcje bez kopiowania raw_data tensorów do Pythona."""
    yield message
    for field in message.DESCRIPTOR.fields:
        if field.message_type is None or field.name == "metadata_props":
            continue
        if field.is_repeated:
            for child in getattr(message, field.name):
                yield from _messages(child)
        elif message.HasField(field.name):
            yield from _messages(getattr(message, field.name))


def _model_digests(blob):
    """Drugi skrót służy wyłącznie do zablokowania zmian ograniczonych do metadanych."""
    model = onnx.ModelProto.FromString(blob)
    for field in ("producer_name", "producer_version", "model_version", "domain"):
        model.ClearField(field)
    retained = []
    for message in _messages(model):
        if isinstance(message, (onnx.GraphProto, onnx.NodeProto)):
            message.ClearField("name")
        if "doc_string" in message.DESCRIPTOR.fields_by_name:
            message.ClearField("doc_string")
        props = getattr(message, "metadata_props", None)
        if props:
            for i in reversed(range(len(props))):
                if props[i].key in DESCRIPTION_KEYS:
                    del props[i]
            if props:
                retained.append(message)
    digest = sha256(model.SerializeToString(deterministic=True)).hexdigest()
    if not retained:
        return digest, digest
    # Np. tuning_results może zmienić wykonanie mimo wyłączenia ort_config.
    for message in retained:
        message.ClearField("metadata_props")
    return digest, sha256(model.SerializeToString(deterministic=True)).hexdigest()


def _model_digest(blob):
    return _model_digests(blob)[0]


@contextmanager
def _profile_directory(directory=None):
    tmp = TemporaryDirectory(dir=directory)
    try:
        yield Path(tmp.name)
    except BaseException as exc:
        # Przy nieudanym konstruktorze ORT uchwyt pliku może żyć wyłącznie w ramce
        # wyjątku. Zwolnij też ramki pierwotnej przyczyny przed sprzątaniem na Windows.
        current, seen = exc, set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            clear_frames(current.__traceback__)
            current = current.__cause__ or current.__context__
        gc.collect()
        # Nawet zewnętrzna blokada pliku nie może przesłonić błędu wykonawcy.
        with suppress(OSError):
            tmp.cleanup()
        raise
    else:
        tmp.cleanup()


def session(blob, device, profile=None, *, disable_optimizations=False):
    if PROVIDER not in ort.get_available_providers():
        raise RuntimeError("Brak DirectML w tym środowisku ONNX Runtime.")
    opt = ort.SessionOptions()
    if disable_optimizations:
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.enable_mem_pattern = ENABLE_MEM_PATTERN
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if profile is not None:
        opt.enable_profiling = True
        opt.profile_file_prefix = str(profile)
    s = ort.InferenceSession(blob, sess_options=opt, providers=[(PROVIDER, {"device_id": str(device)})],
                             enable_fallback=False, read_config_from_model=READ_CONFIG_FROM_MODEL)
    s.disable_fallback()
    if s.get_providers()[0] != PROVIDER:
        raise RuntimeError("Sesja nie korzysta z DirectML.")
    return s


def checked(blob, device, inputs):
    # Profilowanie ma osobną sesję, żeby nie dopisywać zdarzeń podczas pomiaru.
    with _profile_directory() as tmp:
        s = session(blob, device, tmp / "trace")
        try:
            x, = s.get_inputs()
            if x.type != "tensor(float)" or not all(type(d) is int and d > 0 for d in x.shape):
                raise ValueError("Oczekiwano jednego statycznego wejścia FP32.")
            if not inputs:
                rng = np.random.default_rng(25)
                inputs.extend(rng.standard_normal(x.shape, dtype=np.float32) for _ in range(16))
            outputs = []
            for sample in inputs:
                y, = s.run(None, {x.name: sample})
                if not isinstance(y, np.ndarray) or y.dtype != np.float32:
                    raise ValueError("Oczekiwano jednego skończonego wyniku FP32.")
                outputs.append(_fingerprint(y))
        finally:
            try:
                profile = s.end_profiling()
            finally:
                del s
        events = json.loads(Path(profile).read_text(encoding="utf-8"))
    return x.name, outputs, _gpu_kernels(events)


def _gpu_kernels(events, steps=None):
    nodes = [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    if not nodes or any(e.get("args", {}).get("provider") != PROVIDER for e in nodes):
        raise RuntimeError("Brak potwierdzenia wykonania wszystkich operacji na GPU.")
    if steps is not None:
        runs = [e for e in events if e.get("cat") == "Session" and e["name"] == "model_run"]
        if len(runs) != steps or any(not any(
                r["ts"] <= n["ts"] and n["ts"] + n["dur"] <= r["ts"] + r["dur"]
                for n in nodes) for r in runs):
            raise RuntimeError("Brak potwierdzenia wykonania każdego kroku na GPU.")
    return sorted({e["name"] for e in nodes})


def measure(s, feeds, expected):
    elapsed = 0
    for i, (feed, signature) in enumerate(zip(feeds, expected, strict=True)):
        start = perf_counter_ns()
        outputs = s.run(None, feed)  # wynik wraca do pamięci hosta
        elapsed += perf_counter_ns() - start
        y, = outputs
        if _fingerprint(y) != signature:
            raise ValueError(f"Próbka {i}, niezgodne bity, kształt lub typ wyniku pomiaru.")
        del outputs, y
    return elapsed / len(feeds)


def _report(paths, blobs, device, kernels, series, timing_status, **fields):
    # Próba A/A mierzy zmienność urządzenia. Nie potwierdza optymalizacji.
    digests, structures = zip(*(_model_digests(blob) for blob in blobs))
    status = timing_status
    if digests[0] == digests[1]:
        status = "identical"
    elif structures[0] == structures[1]:
        status = "inconclusive"
        fields["status_reason"] = "metadata_only"
    return dict(ort=ort.__version__, provider=PROVIDER, device=device,
                enable_mem_pattern=ENABLE_MEM_PATTERN,
                read_config_from_model=READ_CONFIG_FROM_MODEL,
                files=[dict(path=str(p), sha256=sha256(b).hexdigest(), kernels=k,
                            model_sha256_without_descriptions=d, model_sha256_without_metadata=m)
                       for p, b, k, d, m in zip(paths, blobs, kernels, digests, structures, strict=True)],
                outputs_bitwise_equal=True, series=series, status=status,
                timing_status=timing_status, **fields)


def benchmark(paths, device):
    blobs = _models(paths)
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
            measure(sessions[i], feeds[i], checks[i][1])
        pairs = []
        for j in range(16):
            times = [0, 0]
            for i in (order if j % 2 == 0 else order[::-1]):
                times[i] = measure(sessions[i], feeds[i], checks[i][1])
            pairs.append(times)
        del sessions
        a, b = map(median, zip(*pairs))
        series.append(dict(original_ns=a, aim_ns=b, ratio=b/a, pairs_ns=pairs))
    ratios = [r["ratio"] for r in series]
    status = ("pass" if max(ratios) <= 1 else "slower" if min(ratios) > 1 else "inconclusive")
    return _report(paths, blobs, device, [c[2] for c in checks], series, status, inputs=len(inputs))


def _read_steps(paths, links):
    if len(paths) < 2 or not links:
        raise ValueError("Podaj prefill i co najmniej jeden krok decode oraz --state WYJŚCIE=WEJŚCIE.")
    state = {}
    for link in links:
        out, sep, target = link.partition("=")
        if not sep or not out or not target or "=" in target or out in state or target in state.values():
            raise ValueError(f"Niejednoznaczne powiązanie stanu {link!r}.")
        state[out] = target
    inputs, files = [], []
    for path in paths:
        data = path.read_bytes()
        archive = np.load(BytesIO(data), allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError(f"Oczekiwano archiwum NPZ w {path}.")
        with archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError(f"Powtórzona nazwa wejścia w {path}.")
            feed = {name: archive[name] for name in archive.files}
        for name, value in feed.items():
            if (not isinstance(value, np.ndarray) or value.dtype.kind not in "biuf"
                    or not np.isfinite(value).all()):
                raise ValueError(f"Niepoprawne wejście {name!r} w {path}.")
            value.setflags(write=False)
        inputs.append(feed)
        files.append(dict(path=str(path), sha256=sha256(data).hexdigest()))
    return inputs, state, files


def _interface(s, inputs, state):
    ports = {p.name: p.type for p in s.get_inputs()}
    outputs = {p.name: p.type for p in s.get_outputs()}
    for source, target in state.items():
        if source not in outputs or target not in ports or outputs[source] != ports[target]:
            raise ValueError(f"Nieznane lub niezgodne porty stanu {source!r} → {target!r}.")
    for i, feed in enumerate(inputs):
        names = set(ports) - (set(state.values()) if i else set())
        if set(feed) != names:
            raise ValueError(f"Krok {i}, niezgodne nazwy wejść: {sorted(names ^ set(feed))}.")
    return ports, outputs


def _fingerprint(value):
    if (not isinstance(value, np.ndarray) or value.dtype.kind not in "biuf"
            or not np.isfinite(value).all()):
        raise ValueError("Oczekiwano skończonych wyników tensorowych.")
    raw = np.ascontiguousarray(value).reshape(-1).view(np.uint8)
    return dict(shape=list(value.shape), dtype=value.dtype.str, sha256=sha256(raw).hexdigest())


def _sequence(s, inputs, state, expected=None):
    names = [p.name for p in s.get_outputs()]
    # Każda sesja i każde powtórzenie zaczyna od osobnej kopii stanu początkowego.
    carried = {name: inputs[0][name].copy() for name in state.values()}
    signatures, times = [], []
    for step, feed in enumerate(inputs):
        start = perf_counter_ns()
        values = dict(zip(names, s.run(None, {**feed, **carried}), strict=True))
        carried = {target: values[out] for out, target in state.items()}
        times.append(perf_counter_ns() - start)
        # Kontrola obejmuje też próby mierzone. Koszt skrótów nie wchodzi do czasu.
        row = {name: _fingerprint(value) for name, value in values.items()}
        if expected is not None and row != expected[step]:
            bad = [name for name in names if row[name] != expected[step].get(name)]
            raise ValueError(f"Krok {step}, niezgodne bity wyjść {bad}.")
        signatures.append(row)
        del values
    return signatures, (times[0], sum(times[1:]))


def _checked_sequence(blob, device, inputs, state, expected=None):
    with _profile_directory() as tmp:
        s = session(blob, device, tmp / "trace")
        try:
            interface = _interface(s, inputs, state)
            signatures, _ = _sequence(s, inputs, state, expected)
        finally:
            try:
                profile = s.end_profiling()
            finally:
                del s
        events = json.loads(Path(profile).read_text(encoding="utf-8"))
    return interface, signatures, _gpu_kernels(events, len(inputs))


def _phase(pairs):
    a, b = map(median, zip(*pairs))
    if min(a, b) <= 0:
        raise ValueError("Pomiar wymaga dodatnich czasów.")
    return dict(original_ns=a, aim_ns=b, ratio=b/a, pairs_ns=pairs)


def _status(series):
    if not series:
        raise ValueError("Brak wyników pomiaru.")
    phases = [[row[key]["ratio"] for row in series] for key in ("prefill", "decode")]
    if any(min(ratios) > 1 for ratios in phases):
        return "slower"
    return "pass" if all(max(ratios) <= 1 for ratios in phases) else "inconclusive"


def benchmark_sequence(paths, device, steps, links):
    """Czas pierwszego wywołania sekwencji i łączny czas dalszych kroków po rozgrzewce."""
    inputs, state, feeds = _read_steps(steps, links)
    blobs = _models(paths)
    original, expected, kernels_a = _checked_sequence(blobs[0], device, inputs, state)
    candidate, _, kernels_b = _checked_sequence(blobs[1], device, inputs, state, expected)
    if original != candidate:
        raise ValueError("Grafy mają różne nazwy lub typy portów.")
    series = []
    for order in ((0, 1), (1, 0), (0, 1), (1, 0)):
        sessions = {i: session(blobs[i], device) for i in order}
        for i in order:
            _sequence(sessions[i], inputs, state, expected)
        prefill, decode = [], []
        for j in range(16):
            times = [None, None]
            for i in (order if j % 2 == 0 else order[::-1]):
                _, times[i] = _sequence(sessions[i], inputs, state, expected)
            prefill.append([t[0] for t in times])
            decode.append([t[1] for t in times])
        del sessions
        series.append(dict(prefill=_phase(prefill), decode=_phase(decode)))
    return _report(paths, blobs, device, (kernels_a, kernels_b), series, _status(series),
                   mode="sequence", feeds=feeds, state=state, decode_steps=len(inputs)-1,
                   timing="warm_session_host_io_prefill_and_total_decode_ns", outputs=expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rebuilt", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=Path, nargs="+", metavar="NPZ",
                        help="Kolejne kroki. Pierwszy NPZ zawiera wszystkie wejścia, dalsze bez stanu.")
    parser.add_argument("--state", action="append", metavar="WYJŚCIE=WEJŚCIE",
                        help="Przenieś stan z poprzedniego kroku. Można powtórzyć.")
    args = parser.parse_args(argv)
    if bool(args.steps) != bool(args.state):
        parser.error("--steps i --state wymagają siebie nawzajem.")
    paths = (args.original, args.rebuilt)
    try:
        if args.report.exists() or args.report.is_symlink():
            raise FileExistsError(f"Plik raportu już istnieje: {args.report}")
        if not args.report.parent.is_dir():
            raise FileNotFoundError(f"Brak katalogu raportu: {args.report.parent}")
        if args.steps:
            report = benchmark_sequence(paths, args.device, args.steps, args.state)
            ratios = [(round(s["prefill"]["ratio"], 5), round(s["decode"]["ratio"], 5))
                      for s in report["series"]]
        else:
            report = benchmark(paths, args.device)
            ratios = [round(s["ratio"], 5) for s in report["series"]]
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
    except Exception as exc:
        print(f"Błąd testu GPU: {exc}", file=sys.stderr)
        return 2
    status = report["status"]
    print(status, *([report["timing_status"]] if status == "identical" else []), ratios)
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
