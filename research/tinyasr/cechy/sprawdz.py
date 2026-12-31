"""Porównaj co do bitu trzy ogniwa: A (oryginał), B (przygotowany ONNX) i C (zbudowany z AIM).

  python sprawdz.py sygnaly                       wypisz SHA-256 32 ustalonych sygnałów
  python sprawdz.py porownaj KATALOG WYNIK.json   KATALOG pochodzi z przygotuj.py

Kod wyjścia 0 oznacza spełnione kryteria, a 1 niepowodzenie.
"""
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from przygotuj import PROGRAM, SAMPLES, aim

HERE = Path(__file__).resolve().parent
SETTINGS = [(optimize, threads) for optimize in (False, True) for threads in (1, 4)]


def signals():
    """32 sygnały w stałej kolejności. Po zapisaniu skrótów nie wolno ich zmieniać."""
    t = np.arange(SAMPLES) / 16_000
    result = {"cisza": np.zeros(SAMPLES)}
    for i in (0, SAMPLES - 1):
        result[f"impuls w próbce {i}"] = np.eye(1, SAMPLES, i)[0]
    result.update({"stała 0,5": np.full(SAMPLES, 0.5), "stała -1": np.full(SAMPLES, -1.0)})
    result.update({f"ton {f} Hz, 0,5": 0.5 * np.sin(2 * np.pi * f * t) for f in (50, 200, 440, 1000, 2000, 3000, 4000, 6000, 7500)})
    result.update({f"prostokąt {f} Hz, ±1": np.where(np.sin(2 * np.pi * f * t) >= 0, 1.0, -1.0) for f in (440, 3000)})
    for seed in range(1, 17):
        scale = 1e-6 if seed <= 2 else 0.01 if seed <= 9 else 0.3
        result[f"szum {scale:g}, ziarno {seed}"] = np.clip(np.random.default_rng(seed).normal(0, scale, SAMPLES), -1, 1)
    assert len(result) == 32
    return {k: v.astype(np.float32)[None] for k, v in result.items()}


def session(model, optimize, threads):
    options = ort.SessionOptions()
    options.log_severity_level, options.intra_op_num_threads, options.inter_op_num_threads = 3, threads, 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    data = model if isinstance(model, bytes) else model.SerializeToString()
    return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])


def run(model, inputs, optimize, threads):
    work = session(model, optimize, threads)
    name = work.get_inputs()[0].name
    return [work.run(None, {name: x})[0] for x in inputs.values()]


def difference(left, right, labels):
    """Różnice surowych bitów. Zero i minus zero liczą się jako różne."""
    result = dict(signals=0, values=0, max_difference=0.0, first=None)
    for label, a, b in zip(labels, left, right, strict=True):
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError(f"Inny typ lub kształt: {a.dtype} {a.shape} i {b.dtype} {b.shape}")
        wrong = np.ascontiguousarray(a).view(np.uint32) != np.ascontiguousarray(b).view(np.uint32)
        if wrong.any():
            result["signals"] += 1
            result["values"] += int(wrong.sum())
            result["max_difference"] = max(result["max_difference"], float(np.abs(a.astype(np.float64) - b).max()))
            where = [int(k) for k in np.argwhere(wrong)[0]]
            result["first"] = result["first"] or dict(signal=label, position=where, left=float(a[tuple(where)]), right=float(b[tuple(where)]))
    return result


def steps(a, b, names, inputs):
    """Porównaj także wyniki pośrednie A i B, w kolejności działań."""
    def exposed(model, keep):
        copy = onnx.ModelProto()
        copy.CopyFrom(model)
        del copy.graph.output[:]
        copy.graph.output.extend(onnx.helper.make_empty_tensor_value_info(k) for k in keep)
        return session(copy, False, 1)
    order = [o for node in a.graph.node for o in node.output]
    left, right = exposed(a, order), exposed(b, [names[k] for k in order])
    count = dict.fromkeys(order, 0)
    for x in inputs.values():
        for k, p, q in zip(order, left.run(None, {a.graph.input[0].name: x}), right.run(None, {b.graph.input[0].name: x}), strict=True):
            count[k] += p.shape != q.shape or p.tobytes() != q.tobytes()
    return dict(compared=len(order), different=[dict(a=k, b=names[k], signals=v) for k, v in count.items() if v])


def changed(model, name, edit):
    copy = onnx.ModelProto()
    copy.CopyFrom(model)
    tensor = next(t for t in copy.graph.initializer if t.name == name)
    array = numpy_helper.to_array(tensor).copy()
    result = edit(array)
    tensor.CopyFrom(numpy_helper.from_array(array if result is None else np.asarray(result, array.dtype), name))
    return copy


def nudge(row, sample):
    def edit(filters):
        filters[row, 0, sample] = np.nextafter(filters[row, 0, sample], np.float32(np.inf))
    return edit


def controls(b):
    """Celowe błędy. Każdy jest ustalony przed pierwszym porównaniem."""
    return {"waga filtra 64, próbka 200, o najmniejszy krok": changed(b, "filtry", nudge(64, 200)),
            "okno przesunięte o próbkę": changed(b, "filtry", lambda v: np.roll(v, 1, axis=2)),
            "zamienione pasma 10 i 11": changed(b, "pasma_melowe", lambda v: v[:, [*range(10), 11, 10, *range(12, v.shape[1])]]),
            "dolna granica 1e-7": changed(b, "dolna_granica", lambda v: 1e-7),
            "odbicie początku przesunięte o próbkę": changed(b, "numery_poczatku", lambda v: v + 1)}


def processor():
    for line in Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else ():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main(folder, out):
    folder, root = Path(folder).resolve(), HERE.parents[2]
    inputs = signals()
    shas = {k: sha256(v.tobytes()).hexdigest() for k, v in inputs.items()}
    if shas != json.loads((HERE / "sygnaly.json").read_text(encoding="utf-8")):
        raise SystemExit("Sygnały różnią się od ustalonych w sygnaly.json.")
    prepared = json.loads((folder / "przygotowanie.json").read_text(encoding="utf-8"))
    for name, info in prepared["files"].items():
        if sha256((folder / name).read_bytes()).hexdigest() != info["sha256"]:
            raise SystemExit(f"Plik {name} zmienił się po przygotowaniu.")
    a, b, c = (onnx.load(folder / name) for name in ("a.onnx", "b.onnx", f"{PROGRAM}.onnx"))
    result = dict(program_sha256=prepared["files"][f"{PROGRAM}.aim"]["sha256"], environment=dict(
        python=platform.python_version(), numpy=np.__version__, onnx=onnx.__version__, onnxruntime=ort.__version__,
        processor=processor(), system=platform.system()), comparisons=[], across_settings=[])
    outputs, base = {}, None
    for optimize, threads in SETTINGS:
        setting = dict(optimize=optimize, threads=threads)
        x, y, z = (run(m, inputs, optimize, threads) for m in (a, b, c))
        finite = all(np.isfinite(v).all() for group in (x, y, z) for v in group)
        result["comparisons"].append(dict(**setting, finite=finite, a_b=difference(x, y, inputs), b_c=difference(y, z, inputs), a_c=difference(x, z, inputs),
                                          a_again=difference(x, run(a, inputs, optimize, threads), inputs)))
        base = base or x
        result["across_settings"].append(dict(**setting, against="bez optymalizacji, 1 wątek", **difference(base, x, inputs)))
        outputs[f"optymalizacja={'tak' if optimize else 'nie'}, wątki={threads}"] = {
            k: sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in zip(inputs, z)}
        if (optimize, threads) == (False, 1):
            low = numpy_helper.to_array(next(t for t in b.graph.initializer if t.name == "dolna_granica"))
            result["values_at_floor"] = {k: int((v == np.log(low)).sum()) for k, v in zip(inputs, z) if (v == np.log(low)).any()}
    same = len({json.dumps(v) for v in outputs.values()}) == 1
    result["output_sha256"] = {"każde ustawienie": next(iter(outputs.values()))} if same else outputs
    result["steps_a_b"] = steps(a, b, prepared["names"], inputs)
    # Porównanie AIM: B z programem, na 32 sygnałach i na próbach automatycznych.
    cases = folder / "sygnaly.npy"
    np.save(cases, np.stack(list(inputs.values())))

    def verify(reference, *extra):
        done = aim(root, "verify", folder / f"{PROGRAM}.aim", "--against", reference, "--cases", cases, "--json", *extra)
        data = json.loads(done["out"]) if done["code"] in (0, 1) else {}
        proof = data.get("verification", {})
        return dict(code=done["code"], seconds=done["seconds"], peak_mib=done["peak_mib"], structure_exact=data.get("structure", {}).get("exact"),
                    exact=proof.get("exact"), cases=proof.get("cases"), user_cases=proof.get("user_cases"), layers=len(proof.get("layers", [])),
                    error=done["err"].strip()[-300:] if done["code"] == 2 else "")
    result["aim_verify"] = verify(folder / "b.onnx", "--with-probes")
    # Kontrole: czy porównanie w ogóle potrafi wykryć błąd.
    result["controls"] = {}
    wrong = folder / "bledne.onnx"
    for name, model in controls(b).items():
        row = {}
        for optimize, threads in SETTINGS:
            row[f"optymalizacja={'tak' if optimize else 'nie'}, wątki={threads}"] = difference(
                run(a, inputs, optimize, threads), run(model, inputs, optimize, threads), inputs)
        wrong.write_bytes(model.SerializeToString())
        result["controls"][name] = dict(runs=row, detected=all(v["signals"] for v in row.values()), aim_verify_code=verify(wrong)["code"])
    wrong.unlink()
    # Jak czułe są te sygnały na zmianę jednej z 204 800 wag o najmniejszy krok.
    rng, found = np.random.default_rng(17), 0
    reference = run(a, inputs, False, 1)
    picks = [(int(rng.integers(512)), int(rng.integers(400))) for _ in range(100)]
    for pick in picks:
        found += difference(reference, run(changed(b, "filtry", nudge(*pick)), inputs, False, 1), inputs)["signals"] > 0
    result["single_weight_sensitivity"] = dict(tried=len(picks), detected=int(found))
    conversion = prepared["conversion"]
    checks = {
        "A i B te same bity": all(r["a_b"]["signals"] == 0 for r in result["comparisons"]),
        "B i C te same bity": all(r["b_c"]["signals"] == 0 for r in result["comparisons"]),
        "A i C te same bity": all(r["a_c"]["signals"] == 0 for r in result["comparisons"]),
        "bez NaN i nieskończoności": all(r["finite"] for r in result["comparisons"]),
        "te same wyniki pośrednie A i B": not result["steps_a_b"]["different"],
        "aim verify bez różnic": result["aim_verify"]["code"] == 0 and result["aim_verify"]["exact"] is True,
        "dokładnie jeden fragment graph": len(conversion["fragments"]) == 1 and conversion["fragments"][0]["operator"] == "Conv",
        "ten sam model.onnx co w kryteriach": prepared["model"]["expected"]}
    # Program w repozytorium powinien być dokładnie tym, który powstał teraz z modelu.
    kept = HERE / f"{PROGRAM}.aim"
    if kept.exists():
        checks["program taki sam jak w repozytorium"] = kept.read_bytes() == (folder / kept.name).read_bytes()
    result = dict(success=all(checks.values()), checks=checks, controls_detected=all(v["detected"] for v in result["controls"].values()),
                  **result, preparation=prepared)
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(dict(success=result["success"], checks=checks, controls={k: v["detected"] for k, v in result["controls"].items()},
                          sensitivity=result["single_weight_sensitivity"], across=result["across_settings"]), ensure_ascii=False, indent=1))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["sygnaly"]:
        print(json.dumps({k: sha256(v.tobytes()).hexdigest() for k, v in signals().items()}, ensure_ascii=False, indent=1))
    elif len(sys.argv) == 4 and sys.argv[1] == "porownaj":
        raise SystemExit(main(*sys.argv[2:]))
    else:
        raise SystemExit(__doc__)
