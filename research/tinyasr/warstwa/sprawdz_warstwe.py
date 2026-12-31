"""Porównaj co do bitu warstwę: A (oryginał), B (przygotowany ONNX) i C (zbudowany z AIM).

  python sprawdz_warstwe.py wejscia MODEL.onnx                  wypisz SHA-256 48 ustalonych wejść
  python sprawdz_warstwe.py porownaj MODEL.onnx KATALOG WYNIK.json   KATALOG pochodzi z przygotuj_warstwe.py

Kod wyjścia 0 oznacza spełnione kryteria, a 1 niepowodzenie albo wynik częściowy.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from przygotuj_warstwe import (END, FIXED, HERE, LENGTH, POLISH, PROGRAM, START, WEIGHTS, WIDTH, aim, between, digest, inputs_of, must)
from sprawdz import SETTINGS, changed, difference, processor, run, session, signals  # Z katalogu cechy.

LANGUAGE = np.array([POLISH], np.int64)


def label(optimize, threads):
    return f"optymalizacja={'tak' if optimize else 'nie'}, wątki={threads}"


def exposed(model, names, threads=1):
    copy = onnx.ModelProto()
    copy.CopyFrom(model)
    del copy.graph.output[:]
    copy.graph.output.extend(helper.make_empty_tensor_value_info(k) for k in names)
    return session(copy, False, threads)


def thread_effect(a, names, inputs):
    """Które działania oryginału zmieniają bity po przejściu z jednego wątku na cztery. To cecha ONNX Runtime."""
    order = [o for n in a.graph.node for o in n.output if o in names]
    kinds = {o: n.op_type for n in a.graph.node for o in n.output}
    makers = {o: list(n.input) for n in a.graph.node for o in n.output}
    one, four = exposed(a, order, 1), exposed(a, order, 4)
    changed_by, sources = Counter(), Counter()
    for x in inputs.values():
        moved = {k for k, p, q in zip(order, one.run(None, {START: x}), four.run(None, {START: x}), strict=True) if p.tobytes() != q.tobytes()}
        changed_by.update(moved)
        # Źródło: wynik się zmienił, choć wszystkie argumenty były takie same.
        sources.update(k for k in moved if not any(i in moved for i in makers[k]))
    return dict(compared=len(order), changed_steps=len(changed_by), sources=[dict(a=k, operator=kinds[k], inputs=sources[k]) for k in order if k in sources])


def steps(a, b, names, inputs):
    """Wyniki pośrednie A i B po każdym działaniu, które jest w obu, oraz stałe zależne od liczby ramek."""
    order = [o for n in a.graph.node for o in n.output if o in names]
    constants = {t.name: numpy_helper.to_array(t) for t in b.graph.initializer}
    left, right = exposed(a, [*order, *LENGTH]), exposed(b, [names[k] for k in order])
    count, fixed = dict.fromkeys(order, 0), dict.fromkeys(LENGTH, 0)
    for x in inputs.values():
        got = left.run(None, {START: x})
        for k, p, q in zip(order, got, right.run(None, {"wejscie": x}), strict=False):
            count[k] += p.dtype != q.dtype or p.shape != q.shape or p.tobytes() != q.tobytes()
        for k, p in zip(LENGTH, got[len(order):], strict=True):
            q = constants[LENGTH[k]]
            # Kształt ma w A zapis -1, więc porównujemy całą tablicę, tak jak pozostałe stałe.
            fixed[k] += p.dtype != q.dtype or p.shape != q.shape or p.tobytes() != q.tobytes()
    kinds = {o: n.op_type for n in a.graph.node for o in n.output}
    return dict(compared=len(order), different=[dict(a=k, operator=kinds[k], inputs=v) for k, v in count.items() if v],
                length_only={k: dict(b=LENGTH[k], operator=kinds[k], different_inputs=v) for k, v in fixed.items()})


def controls(b):
    """Celowe błędy ustalone przed pierwszym porównaniem."""
    def nudge(v):
        v[100, 200] = np.nextafter(v[100, 200], np.float32(np.inf))
    return {"waga mnozenie2_W[100, 200] o najmniejszy krok": changed(b, "mnozenie2_W", nudge),
            "głowice 0 i 1 zamienione tylko w pytaniach": changed(b, "kolumny_pytan", lambda v: v[[*range(32, 64), *range(32), *range(64, 128)]]),
            "filtr splotu 1 wstecz przesunięty o ramkę": changed(b, "splot1_wstecz", lambda v: np.roll(v, 1, axis=2)),
            "końcowe obejście 1-x zamiast x": changed(b, "ile_nowego_na_koncu", lambda v: 1 - v),
            "tabela położeń przesunięta o jeden": changed(b, "tabela_polozen", lambda v: np.roll(v, 1, axis=0)),
            "numery ramek od końca przesunięte o jeden": changed(b, "ramki_od_konca", lambda v: np.minimum(v + 1, 31)),
            "stała odejmij_R o najmniejszy krok": changed(b, "odejmij_R", lambda v: np.nextafter(v, np.float32(np.inf)))}


def sensitivity(a, b, inputs):
    """100 losowych wag (ziarno 17), każda zmieniona osobno o najmniejszy krok. Dla niewykrytych: gdzie zmiana zanikła."""
    rng = np.random.default_rng(17)
    arrays = {t.name: numpy_helper.to_array(t) for t in b.graph.initializer}
    learned = [k for k in WEIGHTS.values()]
    ends = np.cumsum([arrays[k].size for k in learned])
    reference = run(a, inputs, False, 1)
    order = [n.output[0] for n in b.graph.node]
    kinds = {n.output[0]: n.op_type for n in b.graph.node}
    base = None
    detected, missed = Counter(), []
    for pick in rng.integers(ends[-1], size=100):
        which = int(np.searchsorted(ends, pick, side="right"))
        name, at = learned[which], int(pick - (ends[which - 1] if which else 0))

        def nudge(v):
            v.flat[at] = np.nextafter(v.flat[at], np.float32(np.inf))
        model = changed(b, name, nudge)
        found = difference(reference, run(model, inputs, False, 1), inputs)["signals"]
        if found:
            detected[name] += 1
            continue
        if base is None:
            work = exposed(b, order)
            base = [work.run(None, {"wejscie": x}) for x in inputs.values()]
        work, moved = exposed(model, order), set()
        for x, before in zip(inputs.values(), base, strict=True):
            moved |= {k for k, p, q in zip(order, before, work.run(None, {"wejscie": x}), strict=True) if p.tobytes() != q.tobytes()}
        moved = [k for k in order if k in moved]
        last = moved[-1] if moved else None
        missed.append(dict(weight=name, index=[int(i) for i in np.unravel_index(at, arrays[name].shape)], value=float(arrays[name].flat[at]),
                           changed_steps=len(moved), last_changed=last, last_operator=kinds.get(last)))
    return dict(tried=100, population=int(ends[-1]), detected=sum(detected.values()), detected_by_weight=dict(detected), undetected=missed)


def rebuilt(root, folder):
    """Zbuduj program jeszcze raz w pustym katalogu. C ma być dokładnie tym plikiem, a nie np. kopią B."""
    with tempfile.TemporaryDirectory() as temporary:
        for name in (f"{PROGRAM}.aim", f"{PROGRAM}.weights.safetensors", f"{PROGRAM}.conv1.onnx", f"{PROGRAM}.conv2.onnx"):
            shutil.copy(folder / name, temporary)
        must(aim(root, "build", Path(temporary) / f"{PROGRAM}.aim"))
        return digest(Path(temporary) / f"{PROGRAM}.onnx")


def in_encoder(model, c):
    """Wynik C wstawiony do całego oryginalnego kodera w miejsce tej warstwy. Porównaj wyjście kodera."""
    loop = next(n for n in model.graph.node if n.op_type == "Loop")
    frames = loop.attribute[0].g.node[0].input[0]  # Pierwsze Gather pętli czyta ramkę kodera.
    whole, rest = between(model, frames, {}), between(model, frames, {END: WIDTH})
    taps = onnx.ModelProto()
    taps.CopyFrom(whole)
    del taps.graph.output[:]
    taps.graph.output.extend(helper.make_tensor_value_info(k, onnx.TensorProto.FLOAT, None) for k in (START, END))
    needs = [v.name for v in rest.graph.input]
    result, sounds = dict(output=frames, nodes=len(whole.graph.node), nodes_after_layer=len(rest.graph.node), inputs_after_layer=needs, runs=[]), signals()
    for optimize, threads in SETTINGS:
        one, two, three = (session(m, optimize, threads) for m in (whole, rest, taps))
        layer = session(c, optimize, threads)
        end, ours, original, ended = [], [], [], []
        for x in sounds.values():
            feed = {"input_values": x, "language": LANGUAGE}
            start, inner = three.run([START, END], feed)
            made = layer.run(None, {"wejscie": start})[0]
            ours.append(made)
            original.append(inner)
            end.append(one.run(None, feed)[0])
            ended.append(two.run(None, {k: v for k, v in {**feed, END: made, START: start}.items() if k in needs})[0])
        row = dict(optimize=optimize, threads=threads, shape=list(end[0].shape), layer=difference(original, ours, sounds), encoder=difference(end, ended, sounds),
                   finite=all(np.isfinite(v).all() for v in end))
        result["runs"].append(row)
        if not result.get("control"):
            # Czy wyjście kodera w ogóle zauważa zmianę jednej liczby z 8832 o najmniejszy krok.
            moved = []
            for x, made in zip(sounds.values(), ours, strict=True):
                made = made.copy()
                made[20, 100] = np.nextafter(made[20, 100], np.float32(np.inf))
                moved.append(two.run(None, {k: v for k, v in {"input_values": x, "language": LANGUAGE, END: made}.items() if k in needs})[0])
            result["control"] = dict(change="wyjście warstwy [20, 100] o najmniejszy krok", **difference(end, moved, sounds))
    return result


def main(source, folder, out):
    folder, root = Path(folder).resolve(), HERE.parents[2]
    prepared = json.loads((folder / "przygotowanie.json").read_text(encoding="utf-8"))
    for name, info in prepared["files"].items():
        if digest(folder / name) != info["sha256"]:
            raise SystemExit(f"Plik {name} zmienił się po przygotowaniu.")
    if digest(source) != prepared["model"]["sha256"]:
        raise SystemExit("Katalog powstał z innego modelu.")
    fixed_inputs = json.loads((HERE / "wejscia.json").read_text(encoding="utf-8"))
    inputs = dict(zip(prepared["inputs"], np.load(folder / "wejscia.npy"), strict=True))
    shas = {k: sha256(v.tobytes()).hexdigest() for k, v in inputs.items()}
    model = onnx.load(source)
    a, b, c = (onnx.load(folder / name) for name in ("a.onnx", "b.onnx", f"{PROGRAM}.onnx"))
    result = dict(environment=dict(python=platform.python_version(), numpy=np.__version__, onnx=onnx.__version__, onnxruntime=ort.__version__,
                                   processor=processor(), system=platform.system()), comparisons=[], across_settings=[])
    outputs, base = {}, None
    for optimize, threads in SETTINGS:
        setting = dict(optimize=optimize, threads=threads)
        x, y, z = (run(m, inputs, optimize, threads) for m in (a, b, c))
        result["comparisons"].append(dict(
            **setting, finite=all(np.isfinite(v).all() for group in (x, y, z) for v in group), a_b=difference(x, y, inputs),
            b_c=difference(y, z, inputs), a_c=difference(x, z, inputs), a_again=difference(x, run(a, inputs, optimize, threads), inputs)))
        base = base or x
        result["across_settings"].append(dict(**setting, against="bez optymalizacji, 1 wątek", **difference(base, x, inputs)))
        outputs[label(optimize, threads)] = {k: sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in zip(inputs, z)}
    result["distinct"] = dict(inputs=len(set(shas.values())), outputs=len(set(next(iter(outputs.values())).values())))
    result["output_sha256"] = {"każde ustawienie": next(iter(outputs.values()))} if len({json.dumps(v) for v in outputs.values()}) == 1 else outputs
    result["thread_effect"] = thread_effect(a, prepared["names"], inputs)
    result["steps_a_b"] = steps(a, b, prepared["names"], inputs)
    tables = [{t.name: numpy_helper.to_array(t).tobytes() for t in m.graph.initializer} for m in (model, a, b, c)]
    copied = {**WEIGHTS, **FIXED}
    # Dodane po przeglądzie: porównanie obejmuje każdy wynik B, a C ma też te same stałe zależne od liczby ramek.
    result["steps_a_b"]["complete"] = set(prepared["names"].values()) == {o for n in b.graph.node for o in n.output}
    result["length_only_same_in_c"] = all(tables[2][k] == tables[3][k] for k in LENGTH.values())
    result["rebuilt_onnx_sha256"] = rebuilt(root, folder)
    result["copied_constants"] = dict(checked=len(copied), different=[old for old, new in copied.items()
                                                                       if len({tables[0][old], tables[1].get(old, tables[0][old]), tables[2][new], tables[3][new]}) != 1])

    def verify(reference, *extra):
        done = aim(root, "verify", folder / f"{PROGRAM}.aim", "--against", reference, "--cases", folder / "wejscia.npy", "--json", *extra)
        data = json.loads(done["out"]) if done["code"] in (0, 1) else {}
        proof = data.get("verification", {})
        return dict(code=done["code"], seconds=done["seconds"], peak_mib=done["peak_mib"], structure_exact=data.get("structure", {}).get("exact"),
                    exact=proof.get("exact"), cases=proof.get("cases"), user_cases=proof.get("user_cases"), layers=len(proof.get("layers", [])),
                    error=done["err"].strip()[-300:] if done["code"] == 2 else "")
    result["aim_verify"] = verify(folder / "b.onnx", "--with-probes")
    result["in_encoder"] = in_encoder(model, c)
    result["controls"] = {}
    wrong = folder / "bledne.onnx"
    reference = {setting: run(a, inputs, *setting) for setting in SETTINGS}
    for name, bad in controls(b).items():
        row = {label(*setting): difference(reference[setting], run(bad, inputs, *setting), inputs) for setting in SETTINGS}
        wrong.write_bytes(bad.SerializeToString())
        result["controls"][name] = dict(runs=row, detected=all(v["signals"] for v in row.values()), aim_verify_code=verify(wrong)["code"])
    wrong.unlink()
    result["single_weight_sensitivity"] = sensitivity(a, b, inputs)
    kinds = [n.op_type for n in c.graph.node]
    pairs = ("a_b", "b_c", "a_c")
    checks = {
        "A i B te same bity": all(r["a_b"]["signals"] == 0 for r in result["comparisons"]),
        "B i C te same bity": all(r["b_c"]["signals"] == 0 for r in result["comparisons"]),
        "A i C te same bity": all(r["a_c"]["signals"] == 0 for r in result["comparisons"]),
        "bez NaN i nieskończoności": all(r["finite"] for r in [*result["comparisons"], *result["in_encoder"]["runs"]]),
        "te same wyniki pośrednie A i B": not result["steps_a_b"]["different"] and result["steps_a_b"]["complete"],
        "te same stałe zależne od liczby ramek": all(not v["different_inputs"] for v in result["steps_a_b"]["length_only"].values()) and result["length_only_same_in_c"],
        "C to ponownie zbudowany program": result["rebuilt_onnx_sha256"] == digest(folder / f"{PROGRAM}.onnx"),
        "stałe skopiowane z modelu bez zmian": not result["copied_constants"]["different"],
        "aim verify bez różnic": result["aim_verify"]["code"] == 0 and result["aim_verify"]["exact"] is True,
        "fragmenty graph to tylko 4 sploty": kinds.count("Conv") == 4 and [f["operator"] for f in prepared["conversion"]["fragments"]] == ["Conv"] * 4,
        "ta sama warstwa w całym koderze": all(r["layer"]["signals"] == 0 for r in result["in_encoder"]["runs"]),
        "to samo wyjście całego kodera": all(r["encoder"]["signals"] == 0 for r in result["in_encoder"]["runs"]),
        "ten sam model.onnx co w kryteriach": prepared["model"]["expected"],
        "te same wejścia co w kryteriach": shas == fixed_inputs}
    # Wynik jest częściowy tylko wtedy, gdy zawodzą wyłącznie przebiegi z włączonymi optymalizacjami.
    outputs_only = {"A i B te same bity", "B i C te same bity", "A i C te same bity", "aim verify bez różnic", "ta sama warstwa w całym koderze",
                    "to samo wyjście całego kodera"}
    plain = [r for r in result["comparisons"] if not r["optimize"]]
    plain_encoder = [r for r in result["in_encoder"]["runs"] if not r["optimize"]]
    success = all(checks.values())
    status = "sukces" if success else "wynik częściowy: zgodność tylko bez optymalizacji" if (
        all(ok for name, ok in checks.items() if name not in outputs_only) and result["aim_verify"]["structure_exact"]
        and all(r[k]["signals"] == 0 for r in plain for k in pairs)
        and all(r[k]["signals"] == 0 for r in plain_encoder for k in ("layer", "encoder"))) else "brak sukcesu"
    repository = (HERE / f"{PROGRAM}.aim").read_bytes() == (folder / f"{PROGRAM}.aim").read_bytes()
    result = dict(status=status, checks=checks, program_same_as_repository=repository, **result, preparation=prepared)
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    weak = result["single_weight_sensitivity"]
    print(json.dumps(dict(status=status, checks=checks, program_same_as_repository=repository, controls={k: v["detected"] for k, v in result["controls"].items()},
                          detected=f"{weak['detected']} ze 100", encoder_control=result["in_encoder"]["control"]["signals"],
                          across={label(r["optimize"], r["threads"]): r["values"] for r in result["across_settings"]}), ensure_ascii=False, indent=1))
    return 0 if success else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "wejscia":
        print(json.dumps({k: sha256(v.tobytes()).hexdigest() for k, v in inputs_of(onnx.load(sys.argv[2])).items()}, ensure_ascii=False, indent=1))
    elif len(sys.argv) == 5 and sys.argv[1] == "porownaj":
        raise SystemExit(main(*sys.argv[2:]))
    else:
        raise SystemExit(__doc__)
