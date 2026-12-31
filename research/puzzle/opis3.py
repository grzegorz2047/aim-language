"""K5 trzeciej rundy: jeden moduł opisu dla obu modeli i porównanie bitów.

python opis3.py tabele KATALOG NAZWA                dopisuje tabele słów do smol.onnx przed `aim convert --multi`
python opis3.py buduj KATALOG NAZWA
python opis3.py sprawdz KATALOG NAZWA MODEL WIKI POMIAR WYNIK

KATALOG ma pliki z eksport.py (smol) albo eksport_lfm.py (lfm), a POMIAR to katalog z runda3.py licz.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import dane
from regula3 import NUMBERS, rule_b3, saved
from runda3 import SIDES, STEP, SUMS, places, texts

HERE = Path(__file__).resolve().parent


def add_tables(d, name):
    import onnx
    from onnx import numpy_helper as nh
    path = Path(d) / "smol.onnx"
    m = onnx.load(path, load_external_data=False)
    for n, t in zip(("wazne_slowa", "pospolite_slowa"), saved(name)):
        m.graph.initializer.append(nh.from_array(t, n))
    onnx.save(m, path)


def build(d, name):
    d = Path(d)
    s = (d / "smol.aim").read_text("utf8")
    (d / "indukcja.aim").write_bytes((HERE / "aim/indukcja3.aim").read_bytes())

    def swap(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise ValueError(f"Nieoczekiwany program: {old!r}")
        s = s.replace(old, new)

    swap("ir 9 multi\n", 'ir 9 multi\nimport "indukcja.aim" as indukcja\n')
    rows, outs, types = [], [], []
    if name == "smol":
        rows += ["let wzor_a = indukcja.poprzednie_slowo(ids)", "let nr_16_0 = Constant(value=i64 0)",
                 'let zgodnosc_16_0 = indukcja.zgodnosc("w16.uwaga", nr_16_0, wzor_a)']
        outs.append("zgodnosc_16_0")
    else:
        rows.append('let udzial_13_s1 = indukcja.udzial_poprzedniego("w13.zbior", "w13.c")')
        outs.append("udzial_13_s1")
    types.append('[f32; "b", "t"]')
    for l, h in SIDES[name].B:
        k = f"{l}_{h}"
        rows += [f"let {n}_{k} = Constant(value=f32 {float(v)})" for n, v in zip(("poczatek", "zgodne", "wazne"), NUMBERS[l, h])]
        rows += [f"let wzor_{k} = indukcja.podzial_uwagi(ids, wazne_slowa, pospolite_slowa, poczatek_{k}, zgodne_{k}, wazne_{k})",
                 f"let nr_{k} = Constant(value=i64 {h})", f'let zgodnosc_{k} = indukcja.zgodnosc("w{l}.uwaga", nr_{k}, wzor_{k})']
        outs += [f"wzor_{k}", f"zgodnosc_{k}"]
        types += ['[f32; "b", "t", "t"]', '[f32; "b", "t"]']
    out = "logity" if name == "smol" else "wynik"
    swap(f"    return ({out})", "".join(f"    {r}\n" for r in rows) + f"    return ({out}, {', '.join(outs)})")
    head, rest = s.split("\nnet smol(", 1)
    a, b = rest.split("{\n", 1)
    i = a.rindex(")")
    a = a[:i].rstrip().rstrip(",") + ", " + ", ".join(types) + a[i:]
    (d / "z_opisem.aim").write_text(head + "\nnet smol(" + a + "{\n" + b, "utf8")
    (d / "bez_opisu.aim").write_bytes((d / "smol.aim").read_bytes())
    for f in ("bez_opisu", "z_opisem"):
        subprocess.run([sys.executable, str(HERE.parents[1] / "aim.py"), "build", str(d / f"{f}.aim")], check=True)


def check(d, name, folder, wiki, measured, out):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    s0, s1 = (ort.InferenceSession(str(Path(d) / f"{n}.onnx"), opt, providers=["CPUExecutionProvider"])
              for n in ("bez_opisu", "z_opisem"))
    names, rep = [o.name for o in s1.get_outputs()], {"onnxruntime": ort.__version__}
    if (Path(d) / "indukcja.aim").read_bytes() != (HERE / "aim/indukcja3.aim").read_bytes():
        raise SystemExit("Program zbudowano z innym opisem")
    for kind, (ids, _) in texts(name, folder, wiki).items():
        if dane.digest(ids) != SUMS[name][kind]:
            raise SystemExit("Inne teksty końcowe niż w KRYTERIA-3.md")
        same = total = 0
        far, gap, fit, digest = 0.0, 0.0, {n: [] for n in names[1:] if not n.startswith("wzor")}, sha256()
        for i, row in enumerate(ids):
            x = {"ids": row[None]}
            if name == "lfm":
                if i % STEP == 0:
                    with np.load(Path(measured) / f"zapis-{kind}-{i}.npz") as z:
                        before, after = z["przed"], z["za"]
                x["zapis"] = before[i % STEP][None]
            ref, got = s0.run(None, x)[0], dict(zip(names, s1.run(None, x)))
            same += ref.tobytes() == got[names[0]].tobytes()
            total += ref.size
            digest.update(ref.tobytes())
            if name == "lfm":
                far = max(far, float(np.abs(ref[0] - after[i % STEP]).max() / np.abs(ref).max()))
            if not all(np.isfinite(v).all() for v in (ref, *got.values())):
                raise SystemExit(f"Nieskończona wartość: {kind} {i}")
            for l, h in SIDES[name].B:
                gap = max(gap, float(np.abs(got[f"wzor_{l}_{h}"] - rule_b3(row[None], name, (l, h))).max()))
            where = np.append(places(row[None])[0], False) if kind == "tekst" else np.arange(len(row)) > 32
            for n in fit:
                fit[n].append(got[n][0][where])
        rep[kind] = {"tekstów": len(ids), "identyczne wyniki": same, "porównanych liczb": total,
                     "największa różnica wzoru od NumPy": gap, "SHA-256 wyników": digest.hexdigest(),
                     "średnio": {n: float(np.concatenate(v).mean()) for n, v in fit.items()}}
        if name == "lfm":
            rep[kind]["największa względna różnica od lfm.py"] = far
    rep["K5"] = all(r["identyczne wyniki"] == r["tekstów"] and r["największa różnica wzoru od NumPy"] <= 1e-6
                    for r in rep.values() if isinstance(r, dict))
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"tabele": add_tables, "buduj": build, "sprawdz": check}[sys.argv[1]](*sys.argv[2:])
