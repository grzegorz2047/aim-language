"""Bity w drugiej rundzie Nanbeige: jeden wspólny wzór w AIM i jego zgodność z uwagą 80 klocków.

python opis_wiele.py buduj KATALOG                     po eksport_nan.py i `aim convert smol.onnx --multi -o smol.aim`
python opis_wiele.py sprawdz MODEL WIKI KATALOG WYNIK  przerwane sprawdzanie można wznowić

KATALOG zawiera użycia warstw od pierwszego do ostatniego klocka (eksport_nan.py MODEL KATALOG 2 43).
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import dane
from nan_test import STEP, spots
from nan_wiele import MAIN, SUMS, blocks, choice, final_texts, rule
from nanbeige import Nanbeige

HERE = Path(__file__).resolve().parent


def build(d):
    d, S, numbers = Path(d), blocks(MAIN), choice()["wspólne"]
    s = (d / "smol.aim").read_text("utf8")
    (d / "indukcja.aim").write_bytes((HERE / "aim/indukcja3.aim").read_bytes())

    def swap(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise ValueError(f"Nieoczekiwany program: {old!r}")
        s = s.replace(old, new)

    swap("ir 9 multi\n", 'ir 9 multi\nimport "indukcja.aim" as indukcja\n')
    rows = [f"let {n}_b = Constant(value=f32 {float(v)})" for n, v in zip(("poczatek", "zgodne", "wazne"), numbers)]
    rows.append("let wzor_b = indukcja.podzial_uwagi(ids, wazne_slowa, pospolite_slowa, poczatek_b, zgodne_b, wazne_b)")
    rows += [f"let nr_{h} = Constant(value=i64 {h})" for h in sorted({h for _, h in S})]
    rows += [f'let zgodnosc_{l}_{h} = indukcja.zgodnosc("w{l}.uwaga", nr_{h}, wzor_b)' for l, h in S]
    outs = ["wzor_b"] + [f"zgodnosc_{l}_{h}" for l, h in S]
    types = ['[f32; "b", "t", "t"]'] + ['[f32; "b", "t"]'] * len(S)
    swap("    return (wynik)", "".join(f"    {r}\n" for r in rows) + f"    return (wynik, {', '.join(outs)})")
    head, rest = s.split("\nnet smol(", 1)
    a, b = rest.split("{\n", 1)
    i = a.rindex(")")
    a = a[:i].rstrip().rstrip(",") + ", " + ", ".join(types) + a[i:]
    (d / "z_opisem.aim").write_text(head + "\nnet smol(" + a + "{\n" + b, "utf8")
    (d / "bez_opisu.aim").write_bytes((d / "smol.aim").read_bytes())
    for f in ("bez_opisu", "z_opisem"):
        subprocess.run([sys.executable, str(HERE.parents[1] / "aim.py"), "build", str(d / f"{f}.aim")], check=True)


def check(folder, wiki, d, out):
    import onnxruntime as ort
    d, S, tok = Path(d), blocks(MAIN), dane.tokenizer(folder)
    if (d / "indukcja.aim").read_bytes() != (HERE / "aim/indukcja3.aim").read_bytes():
        raise SystemExit("Program zbudowano z innym opisem")
    first, last = S[0][0], S[-1][0]
    data, notes = {k: final_texts(tok, wiki, k) for k in SUMS}, d / f"sprawdzone-{sha256((d / 'z_opisem.aim').read_bytes()).hexdigest()[:12]}"
    notes.mkdir(exist_ok=True)
    for kind, ids in data.items():              # wejście i wyjście tych użyć policzone w NumPy
        for k in range(0, len(ids), STEP):
            path = d / f"zapis-{kind}-{k}.npz"
            if not path.exists():
                m = Nanbeige(folder)
                x = m.run(ids[k:k + STEP], keep=(first,), stop=last + 1)
                np.savez(d / "tmp.npz", przed=m.kept[first], za=x)
                (d / "tmp.npz").replace(path)
                print("zapis", kind, k, flush=True)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.add_session_config_entry("session.disable_prepacking", "1")     # wagi zostają na dysku, bez drugiej kopii w pamięci
    for name in ("bez_opisu", "z_opisem"):
        s = None
        for kind, ids in data.items():
            for i, row in enumerate(ids):
                path = notes / f"{name}-{kind}-{i}.json"
                if path.exists():
                    continue
                s = s or ort.InferenceSession(str(d / f"{name}.onnx"), opt, providers=["CPUExecutionProvider"])
                with np.load(d / f"zapis-{kind}-{i // STEP * STEP}.npz") as z:
                    before, after = z["przed"][i % STEP], z["za"][i % STEP]
                got = dict(zip([o.name for o in s.get_outputs()], s.run(None, {"ids": row[None], "zapis": before[None]})))
                if not all(np.isfinite(v).all() for v in got.values()):
                    raise SystemExit(f"Nieskończona wartość: {kind} {i}")
                y, where = got["wynik"], np.append(spots(row[None], kind)[0], False)
                r = {"sha": sha256(y.tobytes()).hexdigest(), "liczb": y.size, "od NumPy": float(np.abs(y[0] - after).max() / np.abs(y).max())}
                if name == "z_opisem":
                    r["wzór"] = float(np.abs(got["wzor_b"] - rule(row[None], choice()["wspólne"])).max())
                    r["miejsc"] = int(where.sum())
                    r["zgodność"] = {f"{l}/{h}": float(got[f"zgodnosc_{l}_{h}"][0][where].sum()) for l, h in S}
                path.write_text(json.dumps(r), "utf8")
                print(name, kind, i, flush=True)
    rep, ok = {"onnxruntime": ort.__version__, "użycia warstw": [first, last], "plik wag, bajtów": (d / "wagi.bin").stat().st_size}, True
    for kind, ids in data.items():
        x, y = ([json.loads((notes / f"{n}-{kind}-{i}.json").read_text("utf8")) for i in range(len(ids))] for n in ("bez_opisu", "z_opisem"))
        same, gap = sum(a["sha"] == b["sha"] for a, b in zip(x, y)), max(r["wzór"] for r in y)
        ok &= same == len(ids) and gap <= 1e-6
        rep[kind] = {"tekstów": len(ids), "identyczne wyniki": same, "porównanych liczb": sum(r["liczb"] for r in x),
                     "największa różnica wzoru od NumPy": gap, "największa względna różnica od nanbeige.py": max(r["od NumPy"] for r in x),
                     "SHA-256 wyników": sha256("".join(r["sha"] for r in x).encode()).hexdigest(),
                     "średnia zgodność uwagi z regułą": {p: sum(r["zgodność"][p] for r in y) / sum(r["miejsc"] for r in y) for p in y[0]["zgodność"]}}
    rep["bity"] = ok
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"buduj": build, "sprawdz": check}[sys.argv[1]](*sys.argv[2:])
