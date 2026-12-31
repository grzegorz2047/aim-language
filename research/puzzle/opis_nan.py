"""K5 dla Nanbeige: dołącza moduł z trzeciej rundy do programu AIM i porównuje bity.

python opis_nan.py buduj KATALOG                         po eksport_nan.py i `aim convert smol.onnx --multi -o smol.aim`
python opis_nan.py zapisy MODEL WIKI KATALOG             zapis przed pierwszym i za ostatnim użyciem, teksty końcowe
python opis_nan.py sprawdz MODEL WIKI KATALOG WYNIK      przerwane sprawdzanie można wznowić
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import dane
from nan_test import STEP, SUMS, choice, final_texts, rule, spots

HERE = Path(__file__).resolve().parent


def build(d):
    d, (A, B, c) = Path(d), choice()
    s = (d / "smol.aim").read_text("utf8")
    (d / "indukcja.aim").write_bytes((HERE / "aim/indukcja3.aim").read_bytes())

    def swap(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise ValueError(f"Nieoczekiwany program: {old!r}")
        s = s.replace(old, new)

    swap("ir 9 multi\n", 'ir 9 multi\nimport "indukcja.aim" as indukcja\n')
    rows, outs, types = ["let wzor_a = indukcja.poprzednie_slowo(ids)"], [], []
    for l, h in A + B:
        k = f"{l}_{h}"
        rows.append(f"let nr_{k} = Constant(value=i64 {h})")
        if (l, h) in B:
            numbers = zip(("poczatek", "zgodne", "wazne"), c["liczby"][f"{l}/{h}"])
            rows += [f"let {n}_{k} = Constant(value=f32 {float(v)})" for n, v in numbers]
            rows.append(f"let wzor_{k} = indukcja.podzial_uwagi(ids, wazne_slowa, pospolite_slowa, poczatek_{k}, zgodne_{k}, wazne_{k})")
            outs.append(f"wzor_{k}")
            types.append('[f32; "b", "t", "t"]')
        rows.append(f'let zgodnosc_{k} = indukcja.zgodnosc("w{l}.uwaga", nr_{k}, {"wzor_" + k if (l, h) in B else "wzor_a"})')
        outs.append(f"zgodnosc_{k}")
        types.append('[f32; "b", "t"]')
    swap("    return (wynik)", "".join(f"    {r}\n" for r in rows) + f"    return (wynik, {', '.join(outs)})")
    head, rest = s.split("\nnet smol(", 1)
    a, b = rest.split("{\n", 1)
    i = a.rindex(")")
    a = a[:i].rstrip().rstrip(",") + ", " + ", ".join(types) + a[i:]
    (d / "z_opisem.aim").write_text(head + "\nnet smol(" + a + "{\n" + b, "utf8")
    (d / "bez_opisu.aim").write_bytes((d / "smol.aim").read_bytes())
    for f in ("bez_opisu", "z_opisem"):
        subprocess.run([sys.executable, str(HERE.parents[1] / "aim.py"), "build", str(d / f"{f}.aim")], check=True)


def states(folder, wiki, d):
    from nanbeige import Nanbeige
    m, tok, (A, B, _) = Nanbeige(folder), dane.tokenizer(folder), choice()
    first, last = min(A + B)[0], max(A + B)[0]
    for kind in SUMS:
        ids = final_texts(tok, wiki, kind)
        for k in range(0, len(ids), STEP):
            path = Path(d) / f"zapis-{kind}-{k}.npz"
            if not path.exists():
                x = m.run(ids[k:k + STEP], keep=(first, last + 1), stop=last + 2)
                np.savez(Path(d) / "tmp.npz", przed=m.kept[first], za=m.kept.get(last + 1, x))
                (Path(d) / "tmp.npz").replace(path)
                print(kind, k, flush=True)


def check(folder, wiki, d, out):
    import onnxruntime as ort
    d, (A, B, c), tok = Path(d), choice(), dane.tokenizer(folder)
    if (d / "indukcja.aim").read_bytes() != (HERE / "aim/indukcja3.aim").read_bytes():
        raise SystemExit("Program zbudowano z innym opisem")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.add_session_config_entry("session.disable_prepacking", "1")     # wagi zostają na dysku, bez drugiej kopii w pamięci
    rep = {"onnxruntime": ort.__version__, "plik wag, bajtów": (d / "wagi.bin").stat().st_size}
    notes = d / "sprawdzone"
    notes.mkdir(exist_ok=True)
    data = {kind: final_texts(tok, wiki, kind) for kind in SUMS}
    for name in ("bez_opisu", "z_opisem"):          # po kolei, bo dwa programy naraz nie mieszczą się w pamięci
        s = ort.InferenceSession(str(d / f"{name}.onnx"), opt, providers=["CPUExecutionProvider"])
        names = [o.name for o in s.get_outputs()]
        for kind, ids in data.items():
            for k in range(0, len(ids), STEP):
                path = notes / f"{name}-{kind}-{k}.json"
                if path.exists():
                    continue
                with np.load(d / f"zapis-{kind}-{k}.npz") as z:
                    before, after = z["przed"], z["za"]
                rows = []
                for i, row in enumerate(ids[k:k + STEP]):
                    got = dict(zip(names, s.run(None, {"ids": row[None], "zapis": before[i][None]})))
                    if not all(np.isfinite(v).all() for v in got.values()):
                        raise SystemExit(f"Nieskończona wartość: {kind} {k + i}")
                    y, where = got["wynik"], np.append(spots(row[None], kind)[0], False)
                    r = {"sha": sha256(y.tobytes()).hexdigest(), "liczb": y.size,
                         "od NumPy": float(np.abs(y[0] - after[i]).max() / np.abs(y).max())}
                    if name == "z_opisem":
                        r["wzór"] = max(float(np.abs(got[f"wzor_{l}_{h}"] - rule(row[None], c["liczby"][f"{l}/{h}"])).max()) for l, h in B)
                        r["zgodność"] = {f"{l}/{h}": [float(got[f"zgodnosc_{l}_{h}"][0][where].sum()), int(where.sum())] for l, h in A + B}
                    rows.append(r)
                path.write_text(json.dumps(rows), "utf8")
                print(name, kind, k, flush=True)
        del s
    ok = True
    for kind, ids in data.items():
        x, y = ([r for k in range(0, len(ids), STEP) for r in json.loads((notes / f"{n}-{kind}-{k}.json").read_text())]
                for n in ("bez_opisu", "z_opisem"))
        same, gap = sum(a["sha"] == b["sha"] for a, b in zip(x, y)), max(r["wzór"] for r in y)
        ok &= same == len(ids) and gap <= 1e-6
        mean = lambda p: sum(r["zgodność"][p][0] for r in y) / sum(r["zgodność"][p][1] for r in y)
        rep[kind] = {"tekstów": len(ids), "identyczne wyniki": same, "porównanych liczb": sum(r["liczb"] for r in x),
                     "największa różnica wzoru od NumPy": gap, "największa względna różnica od nanbeige.py": max(r["od NumPy"] for r in x),
                     "SHA-256 wyników": sha256("".join(r["sha"] for r in x).encode()).hexdigest(),
                     "średnia zgodność uwagi z regułą": {p: mean(p) for p in y[0]["zgodność"]}}
    rep["K5"] = ok
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"buduj": build, "zapisy": states, "sprawdz": check}[sys.argv[1]](*sys.argv[2:])
