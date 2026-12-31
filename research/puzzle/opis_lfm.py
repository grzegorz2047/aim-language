"""K5 dla LFM3: dołącza opis obwodu do programu AIM i sprawdza, czy warstwy 13-22 dają te same bity.

python opis_lfm.py buduj KATALOG                    KATALOG zawiera smol.aim z eksport_lfm.py i `aim convert --multi`
python opis_lfm.py zapisy MODEL WIKI KATALOG        zapisy przed warstwą 13 i za warstwą 22 z lfm.py
python opis_lfm.py sprawdz MODEL WIKI KATALOG WYNIK
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
B, FIRST, LAST = [(14, 5), (22, 14)], 13, 22


def build(d):
    d = Path(d)
    s = (d / "smol.aim").read_text("utf8")
    (d / "indukcja.aim").write_bytes((HERE / "aim/indukcja_lfm3.aim").read_bytes())

    def swap(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise ValueError(f"Nieoczekiwany program: {old!r}")
        s = s.replace(old, new)

    swap("ir 9 multi\n", 'ir 9 multi\nimport "indukcja.aim" as indukcja\n')
    rows = ["let wzor_b = indukcja.po_wczesniejszym(ids)",
            f'let udzial_{FIRST}_s1 = indukcja.udzial_poprzedniego("w{FIRST}.zbior", "w{FIRST}.c")']
    outs = ["wzor_b", f"udzial_{FIRST}_s1"]
    for l, h in B:
        rows += [f"let nr_{l}_{h} = Constant(value=i64 {h})",
                 f'let zgodnosc_{l}_{h} = indukcja.zgodnosc("w{l}.uwaga", nr_{l}_{h}, wzor_b)']
        outs.append(f"zgodnosc_{l}_{h}")
    swap("    return (wynik)", "".join(f"    {r}\n" for r in rows) + f"    return (wynik, {', '.join(outs)})")
    types = ['[f32; "b", "t", "t"]'] + ['[f32; "b", "t"]'] * 3
    head, rest = s.split("\nnet smol(", 1)
    a, b = rest.split("{\n", 1)
    i = a.rindex(")")
    a = a[:i].rstrip().rstrip(",") + ", " + ", ".join(types) + a[i:]
    (d / "lfm3_z_opisem.aim").write_text(head + "\nnet smol(" + a + "{\n" + b, "utf8")
    (d / "lfm3_bez_opisu.aim").write_bytes((d / "smol.aim").read_bytes())
    for f in ("lfm3_bez_opisu", "lfm3_z_opisem"):
        subprocess.run([sys.executable, str(HERE.parents[1] / "aim.py"), "build", str(d / f"{f}.aim")], check=True)


def all_texts(folder, wiki):
    import dane
    from lfm_test import SUMS, texts
    tok = dane.tokenizer(folder)
    got = {k: texts(tok, wiki, k, True) for k in SUMS}
    if {k: dane.digest(v) for k, v in got.items()} != SUMS:
        raise SystemExit("Inne teksty końcowe niż w KRYTERIA-LFM3.md")
    return got


def states(folder, wiki, d):
    from lfm import Lfm
    m = Lfm(folder)
    for kind, ids in all_texts(folder, wiki).items():
        for k in range(0, len(ids), 16):
            m.run(ids[k:k + 16])
            np.savez(Path(d) / f"zapis-{kind}-{k}.npz", przed=m.kept[FIRST], za=m.kept[LAST + 1])


def check(folder, wiki, d, out):
    import onnxruntime as ort
    from lfm_test import common
    from obwod import rule_b
    from regula2 import rule_b2
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    s0, s1 = (ort.InferenceSession(str(Path(d) / f"{n}.onnx"), opt, providers=["CPUExecutionProvider"])
              for n in ("lfm3_bez_opisu", "lfm3_z_opisem"))
    names, rep = [o.name for o in s1.get_outputs()], {"onnxruntime": ort.__version__}
    for kind, ids in all_texts(folder, wiki).items():
        same = rules = total = 0
        far, fit, digest = 0.0, {n: [] for n in names[2:]}, sha256()
        for i, row in enumerate(ids):
            if i % 16 == 0:
                z = np.load(Path(d) / f"zapis-{kind}-{i}.npz")
                before, after = z["przed"], z["za"]
            x = {"ids": row[None], "zapis": before[i % 16][None]}
            ref, got = s0.run(None, x)[0], dict(zip(names, s1.run(None, x)))
            same += ref.tobytes() == got["wynik"].tobytes()
            total += ref.size
            digest.update(ref.tobytes())
            far = max(far, float(np.abs(ref[0] - after[i % 16]).max() / np.abs(ref).max()))
            rules += np.array_equal(got["wzor_b"], rule_b2(row[None], common()))
            where = rule_b(row[None], last=False)[1][0] if kind == "tekst" else np.arange(len(row)) > 32
            for n in fit:
                fit[n].append(got[n][0][np.arange(len(row)) > 0 if n.startswith("udzial") else where])
        rep[kind] = {"tekstów": len(ids), "identyczne wyniki": same, "porównanych liczb": total,
                     "reguła B zgodna z NumPy": rules, "największa względna różnica od lfm.py": far,
                     "SHA-256 wyników": digest.hexdigest(), "średnio": {n: float(np.concatenate(v).mean()) for n, v in fit.items()}}
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"buduj": build, "zapisy": states, "sprawdz": check}[sys.argv[1]](*sys.argv[2:])
