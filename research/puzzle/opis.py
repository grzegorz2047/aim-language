"""K5: dołącza opis obwodu do programu AIM i sprawdza, czy model daje te same bity.

python opis.py buduj KATALOG                  KATALOG zawiera smol.aim z eksport.py i `aim convert --multi`
python opis.py sprawdz KATALOG MODEL WIKI WYNIK

Druga runda: dopisz `indukcja2` na końcu obu poleceń.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
A, B = [(16, 0)], [(17, 3), (18, 6), (18, 7)]


def build(d, module="indukcja"):
    s = (d / "smol.aim").read_text("utf8")
    (d / "indukcja.aim").write_bytes((HERE / f"aim/{module}.aim").read_bytes())

    def swap(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise ValueError(f"Nieoczekiwany program: {old!r}")
        s = s.replace(old, new)

    swap('ir 9 multi\n', 'ir 9 multi\nimport "indukcja.aim" as indukcja\n')
    rows = ["let wzor_a = indukcja.poprzednie_slowo(ids)", "let wzor_b = indukcja.po_wczesniejszym(ids)"]
    outs = ["wzor_a", "wzor_b"]
    for heads, w in ((A, "wzor_a"), (B, "wzor_b")):
        for l, h in heads:
            n = f"zgodnosc_{l}_{h}"
            rows += [f"let nr_{l}_{h} = Constant(value=i64 {h})",
                     f'let {n} = indukcja.zgodnosc("w{l}.uwaga", nr_{l}_{h}, {w})']
            outs.append(n)
    swap("    return (logity)", "".join(f"    {r}\n" for r in rows) + f"    return (logity, {', '.join(outs)})")
    types = ['[f32; "b", "t", "t"]'] * 2 + ['[f32; "b", "t"]'] * (len(outs) - 2)
    head, rest = s.split("\nnet smol(", 1)
    a, b = rest.split("{\n", 1)
    i = a.rindex(")")
    a = a[:i].rstrip().rstrip(",") + ", " + ", ".join(types) + a[i:]
    (d / "smol_z_opisem.aim").write_text(head + "\nnet smol(" + a + "{\n" + b, "utf8")
    (d / "smol_bez_opisu.aim").write_bytes((d / "smol.aim").read_bytes())
    for f in ("smol_bez_opisu", "smol_z_opisem"):
        subprocess.run([sys.executable, str(HERE.parents[1] / "aim.py"), "build", str(d / f"{f}.aim")], check=True)


def check(d, folder, wiki, out, module="indukcja"):
    import onnxruntime as ort
    import dane
    from obwod import rule_a, rule_b
    tok = dane.tokenizer(folder)
    texts = {"ciągi": dane.repeated(tok, 2), "tekst": dane.natural(tok, f"{wiki}/test.parquet", "test", 64)[0]}
    want = lambda ids: rule_b(ids, last=False)[0]
    if module == "indukcja2":
        import regula2
        import runda2
        texts = {"ciągi": runda2.texts(tok, wiki, "ciagi"), "tekst": runda2.texts(tok, wiki, "tekst")}
        want = lambda ids: regula2.rule_b2(ids, regula2.common())
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    s0, s1 = (ort.InferenceSession(str(d / f"{n}.onnx"), opt, providers=["CPUExecutionProvider"])
              for n in ("smol_bez_opisu", "smol_z_opisem"))
    names = [o.name for o in s1.get_outputs()]
    rep = {"onnxruntime": ort.__version__}
    for kind, ids in texts.items():
        same = rules = total = 0
        fit, digest = {n: [] for n in names[3:]}, sha256()
        for row in ids:
            x = {"ids": row[None]}
            ref, got = s0.run(None, x)[0], dict(zip(names, s1.run(None, x)))
            same += ref.tobytes() == got["logity"].tobytes()
            total += ref.size
            digest.update(ref.tobytes())
            pb, known = want(row[None]), rule_b(row[None], last=False)[1]
            rules += np.array_equal(got["wzor_a"], rule_a(row[None])) and np.array_equal(got["wzor_b"], pb)
            where = known[0] if kind == "tekst" else np.arange(len(row)) > dane.HALF
            for n in fit:
                w = np.arange(len(row)) > 0 if n == "zgodnosc_16_0" else where
                fit[n].append(got[n][0][w])
        rep[kind] = {"tekstów": len(ids), "identyczne logity": same, "porównanych liczb": total, "reguły zgodne z NumPy": rules,
                     "SHA-256 logitów": digest.hexdigest(),
                     "uwaga zgodna z regułą": {n[9:].replace("_", "/"): float(np.concatenate(v).mean()) for n, v in fit.items()}}
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "buduj":
        build(Path(sys.argv[2]), *sys.argv[3:])
    else:
        check(Path(sys.argv[2]), *sys.argv[3:])
