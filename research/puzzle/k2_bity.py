"""Bity dla K2 Horizon: jeden wspólny wzór w AIM i jego zgodność z uwagą 44 klocków.

python k2_bity.py graf MODEL KATALOG                   warstwy od pierwszego do ostatniego klocka jako ONNX z wagami FP32
python ../../aim.py convert KATALOG/smol.onnx --multi -o KATALOG/smol.aim
python k2_bity.py buduj KATALOG                        program z opisem i bez niego
python k2_bity.py sprawdz MODEL WIKI KATALOG WYNIK     przerwane sprawdzanie można wznowić

Graf jest jak w eksport_nan.py, ale norma działa osobno na grupach zapisu i każda warstwa ma własne wagi.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import dane
from k2 import K2
from k2_test import COMMON, MAIN, MATCH, START_POINTS, SUMS, choice, final_texts, rule, work_texts
from nan_test import STEP, spots
from nanbeige import NAMES

HERE = Path(__file__).resolve().parent
MAX, PAGE = 1024, 65536
blocks = lambda: sorted(choice()[0][:MAIN])


def graph(folder, out):
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper as nh
    m, out, S = K2(folder), Path(out), blocks()
    first, last = S[0][0], S[-1][0]
    out.mkdir(parents=True)
    nodes, inits, blob = [], [], open(out / "wagi.bin", "wb")
    d, H, KV, dh, G = m.d, m.H, m.KV, m.dh, m.groups

    def weight(name, a):
        a = np.ascontiguousarray(a, "<f4")
        blob.write(b"\0" * (-blob.tell() % PAGE))
        t = T(name=name, data_type=T.FLOAT, dims=a.shape, data_location=T.EXTERNAL)
        for k, v in (("location", "wagi.bin"), ("offset", blob.tell()), ("length", a.nbytes)):
            t.external_data.add(key=k, value=str(v))
        a.tofile(blob)
        blob.flush()
        inits.append(t)
        return name

    def const(name, a):
        inits.append(nh.from_array(np.asarray(a), name))

    def op(kind, *x, out, **kw):
        nodes.append(h.make_node(kind, x, [out], name=out, **kw))
        return out

    a = np.outer(np.arange(MAX, dtype=np.float32), m.freq)
    often = np.zeros(m.V, bool)
    often[json.loads(COMMON.read_text("utf8"))["numery"]] = True
    for n, v in {"cos": np.cos(a), "sin": np.sin(a), "eps": m.eps, "skala": np.float32(np.sqrt(dh)), "minus_inf": np.float32(-np.inf),
                 "ax0": np.array([0]), "ax1": np.array([1]), "ax2": np.array([2]), "qs": np.array([0, 0, H, dh]),
                 "vs": np.array([0, 0, KV, dh]), "razy": np.array([1, 1, H // KV, 1, 1]), "hs": np.array([0, H, -1, dh]),
                 "ds": np.array([0, 0, H * dh]), "i0": np.int64(0), "i1": np.int64(1), "polowa": np.array([dh // 2, dh // 2]),
                 "grupy": np.array([0, 0, G, d // G]), "razem": np.array([0, 0, d]),
                 "wazne_slowa": np.zeros(m.V, bool), "pospolite_slowa": often}.items():
        const(n, v)
    op("Shape", "ids", out="ksztalt"), op("Gather", "ksztalt", "i1", out="t"), op("Range", "i0", "t", "i1", out="poz")
    op("Unsqueeze", "poz", "ax1", out="poz_i"), op("Unsqueeze", "poz", "ax0", out="poz_k")
    op("LessOrEqual", "poz_k", "poz_i", out="wolno")
    op("Gather", "cos", "poz", out="c"), op("Gather", "sin", "poz", out="s")

    def rms(x, g, n):
        op("Reshape", x, "grupy", out=n + ".g")
        op("Mul", n + ".g", n + ".g", out=n + ".kw"), op("ReduceMean", n + ".kw", out=n + ".sr", axes=[-1], keepdims=1)
        op("Add", n + ".sr", "eps", out=n + ".se"), op("Sqrt", n + ".se", out=n + ".pi")
        op("Div", n + ".g", n + ".pi", out=n + ".d"), op("Reshape", n + ".d", "razem", out=n + ".r")
        return op("Mul", n + ".r", g, out=n)

    def rope(x, n):
        nodes.append(h.make_node("Split", [x, "polowa"], [n + ".a", n + ".b"], name=n + ".split", axis=-1))
        op("Mul", n + ".a", "c", out=n + ".ac"), op("Mul", n + ".b", "s", out=n + ".bs")
        op("Mul", n + ".b", "c", out=n + ".bc"), op("Mul", n + ".a", "s", out=n + ".as")
        op("Sub", n + ".ac", n + ".bs", out=n + ".l"), op("Add", n + ".bc", n + ".as", out=n + ".r")
        return op("Concat", n + ".l", n + ".r", out=n, axis=-1)

    x = "zapis"
    for l in range(first, last + 1):
        p = f"w{l}"
        W = {k: weight(f"waga{l}.{k}", m.weight(l, k).T) for k in NAMES}        # wektor normy po .T się nie zmienia
        n = rms(x, W["n1"], p + ".norma1")
        op("MatMul", n, W["q"], out=p + ".q0"), op("Reshape", p + ".q0", "qs", out=p + ".q1")
        q = rope(op("Transpose", p + ".q1", out=p + ".q2", perm=[0, 2, 1, 3]), p + ".q_poz")
        kv = {}
        for k in "kv":
            op("MatMul", n, W[k], out=f"{p}.{k}0"), op("Reshape", f"{p}.{k}0", "vs", out=f"{p}.{k}1")
            y = op("Transpose", f"{p}.{k}1", out=f"{p}.{k}2", perm=[0, 2, 1, 3])
            y = rope(y, p + ".k_poz") if k == "k" else y
            op("Unsqueeze", y, "ax2", out=f"{p}.{k}3"), op("Tile", f"{p}.{k}3", "razy", out=f"{p}.{k}4")
            kv[k] = op("Reshape", f"{p}.{k}4", "hs", out=f"{p}.{k}5")
        op("Transpose", kv["k"], out=p + ".kt", perm=[0, 1, 3, 2])
        op("MatMul", q, p + ".kt", out=p + ".oceny0"), op("Div", p + ".oceny0", "skala", out=p + ".oceny")
        op("Where", "wolno", p + ".oceny", "minus_inf", out=p + ".maska")
        op("Softmax", p + ".maska", out=p + ".uwaga", axis=-1)
        op("MatMul", p + ".uwaga", kv["v"], out=p + ".z0")
        op("Transpose", p + ".z0", out=p + ".z1", perm=[0, 2, 1, 3]), op("Reshape", p + ".z1", "ds", out=p + ".z")
        op("MatMul", p + ".z", W["o"], out=p + ".glowice")
        x = op("Add", x, p + ".glowice", out=p + ".x1")
        y = rms(x, W["n2"], p + ".norma2")
        op("MatMul", y, W["g"], out=p + ".bramka"), op("Sigmoid", p + ".bramka", out=p + ".sig")
        op("Mul", p + ".bramka", p + ".sig", out=p + ".silu"), op("MatMul", y, W["u"], out=p + ".gora")
        op("Mul", p + ".silu", p + ".gora", out=p + ".gu"), op("MatMul", p + ".gu", W["dn"], out=p + ".mlp")
        end = l == m.L - 1          # za ostatnią warstwą modelu działa jeszcze norma końcowa
        x = op("Add", x, p + ".mlp", out="wynik" if l == last and not end else p + ".x2")
        if end:
            x = rms(x, weight("norma_g", m.norm), "wynik")
    blob.close()
    g = h.make_graph(nodes, "smol", [h.make_tensor_value_info("ids", T.INT64, ["b", "t"]),
                                     h.make_tensor_value_info("zapis", T.FLOAT, ["b", "t", d])],
                     [h.make_tensor_value_info("wynik", T.FLOAT, ["b", "t", d])], inits)
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=9), out / "smol.onnx")
    print("warstwy", first, "-", last, sha256((out / "smol.onnx").read_bytes()).hexdigest(), len(nodes), "działań")


def build(d):
    d, S = Path(d), blocks()
    s = (d / "smol.aim").read_text("utf8")
    (d / "indukcja.aim").write_bytes((HERE / "aim/indukcja3.aim").read_bytes())

    def swap(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise ValueError(f"Nieoczekiwany program: {old!r}")
        s = s.replace(old, new)

    swap("ir 9 multi\n", 'ir 9 multi\nimport "indukcja.aim" as indukcja\n')
    rows = [f"let {n}_b = Constant(value=f32 {float(v)})" for n, v in zip(("poczatek", "zgodne", "wazne"), (START_POINTS, MATCH, 1))]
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


def check(folder, wiki, d, out, which="koniec"):
    """`which` = proba: po jednym tekście roboczym każdego rodzaju, do sprawdzenia narzędzia."""
    import onnxruntime as ort
    d, S, tok = Path(d), blocks(), dane.tokenizer(folder)
    if (d / "indukcja.aim").read_bytes() != (HERE / "aim/indukcja3.aim").read_bytes():
        raise SystemExit("Program zbudowano z innym opisem")
    first, last = S[0][0], S[-1][0]
    data = {k: final_texts(tok, wiki, k) if which == "koniec" else work_texts(tok, wiki, k)[:1] for k in SUMS}
    notes = d / f"{which}-{sha256((d / 'z_opisem.aim').read_bytes()).hexdigest()[:12]}"
    notes.mkdir(exist_ok=True)
    for kind, ids in data.items():              # wejście i wyjście tych warstw policzone w NumPy
        for k in range(0, len(ids), STEP):
            path = notes / f"zapis-{kind}-{k}.npz"
            if not path.exists():
                m = K2(folder)
                x = m.run(ids[k:k + STEP], keep=(first,), stop=last + 1)
                np.savez(notes / "tmp.npz", przed=m.kept[first], za=x)
                (notes / "tmp.npz").replace(path)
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
                with np.load(notes / f"zapis-{kind}-{i // STEP * STEP}.npz") as z:
                    before, after = z["przed"][i % STEP], z["za"][i % STEP]
                got = dict(zip([o.name for o in s.get_outputs()], s.run(None, {"ids": row[None], "zapis": before[None]})))
                if not all(np.isfinite(v).all() for v in got.values()):
                    raise SystemExit(f"Nieskończona wartość: {kind} {i}")
                y, where = got["wynik"], np.append(spots(row[None], kind)[0], False)
                r = {"sha": sha256(y.tobytes()).hexdigest(), "liczb": y.size, "od NumPy": float(np.abs(y[0] - after).max() / np.abs(y).max())}
                if name == "z_opisem":
                    r["wzór"] = float(np.abs(got["wzor_b"] - rule(row[None])).max())
                    r["miejsc"] = int(where.sum())
                    r["zgodność"] = {f"{l}/{h}": float(got[f"zgodnosc_{l}_{h}"][0][where].sum()) for l, h in S}
                path.write_text(json.dumps(r), "utf8")
                print(name, kind, i, flush=True)
        del s
    rep, ok = {"onnxruntime": ort.__version__, "warstwy": [first, last], "plik wag, bajtów": (d / "wagi.bin").stat().st_size}, True
    for kind, ids in data.items():
        x, y = ([json.loads((notes / f"{n}-{kind}-{i}.json").read_text("utf8")) for i in range(len(ids))] for n in ("bez_opisu", "z_opisem"))
        same, gap = sum(a["sha"] == b["sha"] for a, b in zip(x, y)), max(r["wzór"] for r in y)
        ok &= same == len(ids) and gap <= 1e-6
        rep[kind] = {"tekstów": len(ids), "identyczne wyniki": same, "porównanych liczb": sum(r["liczb"] for r in x),
                     "największa różnica wzoru od NumPy": gap, "największa względna różnica od k2.py": max(r["od NumPy"] for r in x),
                     "SHA-256 wyników": sha256("".join(r["sha"] for r in x).encode()).hexdigest(),
                     "średnia zgodność uwagi z regułą": {p: sum(r["zgodność"][p] for r in y) / sum(r["miejsc"] for r in y) for p in y[0]["zgodność"]}}
    rep["bity"] = ok
    Path(out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(json.dumps({k: {a: b for a, b in v.items() if a != "średnia zgodność uwagi z regułą"} if isinstance(v, dict) else v for k, v in rep.items()},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"graf": graph, "buduj": build, "sprawdz": check}[sys.argv[1]](*sys.argv[2:])
