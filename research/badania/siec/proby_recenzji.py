"""Błędy znalezione przez recenzentów (bus #1159, #1160, #1163, #1166) i niezależny krytyk planu. Każdy ma zostać wykryty. Kod wyjścia 0, gdy wszystkie są."""
import json, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, onnx
from onnx import TensorProto as TP, helper as h, numpy_helper as nh
from safetensors.numpy import load_file, save_file
import z_onnx
from graf_onnx import Nie
TU, los, zle = Path(__file__).resolve().parent, np.random.default_rng(42), 0


def zapisz(p, wezly, we, wy, wagi, osobno=False):
    vi = lambda n, t, k: h.make_tensor_value_info(n, t, k)
    m = h.make_model(h.make_graph(wezly, "g", [vi(*x) for x in we], [vi(*wy)], [nh.from_array(np.asarray(v), n) for n, v in wagi.items()]), opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.save_model(m, str(p), **(dict(save_as_external_data=True, all_tensors_to_one_file=True, location="ext.bin", size_threshold=0) if osobno else {}))


def proby(p, kod, *opcje):
    r = subprocess.run([sys.executable, "-B", str(TU / "proby_onnx.py"), str(p), str(kod), *opcje], capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout + r.stderr


def popraw_sumy(kod):
    j = kod.with_suffix(".zgodnosc.json"); q = json.loads(j.read_text(encoding="utf-8"))
    q["sha256"].update(kod=z_onnx.skrot(kod), wagi=z_onnx.skrot(kod.with_suffix(".safetensors"))); j.write_text(json.dumps(q), encoding="utf-8")


def ocen(nazwa, ok, tekst=""):
    global zle; zle += not ok; print("OK " if ok else "ZLE", nazwa, "" if ok else "| " + tekst.strip()[-400:])


def zamien(p, d, **k): z_onnx.zamien(p, d, mow=lambda *_: None, **k); return d / (p.stem + ".aim")


def main():
    f = lambda *k: los.standard_normal(k).astype("f4")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        t = Path(t); X, Y = ("x", 1, [1, 4]), ("y", 1, [1, 4])
        p = t / "mnozenie.onnx"; zapisz(p, [h.make_node("MatMul", ["x", "W"], ["y"])], [X], Y, dict(W=f(4, 4)))
        k = zamien(p, t / "a"); kod, w = k.read_text(encoding="utf-8"), proby(p, k); ocen("kontrola: dobry kod przechodzi", w[0] == 0, w[1])
        k.write_text(re.sub(r"return (.+)", r"return sqrt(-1.0 - (\1) * (\1))", kod), encoding="utf-8"); popraw_sumy(k); w = proby(p, k); ocen("same NaN zamiast wyniku", w[0] and "NIEZGODNE" in w[1], w[1])
        for duza in (5e4, 5e6, 5e9):
            p = t / f"kolumny{duza:.0e}.onnx".replace("+", ""); zapisz(p, [h.make_node("MatMul", ["x", "W"], ["y"])], [X], Y, dict(W=f(4, 4) * np.array([duza, .5, .5, .5], "f4")))
            k = zamien(p, t / f"b{duza:.0e}"); wagi = load_file(k.with_suffix(".safetensors")); (n, v), = wagi.items(); v = v.copy()
            w = proby(p, k); ocen(f"kontrola: kolumna {duza:.0e} obok małych", w[0] == 0, w[1])
            if np.abs(v[:, 1:]).max() < 100: v[:, 1:] = 0
            else: v[1:] = 0
            save_file({n: v}, k.with_suffix(".safetensors")); popraw_sumy(k); w = proby(p, k); ocen(f"wyzerowane małe kolumny obok {duza:.0e}", w[0] and "NIEZGODNE" in w[1], w[1])
        for duza in (1e6, 1e13, 1e20):                  # błąd ma zostać błędem także u rozjemcy
            p = t / f"relu{duza:.0e}.onnx".replace("+", ""); W = np.zeros((4, 4), "f4"); W[0, 0], W[0, 1], W[1, 2], W[2, 3] = duza, 1, 1, 1
            zapisz(p, [h.make_node("MatMul", ["x", "W"], ["a"]), h.make_node("Relu", ["a"], ["y"])], [X], Y, dict(W=W)); k = zamien(p, t / f"r{duza:.0e}")
            w = proby(p, k); ocen(f"kontrola: relu, kolumna {duza:.0e}", w[0] == 0, w[1])
            (n, v), = load_file(k.with_suffix(".safetensors")).items(); v = v.copy(); v[0, 1] = 0
            save_file({n: v}, k.with_suffix(".safetensors")); popraw_sumy(k); w = proby(p, k); ocen(f"wyzerowana kolumna za relu obok {duza:.0e}", w[0] and "NIEZGODNE" in w[1], w[1])
        def zmien(k, pre, wz):                          # podmienia zapis wyniku w gotowym kodzie i odświeża sumy
            q = k.read_text(encoding="utf-8"); q = re.sub(r"( *)return (.+)", lambda m: pre + m[1] + "return " + wz.replace("@@", m[2]), q[:q.index("# Przyk")]); k.write_text(q, encoding="utf-8", newline="\n"); popraw_sumy(k)
        p = t / "przesuniete.onnx"; zapisz(p, [h.make_node("MatMul", ["x", "W"], ["d"]), h.make_node("Add", ["d", "c"], ["y"])], [X], Y, dict(W=f(4, 4) * np.float32(.03), c=np.full(4, 1000, "f4")))
        k = zamien(p, t / "prz"); w = proby(p, k); ocen("kontrola: oceny około 1000", w[0] == 0, w[1])
        zmien(k, "", "(@@) * 0 + 1000"); w = proby(p, k); ocen("stałe 1000 zamiast ocen około 1000", w[0] and "NIEZGODNE" in w[1], w[1])
        p = t / "wdzialaniu.onnx"; zapisz(p, [h.make_node("MatMul", ["x", "W"], ["y"])], [X], Y, dict(W=f(4, 4))); k = zamien(p, t / "wd")
        zmien(k, "    let duze = relu(dane - 1) * 10000000000\n", "@@ + duze - duze"); w = proby(p, k); ocen("poprawny na papierze, zepsuty w działaniu", w[0] and "błąd programu" in w[1], w[1])
        d = z_onnx.rozbiez([1, np.nan, -np.inf], [1, np.inf, np.inf])[1]; ocen("NaN i nieskończoności z różnym znakiem to różne wyniki", list(d) == [0, np.inf, np.inf], str(d))
        p = t / "kasowanie.onnx"; B = f(4, 4) * np.float32(1e5)
        zapisz(p, [h.make_node("MatMul", ["x", "B"], ["a"]), h.make_node("MatMul", ["x", "B"], ["b"]), h.make_node("Sub", ["a", "b"], ["c"]), h.make_node("MatMul", ["x", "W"], ["d"]), h.make_node("Add", ["c", "d"], ["y"])],
               [X], Y, dict(B=B, W=f(4, 4) * np.float32(.5)))
        try:
            k = zamien(p, t / "c"); w = proby(p, k); ocen("kontrola: duże liczby, które się znoszą", w[0] == 0, w[1])
            k.write_text(re.sub(r"return (.+)", r"return \1 + 0.1", k.read_text(encoding="utf-8")), encoding="utf-8"); popraw_sumy(k)
            w = proby(p, k); ocen("dodane 0.1 ukryte za chwiejnością", w[0] and "NIEZGODNE" in w[1], w[1])
        except Nie as e: ocen("duże liczby, które się znoszą: odmowa zamiany", True); print("     ", e)
        p = t / "osobne.onnx"; zapisz(p, [h.make_node("MatMul", ["x", "W"], ["y"])], [X], Y, dict(W=f(4, 4)), True); k = zamien(p, t / "d")
        w = proby(p, k); ocen("kontrola: wagi w osobnym pliku", w[0] == 0, w[1])
        b = bytearray((t / "ext.bin").read_bytes()); q = np.frombuffer(bytes(b), "f4").copy(); q[0] = np.nextafter(q[0], np.float32(0)); (t / "ext.bin").write_bytes(q.tobytes())
        w = proby(p, k); ocen("ostatni bit wagi w osobnym pliku", w[0] and "INNE" in w[1], w[1])
        for dl, nazwa in ((5, "stala"), ("n", "dowolna")):
            p = t / f"slowa-{nazwa}.onnx"; zapisz(p, [h.make_node("Gather", ["W", "input_ids"], ["y"])], [("input_ids", TP.INT64, [1, dl])], ("y", 1, [1, dl, 4]), dict(W=f(4, 4))); k = zamien(p, t / ("e" + nazwa))
            w = proby(p, k); ocen(f"sama tablica słów, długość {nazwa}: bez udawania tekstu", w[0] == 0 and "następne słowo" not in w[1], w[1])
            if dl == 5: w = proby(p, k, "--tekst"); ocen("--tekst przy stałej długości: odmowa, nie awaria", w[0] and "Nie porównuję" in w[1] and "Wynik" not in w[1], w[1])
        # maska, w której 1 znaczy „pomiń”, a jej długość ma w pliku inną nazwę niż długość słów
        W = dict(E=f(20, 8), Q=f(8, 8), K=f(8, 8), V=f(8, 8), m=np.float32(-1e4), o1=np.array([1], "i8"), s=np.float32(8 ** .5))
        z = [h.make_node("Gather", ["E", "input_ids"], ["h"]), h.make_node("MatMul", ["h", "Q"], ["q"]), h.make_node("MatMul", ["h", "K"], ["k"]), h.make_node("MatMul", ["h", "V"], ["v"]),
             h.make_node("Transpose", ["k"], ["kt"], perm=[0, 2, 1]), h.make_node("MatMul", ["q", "kt"], ["a"]), h.make_node("Div", ["a", "s"], ["a2"]), h.make_node("Cast", ["attention_mask"], ["am"], to=1), h.make_node("Mul", ["am", "m"], ["am2"]),
             h.make_node("Unsqueeze", ["am2", "o1"], ["am3"]), h.make_node("Add", ["a2", "am3"], ["a3"]), h.make_node("Softmax", ["a3"], ["p"], axis=-1), h.make_node("MatMul", ["p", "v"], ["u"]), h.make_node("Add", ["u", "h"], ["y"])]
        p = t / "maska.onnx"; zapisz(p, z, [("input_ids", TP.INT64, ["batch", "seq_len"]), ("attention_mask", TP.INT64, ["batch", "mask_len"])], ("y", 1, ["batch", "seq_len", 8]), W)
        kod = zamien(p, t / "f").read_text(encoding="utf-8"); ocen("maska odwrócona, inna nazwa długości", "attention_mask: same zera" in kod and "10000)" not in kod, kod[:600])
        z[-1] = h.make_node("Add", ["h", "h"], ["y0"]); z.append(h.make_node("ReduceMean", ["am3"], ["r"], keepdims=0)); z.append(h.make_node("Add", ["y0", "r"], ["y"]))
        p = t / "maska2.onnx"; zapisz(p, z, [("input_ids", TP.INT64, ["batch", "seq_len"]), ("attention_mask", TP.INT64, ["batch", "mask_len"])], ("y", 1, ["batch", "seq_len", 8]), W)
        try: zamien(p, t / "g"); ocen("maska o nieustalonym znaczeniu: odmowa", False, "powstał kod")
        except Nie as e: ocen("maska o nieustalonym znaczeniu: odmowa", "co znaczy 1" in str(e), str(e))
    print("źle:", zle); return 1 if zle else 0


if __name__ == "__main__": sys.exit(main())
