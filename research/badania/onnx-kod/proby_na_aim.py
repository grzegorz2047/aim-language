"""Próby konwertera na_aim.py. Części: kolor | cyfry | przypadki | losowe N ZIARNO"""
import sys, time
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import na_aim as na
AIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AIM))
from aim_lang.records.source import run_record
OUT = Path(__file__).parent / "przyklady-aim"
def sesja(b):
    o = ort.SessionOptions(); o.intra_op_num_threads = 2; o.log_severity_level = 3
    return ort.InferenceSession(b if isinstance(b, bytes) else b.SerializeToString(), o, providers=["CPUExecutionProvider"])
def aim_wynik(on, X, ses=None):
    ses = ses or sesja(on); lim = int(__import__("json").loads(ses.get_modelmeta().custom_metadata_map["aim.frames"])["max_batch"])
    r = []
    for i in range(0, len(X), lim):
        o, n, st = ses.run(None, {"input": X[i:i + lim].astype(np.uint8)}); assert not st.any()
        r += [bytes(a[:k]).decode() for a, k in zip(o, n)]
    return r
def partia(m):
    """Ta sama sieć z dowolną liczbą wierszy (dla grafów bez Reshape na stałe)."""
    m = onnx.ModelProto.FromString(m.SerializeToString())
    for v in (*m.graph.input, *m.graph.output): v.type.tensor_type.shape.dim[0].dim_param = "N"
    del m.graph.value_info[:]
    return m

def kolor():
    m = onnx.load(AIM / "examples/models/color.onnx"); kod, c, (st, on), b = na.konwertuj(m, "color.onnx")
    s1, s2 = sesja(partia(m)), sesja(on); zle = pewne = zle_pewne = 0; blad = 0.; ile = 0
    gb = np.stack(np.meshgrid(np.arange(256), np.arange(256), indexing="ij"), -1).reshape(-1, 2)
    for r in range(256):
        X = np.concatenate([np.full((65536, 1), r), gb], 1); z = s1.run(None, {s1.get_inputs()[0].name: X.astype(np.float32)})[0]
        k = z.argmax(1); q = c.licz(X); blad = max(blad, np.abs(q / c.A - z).max())
        lim = 8192; a = np.concatenate([s2.run(None, {"input": X[i:i+lim].astype(np.uint8)})[0][:, 0] - 48 for i in range(0, 65536, lim)])
        assert (a == q.argmax(1)).all()
        u = np.sort(q, 1); p = (u[:, -1] - u[:, -2]) / c.A > 2 * c.blad_wyniku.max()
        zle += (a != k).sum(); pewne += p.sum(); zle_pewne += ((a != k) & p).sum(); ile += len(X)
    print(f"kolor: {ile} wejść, inna klasa {zle}, udowodnione {pewne} ({pewne/ile:.4%}), w tym inne {zle_pewne}; błąd {blad:.2g} przy granicy {c.blad_wyniku.max():.2g}")
    assert zle_pewne == 0 and blad <= c.blad_wyniku.max() + 1e-4

def ucz(X, y, splot, ukr, seed=0):
    r = np.random.default_rng(seed); X = X / 16.
    if splot:   # 4 filtry 3x3 co 2
        ix = np.array([[[(i*2+a)*8+j*2+b for a in range(3) for b in range(3)] for j in range(3)] for i in range(3)]).reshape(9, 9)
        W = [r.standard_normal((9, ukr))*.3, np.zeros(ukr), r.standard_normal((9*ukr, 10))*.2, np.zeros(10)]
    else: W = [r.standard_normal((64, ukr))*.15, np.zeros(ukr), r.standard_normal((ukr, 10))*.2, np.zeros(10)]
    M = [np.zeros_like(w) for w in W]; V = [np.zeros_like(w) for w in W]; k = 0
    for e in range(60):
        p = r.permutation(len(X))
        for i in range(0, len(X), 64):
            b, q = X[p[i:i+64]], y[p[i:i+64]]; k += 1
            if splot: B = b[:, ix]; H = np.maximum(B@W[0]+W[1], 0); f = H.transpose(0, 2, 1).reshape(len(b), -1)
            else: f = H = np.maximum(b@W[0]+W[1], 0)
            z = f@W[2]+W[3]; s = np.exp(z-z.max(1, keepdims=True)); s /= s.sum(1, keepdims=True); s[np.arange(len(q)), q] -= 1; s /= len(q); d = s@W[2].T
            if splot: d = d.reshape(len(b), -1, 9).transpose(0, 2, 1)*(H > 0); G = [np.einsum("npi,npo->io", B, d), d.sum((0, 1)), f.T@s, s.sum(0)]
            else: d = d*(H > 0); G = [b.T@d, d.sum(0), f.T@s, s.sum(0)]
            for j in range(4): M[j] = .9*M[j]+.1*G[j]; V[j] = .999*V[j]+.001*G[j]**2; W[j] -= .004*(M[j]/(1-.9**k))/(np.sqrt(V[j]/(1-.999**k))+1e-8)
    i = lambda n, a: nh.from_array(np.asarray(a, np.float32), n)
    if splot:
        nd = [h.make_node("Reshape", ["x", "ks"], ["o"]), h.make_node("Conv", ["o", "f", "fb"], ["c"], strides=[2, 2], kernel_shape=[3, 3]), h.make_node("Relu", ["c"], ["r"]),
              h.make_node("Flatten", ["r"], ["p"]), h.make_node("Gemm", ["p", "W", "b"], ["y"], transB=1)]
        ini = [nh.from_array(np.array([-1, 1, 8, 8]), "ks"), i("f", W[0].T.reshape(ukr, 1, 3, 3)/16), i("fb", W[1]), i("W", W[2].T), i("b", W[3])]
    else:
        nd = [h.make_node("Gemm", ["x", "f", "fb"], ["c"], transB=1), h.make_node("Relu", ["c"], ["r"]), h.make_node("Gemm", ["r", "W", "b"], ["y"], transB=1)]
        ini = [i("f", W[0].T/16), i("fb", W[1]), i("W", W[2].T), i("b", W[3])]
    m = h.make_model(h.make_graph(nd, "cyfry", [h.make_tensor_value_info("x", T.FLOAT, [1, 64])], [h.make_tensor_value_info("y", T.FLOAT, [1, 10])], ini), opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(m, full_check=True); return m

def cyfry():
    L = lambda f: np.loadtxt(AIM / "dist/digits" / f, delimiter=",", skiprows=1, dtype=np.int32); a, t = L("train.csv"), L("test.csv"); OUT.mkdir(exist_ok=True)
    for nazwa, splot, u in (("cyfry-geste", False, 20), ("cyfry-splot", True, 6)):
        t0 = time.time(); m = ucz(a[:, :64], a[:, 64], splot, u); t1 = time.time(); kod, c, (st, on), b = na.konwertuj(m, nazwa + ".onnx"); t2 = time.time()
        onnx.save(m, OUT / f"{nazwa}.onnx"); (OUT / f"{nazwa}.aim").write_text(kod, encoding="utf-8", newline="\n")
        X = t[:, :64]; z = sesja(partia(m)).run(None, {"x": X.astype(np.float32)})[0]; k = z.argmax(1)
        A = np.array([int(v) for v in aim_wynik(on, X)]); o, n, s = run_record(st, X[:512].astype(np.uint8)); B = np.array([int(bytes(p[:q])) for p, q in zip(o, n)])
        R = np.random.default_rng(1).integers(0, 256, (20000, 64)); kr = sesja(partia(m)).run(None, {"x": R.astype(np.float32)})[0].argmax(1); ar = np.array([int(v) for v in aim_wynik(on, R)])
        q = c.licz(X); assert (q.argmax(1) == A).all() and (A[:512] == B).all(); uq = np.sort(q, 1); p = (uq[:, -1]-uq[:, -2])/c.A > 2*c.blad_wyniku.max(); assert not ((A != k) & p).any()
        print(f"{nazwa}: liczb {sum(x.size for x in map(nh.to_array, m.graph.initializer))}, wierszy kodu {len(kod.splitlines())}, funkcji-filtrów {kod.count('immutable fn filtr')}, wagi {b} bitów, trafność sieci {np.mean(k==t[:,64]):.2%} / AIM {np.mean(A==t[:,64]):.2%}, "
              f"zgodne {np.sum(A==k)}/{len(X)}, udowodnione {p.mean():.1%}, szum {np.mean(ar==kr):.3%}, błąd {np.abs(q/c.A-z).max():.2g} przy granicy {c.blad_wyniku.max():.2g}; nauka {t1-t0:.0f} s, konwersja {t2-t1:.1f} s", flush=True)

def losowy(r):
    ini, nd, ile = [], [], [0]
    def im(): ile[0] += 1; return f"t{ile[0]}"
    def st(a): n = im(); ini.append(nh.from_array(np.asarray(a), n)); return n
    f = lambda *k: st((r.standard_normal(k) * r.choice([.05, .5, 2.])).astype(np.float32))
    def w(op, we, **a): n = im(); nd.append(h.make_node(op, we, [n], **a)); return n
    obraz = r.random() < .5
    if obraz: ks = [1, int(r.integers(1, 3)), int(r.integers(3, 6)), int(r.integers(3, 6))]
    else: ks = [1, int(r.integers(1, 9))]
    we = list(ks); x = "x"
    for _ in range(int(r.integers(1, 6))):
        o = r.choice(["Relu", "LeakyRelu", "PRelu", "Abs", "Clip", "Max", "Min", "Add", "Mul", "lin", "lin", "lin", "BatchNormalization", "Res", "Concat", "Transpose", "Slice", "Pool", "Mean", "ReduceMax", "Split", "Const"])
        if o in ("Relu", "Abs"): x = w(o, [x])
        elif o == "LeakyRelu": x = w(o, [x], alpha=float(r.choice([.01, .3])))
        elif o == "PRelu": x = w(o, [x, f(*([ks[1]] + [1]*(len(ks)-2)))])
        elif o == "Clip":
            a, b = sorted(r.choice([-50., 0., 6., 100.], 2, replace=False)); x = w(o, [x, st(np.float32(a)) if r.random() < .7 else "", st(np.float32(b))])
        elif o in ("Max", "Min"): x = w(o, [x, w("Mul", [x, f(*ks)]), f(1)][:int(r.integers(2, 4))])
        elif o == "Add": x = w(r.choice(["Add", "Sub"]), [x, f(*ks)] if r.random() < .5 else [f(*ks), x])
        elif o == "Mul": x = w(r.choice(["Mul", "Div"]), [x, st(np.full(ks, r.choice([-.5, .25, 3.]), np.float32))])
        elif o == "BatchNormalization": n = ks[1]; x = w(o, [x, f(n), f(n), f(n), st(r.uniform(.5, 2, n).astype(np.float32))])
        elif o == "Res": x = w(r.choice(["Add", "Sub"]), [x, w("Relu", [x])])
        elif o == "Concat": x = w(o, [x, w("Relu", [w("Neg", [x])])], axis=1); ks[1] *= 2
        elif o == "Split":
            if ks[1] > 1: a, b = im(), im(); k = int(r.integers(1, ks[1])); nd.append(h.make_node("Split", [x, st(np.array([k, ks[1]-k]))], [a, b], axis=1)); x = w("Concat", [b, a], axis=1)
        elif o == "Transpose" and len(ks) == 4: x = w(o, [x], perm=[0, 1, 3, 2]); ks[2], ks[3] = ks[3], ks[2]
        elif o == "Slice" and ks[-1] > 1: x = w(o, [x, st(np.array([ks[-1]-1])), st(np.array([-(2**40)])), st(np.array([len(ks)-1])), st(np.array([-1]))])
        elif o == "Const": x = w("Add", [x, w("Mul", [f(1), f(1)])])
        elif o == "Pool" and len(ks) == 4 and min(ks[2:]) >= 2:
            a = dict(kernel_shape=[2, 2], strides=[int(r.integers(1, 3))]*2, pads=[int(v) for v in r.integers(0, 2, 4)]); q = r.choice(["MaxPool", "AveragePool"])
            if q == "AveragePool": a["count_include_pad"] = int(r.integers(0, 2))
            x = w(q, [x], **a); p = a["pads"]; ks = [1, ks[1]] + [(ks[2+i]+p[i]+p[i+2]-2)//a["strides"][0]+1 for i in (0, 1)]
        elif o in ("Mean", "ReduceMax") and len(ks) == 4: x = w("ReduceMean" if o == "Mean" else o, [x], axes=[2, 3], keepdims=0); ks = ks[:2]
        elif o == "lin":
            if len(ks) == 4 and min(ks[2:]) >= 2:
                if r.random() < .25: k = ks[1]; W, g = f(k, 1, 2, 2), k
                else: k, g = int(r.integers(1, 4)), 1; W = f(k, ks[1], 2, 2)
                p = [int(v) for v in r.integers(0, 2, 4)]; e = int(r.integers(1, 3)); x = w("Conv", [x, W] + ([f(k)] if r.random() < .7 else []), strides=[e, e], pads=p, group=g); ks = [1, k] + [(ks[2+i]+p[i]+p[i+2]-2)//e+1 for i in (0, 1)]
            elif len(ks) == 2:
                k = int(r.integers(1, 8))
                if r.random() < .5: x = w("Gemm", [x, f(k, ks[1]), f(k)], transB=1, alpha=float(r.choice([1, .5])), beta=float(r.choice([1, 2])))
                else: x = w("MatMul", [x, f(ks[1], k)])
                ks = [1, k]
        if np.prod(ks) > 60: x = w("Relu", [x]) if False else x
    if len(ks) == 4: x = w("Flatten", [x]); ks = [1, int(np.prod(ks[1:]))]
    if ks[1] < 2 or ks[1] > 12 or r.random() < .4: k = int(r.integers(2, 8)); x = w("MatMul", [x, f(ks[1], k)]); ks = [1, k]
    kon = r.choice(["", "", "Softmax", "ArgMax"])
    y = x
    if kon == "Softmax": x = w(kon, [x], axis=-1)
    elif kon == "ArgMax": x = w(kon, [x], axis=1, keepdims=0)
    if x == "x": x = w("Identity", [x]); y = x
    g = h.make_graph(nd, "l", [h.make_tensor_value_info("x", T.FLOAT, we)], [h.make_tensor_value_info(x, T.INT64 if kon == "ArgMax" else T.FLOAT, ["a"] if kon == "ArgMax" else ["a", "b"])], ini)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)], ir_version=8); onnx.checker.check_model(m)
    m2 = onnx.ModelProto.FromString(m.SerializeToString())
    if y != x: m2.graph.output.append(h.make_tensor_value_info(y, T.FLOAT, ["a", "b"]))
    return m, m2, y, we, kon

def losowe(N, seed):
    r = np.random.default_rng(seed); ok = odm = inne = 0; pow_ = {}; gor = 0.
    for i in range(N):
        m, m2, y, we, kon = losowy(r)
        try: s1 = sesja(m2)
        except Exception as e: pow_["ORT odmawia"] = pow_.get("ORT odmawia", 0)+1; continue
        lic = kon == "" and r.random() < .5
        try: kod, c, (st, on), b = na.konwertuj(m, "l.onnx", "liczby" if lic else "klasa")
        except na.Odmowa as e: odm += 1; k = str(e)[:60]; pow_[k] = pow_.get(k, 0)+1; continue
        except Exception as e: onnx.save(m, f"zly-{seed}-{i}.onnx"); print("BŁĄD", seed, i, type(e).__name__, str(e)[:200]); inne += 1; continue
        X = r.integers(0, 256, (40, int(np.prod(we)))); X[0] = 0; X[1] = 255; X[2:8] = r.choice([0, 255], X[2:8].shape)
        z = np.stack([s1.run([y], {"x": v.astype(np.float32).reshape(we)})[0].reshape(-1) for v in X]); q = c.licz(X); tekst = aim_wynik(on, X); o, n, st_ = run_record(st, X.astype(np.uint8)); tek2 = [bytes(a[:k]).decode() for a, k in zip(o, n)]
        skala = max(1, np.abs(z).max()); bl = np.abs(q/c.A - z); E = c.blad_wyniku
        if tekst != tek2 or tekst != ([" ".join(map(str, v))+"\n" for v in q.tolist()] if lic else [str(v) for v in q.argmax(1)]): print("INNE LICZBY W AIM", seed, i); inne += 1; onnx.save(m, f"zly-{seed}-{i}.onnx"); continue
        if (bl > E + 3e-5*skala).any(): print("BŁĄD PONAD GRANICĘ", seed, i, bl.max(), E.max(), skala); inne += 1; onnx.save(m, f"zly-{seed}-{i}.onnx"); continue
        if not lic:
            u = np.sort(q, 1); p = (u[:, -1]-u[:, -2])/c.A > 2*E.max()+6e-5*skala
            if ((z.argmax(1) != q.argmax(1)) & p).any(): print("INNA KLASA", seed, i); inne += 1; continue
        ok += 1; gor = max(gor, E.max()/max(1e-9, np.ptp(z)))
    print(f"losowe {seed}: zgodne {ok}, odmowy {odm}, źle {inne}; największa granica względem rozrzutu {gor:.2g}; {pow_}", flush=True); return inne
def przypadki():
    """Grafy, na których wcześniejsza wersja się myliła. Dobry kod albo odmowa, nigdy zły kod."""
    from onnx import parser
    wyniki = []
    def t(co, tekst, odmowa=None, X=None, liczby=False, opset=17, mn=1, partia=None):
        m = parser.parse_model(f'<ir_version:8,opset_import:["":{opset}]> ' + tekst); ks = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
        if partia: m.graph.input[0].type.tensor_type.shape.dim[0].dim_value = m.graph.output[0].type.tensor_type.shape.dim[0].dim_value = partia
        try: kod, c, (st, on), b = na.konwertuj(m, "p.onnx", "liczby" if liczby else None, na.Fraction(mn))
        except na.Odmowa as e: wyniki.append((co, odmowa is not None and odmowa in str(e), str(e))); return
        X = np.random.default_rng(5).integers(0, 256, (1500, int(np.prod(ks)))); X[:700] = np.clip(X[:700, :1] + np.random.default_rng(6).integers(-3, 4, X[:700].shape), 0, 255)
        s = na.sesja(m); typ = {1: np.float32, 11: np.float64, 7: np.int64, 2: np.uint8}[m.graph.input[0].type.tensor_type.elem_type]; z = np.stack([np.asarray(s.run(None, {m.graph.input[0].name: (x*float(na.Fraction(mn))).astype(typ).reshape(ks)})[0], float).reshape(-1) for x in X]); q = c.licz(X); E = c.blad_wyniku.max(); w = aim_wynik(on, X)
        if z.shape[1] == 1 and q.shape[1] > 1: u = np.sort(q, 1); dob = not ((z[:, 0] != q.argmax(1)) & ((u[:, -1]-u[:, -2])/c.A > 2*E + 1e-4)).any()
        else: dob = (np.abs(q/c.A - z) <= E + 2e-5*max(1, np.abs(z).max())).all()
        dob = dob and w == ([" ".join(map(str, v))+"\n" for v in q.tolist()] if liczby else [str(v) for v in q.argmax(1)]); wyniki.append((co, dob and odmowa is None, f"granica {E:.3g}"))
    G2 = "float[2,2] w={1.0,0.0,0.0,1.0}"
    t("Clip do FLT_MAX", "g (float[1,2] x) => (int64[1] y) <%s, float[2] b={4.0,0.0}, float lo={0.0}, float hi={3.4028235e38}> { a = Gemm(x,w,b) c = Clip(a,lo,hi) y = ArgMax<axis=1,keepdims=0>(c) }" % G2)
    t("Clip od -FLT_MAX", "g (float[1,2] x) => (float[1,2] y) <%s, float[2] b={3.0,0.0}, float lo={-3.4028235e38}, float hi={200.0}> { a = Gemm(x,w,b) y = Clip(a,lo,hi) }" % G2, liczby=True)
    t("Max z ogromną stałą", "g (float[1,2] x) => (float[1,2] y) <%s, float[2] b={0.2,0.0}, float lo={-1e30}> { a = Gemm(x,w,b) y = Max(lo,a) }" % G2, liczby=True)
    t("Cast do float16", "g (float[1,2] x) => (float[1,1] y) <float[2,1] w={200.0,100.0}> { a = MatMul(x,w) b = Cast<to=10>(a) y = Cast<to=1>(b) }", "zaokrągla", liczby=True)
    t("Softmax, liczby całkowite, ArgMax", "g (float[1,2] x) => (int64[1] y) <%s> { a = MatMul(x,w) b = Softmax(a) c = Cast<to=7>(b) y = ArgMax<axis=1,keepdims=0>(c) }" % G2, "Po Softmax")
    t("Softmax, Reshape, ArgMax", "g (float[1,2] x) => (int64[2] y) <float[2,4] w={1.0,0.0,1.0,0.0,0.0,1.0,0.0,1.0}, int64[2] k={2,2}> { a = MatMul(x,w) b = Softmax(a) c = Reshape(b,k) y = ArgMax<axis=1,keepdims=0>(c) }", "nie obejmuje")
    t("Softmax, Squeeze, ArgMax", "g (float[1,2] x) => (int64 y) <%s, int64[1] k={0}> { a = MatMul(x,w) b = Softmax(a) c = Squeeze(b,k) y = ArgMax<axis=0,keepdims=0>(c) }" % G2)
    t("nieużywany Softmax", "g (float[1,2] x) => (float[1,2] y) <%s> { y = MatMul(x,w) z = Softmax(y) }" % G2, liczby=True)
    t("nieużywany Sigmoid", "g (float[1,2] x) => (float[1,2] y) <%s> { y = MatMul(x,w) z = Sigmoid(y) }" % G2, liczby=True)
    t("Sigmoid w środku", "g (float[1,2] x) => (float[1,2] y) <%s> { z = Sigmoid(x) y = MatMul(z,w) }" % G2, "nie ma odpowiednika")
    t("stary Softmax ze stałej", "g (float[1,4] x) => (int64[1] y) <float[1,2,2] c={9.0,1.0,1.0,1.0}, int64[2] k={1,4}> { s = Softmax(c) r = Reshape(s,k) z = Add(x,r) y = ArgMax<axis=1,keepdims=0>(z) }", opset=11)
    t("waga przez DequantizeLinear", "g (float[1,2] x) => (float[1,2] y) <uint8[2,2] q={200,3,10,250}, float s={0.01}, uint8 z={128}> { w = DequantizeLinear(q,s,z) y = MatMul(x,w) }", liczby=True)
    t("ogromne liczby", "g (float[1,2] x) => (int64[1] y) <float[2,2] w={1e14,1e14,-1e14,2e14}, float[2] b={-1e14,1e14}, float[2,2] v={0.3,0.45,0.7,-0.9}> { a = Gemm(x,w,b) r = Relu(a) c = MatMul(r,v) y = ArgMax<axis=1,keepdims=0>(c) }", "1e12")
    t("zera i szum", "g (float[1,3] x) => (int64[1] y) <float[3,2] w={0.3,-0.7,0.1,0.2,0.9,0.4}> { r = Relu(x) d = Sub(x,r) z = MatMul(d,w) y = ArgMax<axis=1,keepdims=0>(z) }")
    t("wiersz zerowy", "g (float[1,2] x) => (float[1,3] y) <float[2,3] w={0.02,0.0,-0.01,0.015,0.0,0.02}> { y = MatMul(x,w) }", liczby=True, mn="1/255")
    t("mnożenie dwóch wartości", "g (float[1,2] x) => (float[1,2] y) { a = Relu(x) y = Mul(a,x) }", "zależną od danych", liczby=True)
    t("dwie wersje normalizacji", "g (float[1,2,1] x) => (float[1,2,1] y) <float[2] s={2.0,0.5}, float[2] b={1.0,-3.0}, float[2] m={100.0,20.0}, float[2] v={4.0,9.0}> { y = BatchNormalization(x,s,b,m,v) }", liczby=True, opset=11)
    t("ta sama stała jako waga i wyraz wolny", "g (float[2,2] x) => (float[2,2] y) <float[2,2] w={2e-5,2e-5,2e-5,2e-5}> { q = Gemm(x,w,w) y = Add(x,q) }", liczby=True)
    t("Gemm, dane tylko w C", "g (float[1,4] x) => (float[1,4] y) <float[1,1] a={3e-3}, float[1,4] b={3e-3,3e-3,3e-3,3e-3}> { y = Gemm(a,b,x) }", liczby=True)
    t("stare Pad z wypełnieniem", "g (float[1,3] x) => (float[1,1] y) { p = Pad<pads=[0,1,0,1],value=1e-5>(x) y = ReduceSum<axes=[1]>(p) }", liczby=True, opset=10)
    t("średnia co do bitu", "g (float[1,1,7] x) => (float[1,1,1] y) { y = GlobalAveragePool(x) }", liczby=True)
    t("bajty sklejone ze stałą", "g (uint8[1,3] x) => (float[1,4] y) <uint8[1,1] c={7}> { b = Concat<axis=1>(x,c) y = Cast<to=1>(b) }", liczby=True)
    t("Softmax tylko dla kształtu", "g (float[1,2] x) => (float[1,2] y) <%s> { a = MatMul(x,w) b = Softmax(a) k = Shape(b) y = Reshape(a,k) }" % G2, liczby=True)
    t("Sigmoid na końcu", "g (float[1,2] x) => (float[1,1] y) <float[2,1] w={1.0,-1.0}> { a = MatMul(x,w) y = Sigmoid(a) }", "usuń je z modelu")
    t("partia dwóch przykładów", "g (float[2,3] x) => (float[2,3] y) { y = Relu(x) }", "partia 1")
    t("dowolna partia zapisana jako -1", "g (float[1,2] x) => (float[1,2] y) <%s> { y = MatMul(x,w) }" % G2, liczby=True, partia=-1)
    m = h.make_model(h.make_graph([h.make_node("AveragePool", ["x"], ["a"], kernel_shape=[4, 4], strides=[4, 4]), h.make_node("Flatten", ["a"], ["f"]), h.make_node("MatMul", ["f", "w"], ["y"])], "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 1, 28, 28])], [h.make_tensor_value_info("y", T.FLOAT, [1, 10])], [nh.from_array(np.random.default_rng(1).normal(size=(49, 10)).astype(np.float32), "w")]), opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    kod, c, _, b = na.konwertuj(m); wyniki.append(("sumy pośrednie zamiast 7840 mnożeń", len(c.uzyte) == 49, f"{len(c.uzyte)} zmiennych"))
    zle = [w for w in wyniki if not w[1]]
    for w in wyniki: print("dobrze" if w[1] else "ŹLE   ", w[0], "|", w[2][:110])
    print(f"przypadki: {len(wyniki)}, źle {len(zle)}"); return len(zle)

if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(bool(losowe(int(a[1]), int(a[2])) if a[0] == "losowe" else {"kolor": kolor, "cyfry": cyfry, "przypadki": przypadki}[a[0]]()))
