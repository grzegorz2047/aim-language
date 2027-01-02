"""Przepisuje wagi z modelu ONNX do pliku SafeTensors z nazwami, których używa program AIM.

python przenies.py cyfry|zdania|pisarz MODEL.onnx WYNIK.safetensors
Nazwy są dobrane ręcznie dla każdego z tych trzech modeli. Program AIM i tak sprawdza potem wszystkie rozmiary.
"""
import json
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


def zapisz(sciezka, spis):
    """spis: nazwa -> (rozmiar, funkcja tworząca tablicę), żeby nie trzymać wszystkiego w pamięci."""
    od, opis = 0, {}
    for n, (ks, _) in spis.items():
        ile = 4 * int(np.prod(ks))
        opis[n] = dict(dtype="F32", shape=list(ks), data_offsets=[od, od + ile])
        od += ile
    h = json.dumps(opis, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(sciezka, "xb") as f:
        f.write(len(h).to_bytes(8, "little") + h)
        for n, (ks, zrob) in spis.items():
            a = np.ascontiguousarray(zrob(), "<f4")
            assert a.shape == tuple(ks), (n, a.shape, ks)
            f.write(a.tobytes())
    return od


def cyfry(m):
    w = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    gemm = [n for n in m.graph.node if n.op_type == "Gemm"]
    assert len(gemm) == 2
    r = {}
    for n, nazwa in zip(gemm, ("ukryta", "wynik")):
        at = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        assert at.get("alpha", 1) == at.get("beta", 1) == 1 and not at.get("transA", 0)
        a = w[n.input[1]].T if at.get("transB", 0) else w[n.input[1]]
        r[nazwa + ".a"], r[nazwa + ".b"] = a, w[n.input[2]]
    return {n: (a.shape, lambda a=a: a) for n, a in r.items()}


def zdania(m):
    w = {t.name: t for t in m.graph.initializer}
    skad = {o: n for n in m.graph.node for o in n.output}
    macierz = {}                                    # nazwa wyrazu wolnego -> macierz mnożona tuż przed nim
    for n in m.graph.node:
        if n.op_type == "Add":
            for i in (0, 1):
                if n.input[i] in w and n.input[1 - i] in skad and skad[n.input[1 - i]].op_type == "MatMul":
                    macierz[n.input[i]] = skad[n.input[1 - i]].input[1]
    r = {"slowa": "embeddings.word_embeddings.weight", "miejsca": "embeddings.position_embeddings.weight",
         "ktore_zdanie": "embeddings.token_type_embeddings.weight", "norma.skala": "embeddings.LayerNorm.weight", "norma.dodaj": "embeddings.LayerNorm.bias"}
    for i in range(6):
        for moje, ich in (("uwaga.pytanie", "attention.self.query"), ("uwaga.klucz", "attention.self.key"), ("uwaga.tresc", "attention.self.value"),
                          ("uwaga.wynik", "attention.output.dense"), ("myslenie.w_gore", "intermediate.dense"), ("myslenie.w_dol", "output.dense")):
            b = f"encoder.layer.{i}.{ich}.bias"
            r[f"warstwy.{i}.{moje}"], r[f"warstwy.{i}.{moje}_b"] = macierz[b], b
        for moje, ich in (("norma1", "attention.output"), ("norma2", "output")):
            r[f"warstwy.{i}.{moje}.skala"] = f"encoder.layer.{i}.{ich}.LayerNorm.weight"
            r[f"warstwy.{i}.{moje}.dodaj"] = f"encoder.layer.{i}.{ich}.LayerNorm.bias"
    return {n: (tuple(w[x].dims), lambda x=x: numpy_helper.to_array(w[x])) for n, x in r.items()}


def rozpakuj4(w, nazwa, wejsc, wyjsc):
    """Wagi po 4 bity: bloki po 32 liczby ze wspólną skalą. Wartość to (liczba 0..15 minus 8) razy skala."""
    q = numpy_helper.to_array(w[nazwa + "_Q4"])
    skala = numpy_helper.to_array(w[nazwa + "_scales"]).astype(np.float32).reshape(wyjsc, -1, 1)
    x = np.stack([q & 15, q >> 4], -1).reshape(wyjsc, -1, 32).astype(np.float32) - 8
    return (x * skala).reshape(wyjsc, -1)[:, :wejsc].T


def pisarz(m):
    w = {t.name: t for t in m.graph.initializer}
    D, S = 576, 1536
    # Kąty obrotu w modelu muszą odpowiadać podstawie 100000 zapisanej w kodzie AIM.
    kat = np.arange(100)[:, None] * 100000.0 ** (-np.arange(0, 64, 2) / 64)
    for n, f in (("cos_cache", np.cos), ("sin_cache", np.sin)):
        assert np.abs(numpy_helper.to_array(w[n])[:100] - f(kat)).max() < 2e-3, "inna podstawa rotary"
    zwykla = lambda x: (tuple(w[x].dims), lambda: numpy_helper.to_array(w[x]).astype(np.float32))
    r = {"slowa": zwykla("model.embed_tokens.weight")}
    for i in range(30):
        l = f"model.layers.{i}."
        r[f"warstwy.{i}.norma1"] = zwykla(l + "input_layernorm.weight")
        r[f"warstwy.{i}.norma2"] = zwykla(l + "post_attention_layernorm.weight")
        for moje, ich, a, b in (("uwaga.pytanie", "attn.q_proj", D, D), ("uwaga.klucz", "attn.k_proj", D, 192), ("uwaga.tresc", "attn.v_proj", D, 192),
                                ("uwaga.wynik", "attn.o_proj", D, D), ("myslenie.bramka", "mlp.gate_proj", D, S),
                                ("myslenie.w_gore", "mlp.up_proj", D, S), ("myslenie.w_dol", "mlp.down_proj", S, D)):
            r[f"warstwy.{i}.{moje}"] = ((a, b), lambda x=l + ich + ".MatMul.weight", a=a, b=b: rozpakuj4(w, x, a, b))
    r["norma"] = zwykla("model.layers.30.final_norm_layernorm.weight")
    return r


if __name__ == "__main__":
    rodzaj, model, cel = sys.argv[1:]
    spis = {"cyfry": cyfry, "zdania": zdania, "pisarz": pisarz}[rodzaj](onnx.load(model))
    print(f"{cel}: {len(spis)} tablic, {zapisz(cel, spis) / 1e6:.1f} MB")
