"""Jedna liczba bitów wag: konwersja sieci od cyfr do AIM, simplify, dowód i porównanie w AIM. Użycie: zmierz.py BITY KATALOG"""
import json
import sys
import time
from pathlib import Path

import numpy as np

TU = Path(__file__).resolve().parent
AIM = TU.parents[1]
sys.path[:0] = [str(AIM), str(TU.parent / "claude-onnx-kod")]
import dowod
import simplify


def sesja(on):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.log_severity_level = 1, 3
    return ort.InferenceSession(on, o, providers=["CPUExecutionProvider"])


def licz(s, X):
    """Surowe bajty odpowiedzi AIM: treść, długość i stan każdej ramki."""
    lim = int(json.loads(s.get_modelmeta().custom_metadata_map["aim.frames"])["max_batch"])
    w = [s.run(None, {"input": X[i:i + lim]}) for i in range(0, len(X), lim)]
    return [np.concatenate(x) for x in zip(*w)]


def wejscia():
    t = np.loadtxt(TU.parent / "digits/test.csv", delimiter=",", skiprows=1, dtype=np.int32)
    g = np.random.default_rng(17)
    los = g.integers(0, 256, (6000, 64))
    skr = g.choice([0, 255], (3000, 64))
    jedno = np.concatenate([np.eye(64, dtype=int) * v for v in (1, 16, 255)] + [np.zeros((1, 64), int), np.full((1, 64), 255)])
    return t[:, 64], np.concatenate([t[:, :64], los, skr, jedno]).astype(np.uint8)


def porownaj(stary, nowy):
    from aim_lang.records.source import compile_record
    y, X = wejscia()
    a, b = (licz(sesja(compile_record(k)[1]), X) for k in (stary, nowy))
    for p, q in zip(a, b):
        assert p.dtype == q.dtype and np.array_equal(p, q), "AIM daje inne odpowiedzi"
    assert not a[2].any()
    return float(np.mean(a[0][:len(y), 0] - 48 == y)), len(X)


if __name__ == "__main__":
    bity, kat = int(sys.argv[1]), Path(sys.argv[2])
    import onnx
    import na_aim
    from aim_lang.records.source import compile_record
    m = onnx.load(TU.parent / "claude-onnx-kod/przyklady-aim/cyfry-geste.onnx")
    stary = na_aim.konwertuj(m, "cyfry-geste.onnx", bity=bity)[0]
    t = time.time()
    wezly = lambda k: len(onnx.load_from_string(compile_record(k)[1]).graph.node)
    grupy = simplify.grupuj(simplify.czytaj(stary))
    wyn = {"bity": bity, "było": simplify.policz(stary), "samo grupowanie": simplify.policz(grupy),
           "węzły było": wezly(stary), "węzły grupowanie": wezly(grupy)}
    (kat / f"cyfry-{bity}b.aim").write_text(stary, encoding="utf-8", newline="\n")
    for nazwa, bez in (("najkrótszy", False), ("bez mnożeń", True)):
        try:
            nowy, proby = simplify.upraszczaj(stary, bez)
        except simplify.Odmowa as e:
            wyn[nazwa] = str(e)
            continue
        dowod.sprawdz(stary, nowy)
        wyn["trafność"], wyn["porównanych wejść"] = porownaj(stary, nowy)
        wyn[nazwa] = simplify.policz(nowy), min(proby, key=lambda k: sum(proby[k])), wezly(nowy)
        (kat / f"cyfry-{bity}b-{'bez-mnozen' if bez else 'krotszy'}.aim").write_text(nowy, encoding="utf-8", newline="\n")
    wyn["czas"] = round(time.time() - t, 1)
    print(json.dumps(wyn, ensure_ascii=False))
