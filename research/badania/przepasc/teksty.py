"""Teksty z PLAN.md. Czyta tylko pliki, które są już na dysku, i sprawdza ich skróty."""
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import numpy as np

RUNDA2 = Path("E:/AIM/antigravity-lab/cloud_lab/results/round2")
ROZMOWY_KOD = RUNDA2 / "r2-sub4-issue19-int3/sub4_int3_replay.jsonl.gz"
WIKI = RUNDA2 / "r2-sub3-issue19-fp32/robocze_npz.tar.gz"
SHA = {ROZMOWY_KOD: "77be762868e8c44c94316b073b83b382f167a09e5a33a49d47e92d5a2264cdbe",
       WIKI: "61232f4ba65432ff7f05388dd63d07becd7e9ef6a65c19f703586423d1411e84"}
RODZAJE = ("wiki", "rozmowy", "kod")
MIN, ROBOCZE, KONCOWE = 128, 256, 320
SKROT = "8677148a57f1726c4e18f42653b53180a94a102b13de3c46a1c020155a29b329"  # skrót wybranych tekstów


def bajty_pliku(p):
    b = Path(p).read_bytes()
    if sha256(b).hexdigest() != SHA[p]:
        raise ValueError(f"inny plik niż w planie: {p}")
    return b


def czytaj_zapis(b):
    """{id: (część, tokeny, średni błąd INT3)} w kolejności z pliku. Pozycje muszą iść po kolei od 0."""
    glowy, tok = {}, {}
    for l in gzip.decompress(b).decode("utf8").splitlines():
        r = json.loads(l)
        if r["type"] == "doc":
            if r["doc_id"] in glowy:
                raise ValueError(f"powtórzony dokument {r['doc_id']}")
            glowy[r["doc_id"]] = r
        elif r["type"] == "t":
            t = tok.setdefault(r["id"], [])
            if r["pos"] != len(t):
                raise ValueError(f"luka w dokumencie {r['id']} na pozycji {len(t)}")
            t.append(r["y"])
    if set(glowy) != set(tok) or any(glowy[k]["n"] != len(tok[k]) for k in tok):
        raise ValueError("liczba tokenów nie zgadza się z nagłówkiem dokumentu")
    return {k: (g["split"], np.array(tok[k]), g["mean_nll"]["M0"]) for k, g in glowy.items()}


def czytaj_wiki(b):
    out = {}
    with tarfile.open(fileobj=io.BytesIO(b)) as t:
        for m in sorted(t.getmembers(), key=lambda m: m.name):
            if m.isfile() and m.name.rsplit("/", 1)[-1].startswith("dok-"):
                with np.load(io.BytesIO(t.extractfile(m).read())) as z:
                    if str(z["zrodlo"]) == "wikitext2":
                        out[str(z["id"])] = np.array(z["y"])
    return out


def wybierz(zapis, wiki):
    """{zbiór: [(rodzaj, id, tokeny)]} według tabeli tekstów w planie."""
    def pula(czesc, ile, dl):
        d = [(k, y[:dl]) for k, (c, y, _) in zapis.items() if c == czesc and len(y) >= MIN][:ile]
        if len(d) != ile:
            raise ValueError(f"za mało dokumentów: {czesc}")
        return d
    w = [(f"wt2_lambda_{i:04}", wiki[f"wt2_lambda_{i:04}"]) for i in range(28)]
    out = {"robocze": {"wiki": [(k, y[:ROBOCZE]) for k, y in w[:8]], "rozmowy": pula("oasst1_seen20", 8, ROBOCZE),
                       "kod": pula("stdlib_seen20", 8, ROBOCZE)},
           "koncowe": {"wiki": [(k, y[:KONCOWE]) for k, y in w[8:]], "rozmowy": pula("oasst1_fresh30", 20, KONCOWE),
                       "kod": pula("stdlib_fresh40", 20, KONCOWE)}}
    out = {z: [(r, k, y) for r in RODZAJE for k, y in d[r]] for z, d in out.items()}
    wsz = [y.tobytes() for d in out.values() for _, _, y in d]
    if len(set(wsz)) != len(wsz):
        raise ValueError("powtórzony tekst")
    return out


def wczytaj():
    zapis = czytaj_zapis(bajty_pliku(ROZMOWY_KOD))
    return wybierz(zapis, czytaj_wiki(bajty_pliku(WIKI))), zapis


def skrot(teksty):
    h = sha256()
    for z in sorted(teksty):
        for r, k, y in teksty[z]:
            h.update(f"{z}|{r}|{k}|{len(y)}|".encode() + np.asarray(y, "<i8").tobytes())
    return h.hexdigest()
