"""Koszyk na jednostke (11.0) oraz ortogonalna nauka skrotow opakowan (1 slowo -> 1 kolumna)."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aim_lang.records.extensions import Artifact, compile_pair
from aim_lang.core.contracts import load_tensors, save_tensors
from aim_lang.frames.program import FrameProgram

BASKET_WIRE = struct.Struct("<BHHBBHHBBHHB")
SHOPS = {1: "Sklep A", 2: "Sklep B", 3: "Sklep C", 4: "Dyskont", 5: "Osiedlowy", 6: "Bazarek"}
UNITS = {1: "g", 2: "ml", 3: "szt"}
PACK_CLASSES = {
    1: (1, 250),
    2: (1, 500),
    3: (1, 1000),
    4: (2, 500),
    5: (2, 1000),
    6: (3, 6),
    7: (3, 10),
    8: (1, 300),
}
WIDTH = 32
BASE_WORDS = (
    "cwierc", "kostka", "polkg", "paczka500", "kg", "kilo",
    "poll", "but05", "litr", "but1l", "6pak", "dziesiatka",
)
BASE_LABELS = (1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7)


def initial_weights():
    weights = np.zeros((len(PACK_CLASSES) + 1, WIDTH), np.float32)
    weights[np.array(BASE_LABELS), np.arange(len(BASE_WORDS))] = 2.0
    bias = np.zeros(len(PACK_CLASSES) + 1, np.float32)
    bias[0] = 1.0
    return save_tensors({"weight": weights, "bias": bias})


def _compile_alias(raw):
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "skroty.safetensors").write_bytes(raw)
        return compile_pair((HERE / "skrot.aim").read_text("utf-8"), work)


def _check_matrix():
    # 32 one-word inputs + 4 refusal cases (two words, value=2, no word, unknown=1).
    rows = np.zeros((WIDTH + 4, WIDTH + 1), np.uint8)
    rows[:WIDTH, 1:] = np.eye(WIDTH, dtype=np.uint8)
    rows[WIDTH, 1:3] = 1
    rows[WIDTH + 1, 1] = 2
    rows[WIDTH + 3, 0] = 1
    rows[WIDTH + 3, 1] = 1
    return rows


def _predict_alias(program, rows):
    out, length, status = program.run(rows)
    if np.any(status) or np.any(length != 1) or np.any(out > len(PACK_CLASSES)):
        raise ValueError("Bledny wynik programu skrot.aim.")
    return out[:, 0]


@dataclass(frozen=True)
class PackVersion:
    names: tuple
    labels: tuple
    raw: bytes
    pair: tuple
    model: FrameProgram

    @property
    def key(self):
        return sha256(self.raw).hexdigest()[:12]

    @classmethod
    def checked(cls, names, labels, raw, pair):
        if len(set(names)) != len(names) or len(names) != len(labels) or len(names) > WIDTH:
            raise ValueError("Bledny slownik skrotow opakowan.")
        expected = np.zeros(WIDTH + 4, np.uint8)
        expected[:len(labels)] = labels
        safe, onnx = (FrameProgram(blob, ext) for blob, ext in zip(pair, (".safetensors", ".onnx"), strict=True))
        for prog in (safe, onnx):
            if not np.array_equal(_predict_alias(prog, _check_matrix()), expected):
                raise ValueError("Nowa wersja zmienia wczesniejszy skrot lub pomija odmowe.")
        return cls(names, labels, raw, pair, safe)

    @classmethod
    def base(cls):
        raw = (HERE / "skroty.safetensors").read_bytes()
        if raw != initial_weights():
            raise ValueError("Zmieniona baza skrotow. Odtworz skroty.safetensors.")
        pair = tuple((HERE / f"skrot.{ext}").read_bytes() for ext in ("safetensors", "onnx"))
        return cls.checked(BASE_WORDS, BASE_LABELS, raw, pair)

    def _rebuild(self, extras):
        if len(BASE_WORDS) + len(extras) > WIDTH:
            raise ValueError("Brak wolnej kolumny wag.")
        layer = load_tensors(initial_weights())
        w = layer["weight"].copy()
        bias = layer["bias"]
        for offset, (_, label) in enumerate(extras):
            if label not in PACK_CLASSES:
                raise ValueError(f"Nieznana klasa opakowania: {label}")
            col = len(BASE_WORDS) + offset
            w[label, col] += 1.0
            w[0, col] -= 1.0
        raw = save_tensors({"weight": w, "bias": bias})
        names = BASE_WORDS + tuple(word for word, _ in extras)
        labels = BASE_LABELS + tuple(label for _, label in extras)
        return self.checked(names, labels, raw, _compile_alias(raw))

    def extras(self):
        return list(zip(self.names[len(BASE_WORDS):], self.labels[len(BASE_WORDS):]))

    def teach(self, word, pack_class):
        word = word.strip().lower()
        if not word or word in self.names or len(self.names) >= WIDTH or pack_class not in PACK_CLASSES:
            raise ValueError("Podaj nowe slowo, wolna kolumne i klase 1..8.")
        return self._rebuild(self.extras() + [(word, pack_class)])

    def forget(self, word):
        word = word.strip().lower()
        current = self.extras()
        kept = [(w, lbl) for w, lbl in current if w != word]
        if len(kept) == len(current):
            raise ValueError(f"Slowo {word!r} nie nalezy do nauczonych skrotow sesji.")
        return self._rebuild(kept)

    def rollback(self):
        current = self.extras()
        if not current:
            raise ValueError("Brak nauczonych skrotow do cofniecia.")
        return self._rebuild(current[:-1])

    def lookup(self, word):
        word = word.strip().lower()
        row = np.zeros((1, WIDTH + 1), np.uint8)
        if word in self.names:
            row[0, 1 + self.names.index(word)] = 1
        else:
            row[0, 0] = 1
        return int(_predict_alias(self.model, row)[0])


def compare_basket(artifact, offer_a, offer_b, offer_c=(0, 0, 0, 0)):
    raw = BASKET_WIRE.pack(*offer_a, *offer_b, *offer_c)
    batch = np.frombuffer(raw, np.uint8).reshape(1, BASKET_WIRE.size)
    out, length, status = artifact.run(batch)
    if int(status[0]) != 0:
        raise ValueError(f"Model odrzucil koszyk status={int(status[0])}")
    return bytes(out[0, :int(length[0])]).decode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("onnx", "safetensors"), default="onnx")
    args = parser.parse_args(argv)
    basket = Artifact.open(HERE / f"koszyk.{args.format}")
    v0 = PackVersion.base()
    old_ok = compare_basket(basket, (1, 600, 300, 1), (1, 900, 500, 2))
    mixed = compare_basket(basket, (1, 600, 300, 1), (3, 900, 6, 2))
    print(f"Baza ({v0.key}):")
    print(f"  6 zl / 300 g (Sklep A) vs 9 zl / 500 g (Sklep B) -> {old_ok}")
    print(f"  300 g vs 6 szt                                   -> {mixed}")
    print(f"  nieznany skrot 'zgrzewka'                        -> klasa {v0.lookup('zgrzewka')}")

    v1 = v0.teach("zgrzewka", 6).teach("duza", 2)
    cls_duza = v1.lookup("duza")
    unit_b, qty_b = PACK_CLASSES[cls_duza]
    with_alias = compare_basket(basket, (1, 600, 300, 1), (unit_b, 900, qty_b, 2))
    print(f"Po nauce 'zgrzewka'->6 szt, 'duza'->500 g ({v1.key}):")
    print(f"  6 zl / 300 g vs 9 zl / duza                      -> {with_alias}")
    print(f"  stare porownanie bez zmian                       -> {old_ok == compare_basket(basket, (1, 600, 300, 1), (1, 900, 500, 2))}")

    v2 = v1.forget("zgrzewka")
    print(f"Po forget('zgrzewka') ({v2.key}): zgrzewka->{v2.lookup('zgrzewka')}, duza->{v2.lookup('duza')}")
    v3 = v2.rollback()
    print(f"Po rollback() ({v3.key}): zgodny z baza={v3.key == v0.key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
