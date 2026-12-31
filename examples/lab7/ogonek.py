"""Kontekst polskiej litery. Obliczenia językowe wykonuje marks.aim."""
from dataclasses import dataclass
from pathlib import Path
import re
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
POLISH = "ąćęłńóśżź"
ASCII = "acelnoszz"
CANDIDATES = ASCII[:-1]
STRIP = str.maketrans(POLISH + POLISH.upper(), ASCII + ASCII.upper())
ADD = dict(zip(CANDIDATES, POLISH[:-1]))
ALPHABET = "abcdefghijklmnopqrstuvwxyz "
INDEX = {c: i for i, c in enumerate(ALPHABET)}
IDENTITY = np.eye(27, dtype=np.uint8)
WORD = re.compile(r"[a-zA-ZąćęłńóśżźĄĆĘŁŃÓŚŻŹ]+")
TOKEN = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+|`[^`\n]*`|"
                   r"(?:[\w-]+\.)+[a-z]{2,}(?:/\S*)?|[#@][\w-]+|\w+[\u0300-\u036f][\w\u0300-\u036f]*|\w+",
                   re.IGNORECASE)
MAX_CHARS = 100000


def plain(text):
    return text.translate(STRIP)


def words(text):
    """Przepuść wyłącznie samodzielne słowa zapisane literami alfabetu polskiego."""
    for match in TOKEN.finditer(text):
        word = match.group()
        if WORD.fullmatch(word):
            yield match.start(), word


def encode_indices(text):
    if not isinstance(text, str) or "\0" in text or len(text) > MAX_CHARS:
        raise ValueError(f"Wklej tekst do {MAX_CHARS} znaków bez znaków NUL.")
    rows, positions = [], []
    for start, word in words(text):
        context = [26]*4 + [INDEX[c] for c in plain(word).lower()] + [26]*4
        for offset, ch in enumerate(word):
            if ch.lower() in CANDIDATES:
                rows.append(context[offset:offset+9])
                positions.append(start+offset)
    indices = np.asarray(rows, dtype=np.uint8).reshape(-1, 9)
    return indices, positions


def encode(text):
    indices, positions = encode_indices(text)
    return IDENTITY[indices].reshape(-1, 243), positions


def records(text):
    return encode(text)[0]


def labels(text):
    _, positions = encode(plain(text))
    return np.asarray([2 if text[p].lower() == "ź" else int(text[p].lower() in POLISH)
                       for p in positions], dtype=np.uint8)


def restore_char(char, label):
    if label == 1:
        chosen = ADD[char.lower()]
    elif label == 2 and char.lower() == "z":
        chosen = "ź"
    else:
        return char
    return chosen.upper() if char.isupper() else chosen


# Formy o kilku znaczeniach. Warianty są jawne i wymagają wyboru człowieka.
AMBIGUOUS = {
    "sad": ("sąd",), "sadu": ("sądu",), "sady": ("sądy",),
    "kat": ("kąt",), "kata": ("kąta",), "katy": ("kąty",),
    "paczki": ("pączki",), "paczka": ("pączka",), "bac": ("bać",),
    "zebra": ("żebra",), "laska": ("łaska", "laską", "łaską"),
    "los": ("łoś",), "lek": ("lęk",), "lad": ("ład", "ląd"),
    "polka": ("półka", "półką", "polką"), "maz": ("mąż",),
    "ze": ("że",),
}


def recase(original, candidate):
    return "".join(c.upper() if src.isupper() else c.lower() for src, c in zip(original, candidate))


@dataclass
class Proposal:
    start: int
    original: str
    neural: str
    choices: tuple
    ambiguous: bool
    selected: int

    @property
    def value(self):
        return self.choices[self.selected]


def render(text, proposals):
    result = list(text)
    for proposal in proposals:
        i = proposal.start
        result[i:i+len(proposal.original)] = proposal.value
    return "".join(result)


class Editor:
    def __init__(self, path=HERE / "marks.onnx"):
        if not __package__:
            sys.path.insert(0, str(HERE.parents[1]))
        from aim_lang.frames.program import FrameProgram
        self.model = FrameProgram.open(path)
        if self.model.width != 243 or self.model.spec["output"] != 1:
            raise ValueError("Wybierz marks.onnx lub marks.safetensors.")

    def infer(self, rows):
        labels = np.empty(len(rows), np.uint8)
        limit = self.model.limit
        for i in range(0, len(rows), limit):
            out, size, status = self.model.run(rows[i:i+limit])
            if np.any(status) or np.any(size != 1) or np.any(out > 2):
                raise ValueError("Niepoprawny wynik modelu znakowego.")
            labels[i:i+limit] = out[:, 0]
        return labels

    def raw(self, text):
        rows, positions = encode(text)
        result = list(text)
        for i, label in zip(positions, self.infer(rows)):
            result[i] = restore_char(text[i], label)
        return "".join(result)

    def suggestions(self, text):
        raw = self.raw(text)
        proposals = []
        for start, original in words(text):
            neural = raw[start:start+len(original)]
            explicit = AMBIGUOUS.get(original.lower(), ())
            if neural == original and not explicit:
                continue
            choices = tuple(dict.fromkeys([original, neural] + [recase(original, c) for c in explicit]))
            proposals.append(Proposal(start, original, neural, choices, bool(explicit),
                                      0 if explicit else 1))
        return proposals

    def restore(self, text):
        return render(text, self.suggestions(text))


def revise(proposal, value):
    if not value or plain(value) != plain(proposal.original) or len(value) != len(proposal.original):
        raise ValueError("Możesz dodać wyłącznie polskie znaki do tego wyrazu.")
    if any(ch.lower() in POLISH and ch != updated for ch, updated in zip(proposal.original, value)):
        raise ValueError("Oryginalne polskie znaki muszą pozostać bez zmian.")
    if value not in proposal.choices:
        proposal.choices += (value,)
    proposal.selected = proposal.choices.index(value)


def read_text(file):
    payload = file.read(4*MAX_CHARS+1)
    if len(payload) > 4*MAX_CHARS:
        raise ValueError("Tekst przekracza limit 100 000 znaków.")
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("Zapisz tekst w formacie UTF-8.") from None
    if len(text) > MAX_CHARS or "\0" in text:
        raise ValueError("Podaj do 100 000 znaków tekstu bez znaków NUL.")
    return text


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Przywróć polskie znaki w tekście UTF-8.")
    parser.add_argument("file", nargs="?", type=Path, help="Tekst UTF-8")
    parser.add_argument("--model", default="onnx", choices=["onnx", "safetensors"])
    parser.add_argument("--stdout", action="store_true", help="Wynik na stdout. Bez nazwy pliku czyta stdin.")
    parser.add_argument("--raw", action="store_true", help="Z --stdout pomiń listę wieloznaczności.")
    args = parser.parse_args()
    if args.raw and not args.stdout:
        parser.error("--raw wymaga --stdout")
    try:
        editor = Editor(HERE / ("marks." + args.model))
        if args.stdout and args.file is None:
            text = read_text(sys.stdin.buffer)
        else:
            with (args.file or HERE / "list.txt").open("rb") as file:
                text = read_text(file)
        if args.stdout:
            result = editor.raw(text) if args.raw else editor.restore(text)
            sys.stdout.buffer.write(result.encode("utf-8"))
            return
        if __package__:
            from .desktop import start
        else:
            sys.modules["ogonek"] = sys.modules[__name__]
            from desktop import start
        start(editor, text, args.file)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
