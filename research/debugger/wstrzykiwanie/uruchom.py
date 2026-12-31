"""Wstaw program AIM w miejsce jednej warstwy SmolLM2 i pokaż odpowiedź sieci.

    python research/debugger/wstrzykiwanie/uruchom.py petla/alfa-025.aim "The capital of France is"

Ten plik jest wspólny dla wszystkich programów. Nie wie, co program robi w środku: podaje mu stan przed
warstwą i odbiera stan po niej. Słowa, warstwy przed, warstwy po i odczyt odpowiedzi liczy debugger.
"""

import argparse
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]
from aim_lang.net.cli import _model as compile_aim
from netdbg.model import Model, fetch
from netdbg.runner import Runner

SENTENCES = ("The capital of France is", "The opposite of hot is", "One, two, three, four,", "My cat likes to sleep on the")


class Program:
    """Program AIM skompilowany zwykłym kompilatorem z tego repozytorium i uruchamiany w ONNX Runtime."""

    def __init__(self, path):
        import onnxruntime as ort
        self.graph, self.files = compile_aim(Path(path))
        options = ort.SessionOptions()   # Bez łączenia działań: liczymy dokładnie to, co zapisano w programie.
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.session = ort.InferenceSession(self.graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.words = self.input.shape[0]

    def __call__(self, state):
        return self.session.run(None, {self.input.name: state})[0]


def layer(runner, l, x):
    """Zwykła warstwa liczona debuggerem."""
    z = runner.attention(l, x)[2]
    x = x + z.transpose(1, 0, 2).reshape(len(x), -1) @ runner.m.layers[l].o.T
    return x + runner.mlp(l, x)[1] @ runner.m.layers[l].down.T


def before(runner, ids, l, words):
    """Stan przed warstwą l. Krótszy tekst dopełniamy z prawej strony. Wcześniejsze słowa tego nie widzą."""
    if len(ids) > words:
        raise ValueError(f"Program przyjmuje do {words} tokenów, a zdanie ma {len(ids)}.")
    x = runner.m.emb[np.r_[ids, np.zeros(words - len(ids), int)]]
    for i in range(l):
        x = layer(runner, i, x)
    return x


def after(runner, x, l, word):
    """Logity odpowiedzi po podanym słowie, gdy x jest stanem po warstwie l."""
    for i in range(l + 1, runner.cfg.layers):
        x = layer(runner, i, x)
    return runner.answer_logits(x[word])


def top(model, logits, n=3):
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return "  ".join(f"{model.word(i)} {100 * p[i]:.1f}%" for i in np.argsort(-p)[:n])


def guard(main):
    """Zwykły błąd użytkownika pokaż jednym zdaniem."""
    try:
        main()
    except FileNotFoundError as error:
        sys.exit(f"Błąd: nie ma pliku {error.filename}.")
    except (ValueError, OSError) as error:
        hint = " Najpierw uruchom: python research/debugger/wstrzykiwanie/wagi.py" if "Brak pliku wag" in str(error) else ""
        sys.exit(f"Błąd: {error}{hint}")


def main():
    parser = argparse.ArgumentParser(description="Uruchom program AIM w miejscu jednej warstwy SmolLM2.")
    parser.add_argument("program", type=Path)
    parser.add_argument("zdania", nargs="*", default=SENTENCES)
    a = parser.parse_args()
    program = Program(a.program if a.program.exists() else HERE / a.program)
    # Numer warstwy pochodzi z nazwy pliku wag, z którego korzysta program.
    l = int(re.search(r"-(\d+)\.safetensors", " ".join(program.files))[1])
    runner = Runner(Model.load(fetch()))
    for text in a.zdania:
        ids = runner.m.encode(text)
        x = before(runner, ids, l, program.words)
        print(text)
        print("   zwykła sieć     ", top(runner.m, after(runner, layer(runner, l, x), l, len(ids) - 1)))
        print("   z programem AIM ", top(runner.m, after(runner, program(x), l, len(ids) - 1)))


if __name__ == "__main__":
    guard(main)
