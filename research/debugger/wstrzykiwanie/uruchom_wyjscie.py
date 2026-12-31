"""Puść koniec SmolLM2 jako osobne programy AIM. O każdym następnym decyduje mały program decyzji.

    python research/debugger/wstrzykiwanie/uruchom_wyjscie.py wyjscie/decyzja-prog.aim "The opposite of hot is"

Ten plik jest wspólny dla wszystkich programów decyzji. Nie zna progu ani znaczenia sygnału: przekazuje liczbę
programowi decyzji i uruchamia następną część tylko wtedy, gdy odpowiedzią jest „dalej”.
"""

import argparse
from pathlib import Path
import re

import numpy as np

from uruchom import HERE, SENTENCES, Program, before, guard, top
from aim_lang.records.extensions import compile_pair
from netdbg.model import Model, fetch
from netdbg.runner import Runner


class Decision:
    """Program decyzji: rekord z jedną liczbą całkowitą na wejściu, słowo na wyjściu."""

    def __init__(self, path):
        import onnxruntime as ort
        path = Path(path)
        self.session = ort.InferenceSession(compile_pair(path.read_text("utf-8"), path.parent)[1], providers=["CPUExecutionProvider"])

    def __call__(self, number):
        row = np.frombuffer(int(number).to_bytes(2, "little"), np.uint8)[None]
        out = dict(zip((o.name for o in self.session.get_outputs()), self.session.run(None, {self.session.get_inputs()[0].name: row})))
        if int(np.ravel(out["status"])[0]):
            raise ValueError(f"Program decyzji odrzucił liczbę {number}.")
        return bytes(np.asarray(out["output"], np.uint8).ravel()[:int(np.ravel(out["length"])[0])]).decode()


class Chain:
    """Kolejne części sieci z jednego katalogu. Licznik rośnie tuż przed uruchomieniem programu."""

    def __init__(self, folder):
        paths = sorted(Path(folder).glob("czesc-*.aim"), key=lambda p: int(re.search(r"\d+", p.stem)[0]))
        self.layers = [int(re.search(r"\d+", p.stem)[0]) for p in paths]
        self.programs = [Program(p) for p in paths]
        self.starts = [0] * len(paths)
        self.words = self.programs[0].words

    def __call__(self, state, word, decision):
        """Oddaj stan po ostatniej uruchomionej części, jej numer warstwy i sygnały."""
        signals = []
        for i, program in enumerate(self.programs):
            self.starts[i] += 1
            out = program(state)
            width, state = state.shape[1], out[:, :state.shape[1]]
            if i + 1 < len(self.programs):
                signals.append(float(out[word, width]))
                if decision(np.rint(signals[-1])) != "dalej":
                    break
        return state, self.layers[i], signals


def answer(runner, chain, decision, text):
    """Odpowiedź sieci na jedno zdanie: logity, sygnały i liczba uruchomień każdej części."""
    ids, chain.starts = runner.m.encode(text), [0] * len(chain.starts)
    state, _, signals = chain(before(runner, ids, chain.layers[0], chain.words), len(ids) - 1, decision)
    return runner.answer_logits(state[len(ids) - 1]), signals, chain.starts


def main():
    parser = argparse.ArgumentParser(description="Uruchom koniec SmolLM2 z programem decyzji między częściami.")
    parser.add_argument("decyzja", type=Path)
    parser.add_argument("zdania", nargs="*", default=SENTENCES)
    a = parser.parse_args()
    path = a.decyzja if a.decyzja.exists() else HERE / a.decyzja
    chain, decision, runner = Chain(path.parent), Decision(path), Runner(Model.load(fetch()))
    for text in a.zdania:
        logits, signals, starts = answer(runner, chain, decision, text)
        print(text)
        print("   odpowiedź   ", top(runner.m, logits))
        print("   sygnały     ", ", ".join(f"{s:.0f}" for s in signals), "promili")
        print("   uruchomienia", ", ".join(f"warstwa {l}: {n}" for l, n in zip(chain.layers, starts)))


if __name__ == "__main__":
    guard(main)
