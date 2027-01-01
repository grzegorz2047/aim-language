"""Sztuczna mowa z Pipera: bez losowości, 16 kHz, z granicami głosek podanymi przez generator."""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper
from piper_tts.phoneme_ids import phonemes_to_ids
from piper_tts.phonemize_espeak import EspeakPhonemizer

from model import RATE, session, sha

VOICES = {"gosia": "d322ded1f1daffeab41bbacd43d6f62ac83a4a5d4d63a297aa39f345f506b358",
          "darkman": "cf757ee307e3a7c23d5d8f69934deab51683d01c1c6be376d3e13146020f1530",
          "mc_speech": "4c926111b26753c1b0804bebc239ab490e9d5a16d1b1f5b6aed291cd884e370a"}
LOUDNESS = 0.06                         # wspólna średnia głośność (RMS) każdego wypowiedzenia
MARKS = "ˈˌː"
_phonemizer = EspeakPhonemizer()


def phonemes(text):
    """Znaki głosek z espeak-ng wbudowanego w Pipera, jedno zdanie."""
    parts = _phonemizer.phonemize("pl", text)
    return [p for part in parts for p in part]


def units(text):
    """Głoski słowa bez akcentu. Zwarcie i szum (ts, dʒ…) oraz znak miękkości należą do jednej głoski."""
    out = []
    for c in phonemes(text):
        if c in MARKS or c in " .,?!":
            continue
        if out and (c in "ʲ̧̃" or (c in "sʃɕ" and out[-1] == "t") or (c in "zʒʑ" and out[-1] == "d")):
            out[-1] += c
        else:
            out.append(c)
    return out


def resample(x, source=22050):
    """Widmo obcięte łagodnie między 7,6 a 8 kHz. 441 próbek przechodzi w 320."""
    assert source == 22050
    x = np.pad(x.astype(np.float64), (0, -len(x) % 441))
    n = len(x) // 441 * 320
    f = np.fft.rfft(x)[:n // 2 + 1]
    hz = np.arange(len(f)) * 22050 / len(x)
    f = f * (0.5 + 0.5 * np.cos(np.pi * np.clip((hz - 7600) / 400, 0, 1)))
    return np.fft.irfft(f, n) * n / len(x)


class Voice:
    def __init__(self, folder, name):
        path = Path(folder) / f"glosy/{name}/pl_PL-{name}-medium.onnx"
        assert sha(path) == VOICES[name], f"Inny plik głosu {name}."
        model = onnx.load(path)
        ceil, = [n.output[0] for n in model.graph.node if n.op_type == "Ceil"]
        model.graph.output.append(helper.make_empty_tensor_value_info(ceil))
        self.name = name
        self.session = session(model)
        config = json.loads(Path(f"{path}.json").read_text(encoding="utf-8"))
        self.ids, self.hop = config["phoneme_id_map"], config["hop_length"]
        assert config["audio"]["sample_rate"] == 22050

    def say(self, text=None, symbols=None):
        """Dźwięk 16 kHz o stałej głośności oraz lista (znak, początek, koniec) w próbkach."""
        symbols = list(symbols or phonemes(text))
        missing = [c for c in symbols if c not in self.ids]
        assert not missing, missing
        ids = np.array([phonemes_to_ids(symbols, self.ids)], np.int64)
        wave, count = self.session.run(None, {"input": ids, "input_lengths": np.array([ids.shape[1]], np.int64),
                                              "scales": np.array([0, 1, 0], np.float32)})
        wave, count = wave.ravel(), count.ravel()
        ends = np.cumsum(count) * self.hop * RATE / 22050
        starts = np.r_[0, ends[:-1]]
        # Kolejność numerów: początek, odstęp, potem na przemian znak i odstęp, koniec.
        marks = [(c, round(starts[2 + 2 * i]), round(ends[3 + 2 * i])) for i, c in enumerate(symbols)]
        x = resample(wave)
        return x, marks

    def word(self, text=None, symbols=None):
        """Jedno słowo wypowiedziane osobno, przycięte do głosek i do miejsca, gdzie dźwięk milknie."""
        x, marks = self.say(text + "." if text else None, symbols)
        return trim(x, marks)


def trim(x, marks, margin=80, drop=40.0):
    """Od pierwszego do ostatniego okna 5 ms głośniejszego niż szczyt minus `drop` dB, stała głośność, łagodne brzegi."""
    sound = [(a, b) for c, a, b in marks if c not in MARKS + " .,?!"]
    n = len(x) // 80
    level = 10 * np.log10((x[:n * 80].reshape(n, 80) ** 2).mean(1) + 1e-12)
    loud = np.flatnonzero(level > level.max() - drop)
    start, end = max(0, loud[0] * 80 - margin), min(len(x), (loud[-1] + 1) * 80 + margin)
    y = x[start:end].copy()
    y *= LOUDNESS / np.sqrt((y ** 2).mean())
    ramp = np.linspace(0, 1, 80)
    y[:80] *= ramp
    y[-80:] *= ramp[::-1]
    return y.astype(np.float32), [(c, a - start, b - start) for c, a, b in marks], (sound[0][0] - start, sound[-1][1] - start)
