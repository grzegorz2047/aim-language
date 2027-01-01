"""Sklejanie zdań z osobno wypowiedzianych kawałków. Badane słowo zaczyna się zawsze w tej samej próbce."""
from functools import lru_cache

import numpy as np

from slowa import RAMKA

START = 2560 * 16                       # 2,56 s. Wielokrotność 160 ms, czyli najrzadszej ramki modelu
PRZERWA_A, PRZERWA_B = 3840, 1600       # cisza wokół słowa: 240 ms w teście A, 100 ms w teście B
OGON = 8000                             # cisza na końcu


@lru_cache(None)
def piece(voice, text, end="."):
    return voice.word(symbols=_symbols(text + end))


@lru_cache(None)
def _symbols(text):
    from mowa import phonemes
    return tuple(phonemes(text))


def glue(voice, before, word, after, gap, start=START, length=None, end_before=","):
    """Cisza + początek + przerwa + słowo + przerwa + koniec + cisza."""
    w, _, _ = piece(voice, word)
    left = piece(voice, before, end_before)[0] if before else np.zeros(0, np.float32)
    right = piece(voice, after)[0] if after else np.zeros(0, np.float32)
    assert len(left) + gap <= start, (before, len(left))
    total = start + len(w) + (gap + len(right) if after else 0) + OGON
    total = max(length or 0, -(-total // 2560) * 2560)
    x = np.zeros(total, np.float32)
    x[start - gap - len(left):start - gap] = left
    x[start:start + len(w)] = w
    if after:
        p = start + len(w) + gap
        x[p:p + len(right)] = right
    return dict(audio=x, start=start, end=start + len(w), after=start + len(w) + gap if after else total)


def frame_sentence(voice, word, start=START):
    return glue(voice, RAMKA[0], word, RAMKA[1], PRZERWA_A, start)
