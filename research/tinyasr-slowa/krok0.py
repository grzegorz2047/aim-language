"""Krok 0: czy model rozumie sztuczną mowę i czy wycinanie wyników pośrednich niczego nie zmienia.

Użycie: python krok0.py KATALOG_POBRANYCH
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).parent


def norm(text):
    return re.sub(r"[^\w ]", " ", text.lower()).split()


def mistakes(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(d[j] + 1, new[-1] + 1, d[j - 1] + (x != y)))
        d = new
    return d[-1]


def heard(text, word):
    """Czy między słowami ramki stoi słowo brzmiące tak samo jak wypowiedziane."""
    from mowa import phonemes
    from slowa import RAMKA
    got, left, right = norm(text), norm(RAMKA[0]), norm(RAMKA[1])
    if got[:len(left)] != left or got[-len(right):] != right:
        return False
    sound = lambda t: [c for c in phonemes(t + ".") if c not in "ˈˌ"]
    middle = got[len(left):-len(right)]
    return bool(middle) and sound(" ".join(middle)) == sound(word)


def voice_job(args):
    folder, name = args
    from model import Asr
    from mowa import VOICES, Voice, phonemes, sha
    from slowa import KONTROLNE
    from zdania import frame_sentence
    asr, voice = Asr(folder), Voice(folder, name)
    rows, same = [], dict(default_equals_plain=0, own_loop_equals_file=0, sentences=0)
    for s in KONTROLNE:
        x, _ = voice.say(s)
        x = np.r_[np.zeros(4800), x * 0.06 / np.sqrt((x ** 2).mean()), np.zeros(8000)].astype(np.float32)
        _, frames = asr.encode(x)
        steps, _ = asr.decode(frames)
        plain, default = asr.run_original(x).tolist(), asr.run_original(x, True).tolist()
        same["sentences"] += 1
        same["default_equals_plain"] += plain == default
        same["own_loop_equals_file"] += plain == steps
        text = asr.text(steps)
        rows.append(dict(zdanie=s, tekst=text, bledy=mistakes(norm(s), norm(text)), slow=len(norm(s))))
    words = []
    work = json.loads((HERE / "slowa.json").read_text(encoding="utf-8"))["robocze"]["podobne"]
    for w in [w for g in work.values() for p in g for w in p.split("/")]:
        sentence = frame_sentence(voice, w)
        text = asr.text(asr.decode(asr.encode(sentence["audio"])[1])[0])
        words.append(dict(slowo=w, tekst=text, dobrze=heard(text, w)))
    return name, rows, same, words


def main(folder):
    from mowa import VOICES
    with ProcessPoolExecutor(3) as pool:
        result = list(pool.map(voice_job, [(folder, v) for v in VOICES]))
    report = {}
    for name, rows, same, words in result:
        wer = sum(r["bledy"] for r in rows) / sum(r["slow"] for r in rows)
        good = sum(w["dobrze"] for w in words) / len(words)
        report[name] = dict(bledne_slowa=round(wer, 4), zostaje=wer <= 0.15, slowa_w_ramce_dobrze=round(good, 4),
                            zostaje_w_A=wer <= 0.15 and good >= 0.6, zgodnosc=same, zdania=rows, slowa=words)
        print(name, report[name]["bledne_slowa"], report[name]["slowa_w_ramce_dobrze"], same)
    (HERE / "krok0.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
