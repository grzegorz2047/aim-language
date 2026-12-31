"""Pauza. Czytanie WAV strumieniami, plan AIM i zapis wybranych cięć."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.frames.program import FrameProgram

BLOCK = 262144
PARTS = {1: "środek", 2: "początek", 4: "koniec"}
SCOPES = {"middle": 1, "start": 2, "end": 4, "edges": 6, "all": 7}


@dataclass(frozen=True)
class Options:
    minimum: int = 1000
    keep: int = 500
    db: int = -48
    scope: str = "middle"

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.minimum, self.keep, self.db))
                or not 20 <= self.minimum <= 65535 or not 1 <= self.keep <= 8000
                or self.keep >= self.minimum or not -90 <= self.db <= -20
                or self.scope not in SCOPES):
            raise ValueError("Próg od −90 do −20 dBFS, minimum 20…65535 ms, "
                             "zostaw 1…8000 ms i mniej niż minimum. Sprawdź zakres cięć.")


@dataclass(frozen=True)
class Cut:
    part: int
    start: int
    stop: int
    left: int
    right: int

    @property
    def removed(self):
        return self.stop - self.start - self.left - self.right


@dataclass(frozen=True)
class Plan:
    rate: int
    channels: int
    frames: int
    fingerprint: bytes
    cuts: tuple[Cut, ...]
    all_quiet: bool = False

    def chosen(self, skip=()):
        ignored = set(skip)
        if any(type(i) is not int or not 1 <= i <= len(self.cuts) for i in ignored):
            raise ValueError("Nie ma takiego numeru cięcia.")
        return [c for i, c in enumerate(self.cuts, 1) if i not in ignored]


def numpy_runs(samples, threshold, floor):
    """Przedziały [początek, koniec). Skrajne mogą przejść do następnego bloku."""
    x = samples[:, 0]
    quiet = (x <= threshold) & (x >= -threshold)
    if samples.shape[1] == 2:
        x = samples[:, 1]
        quiet &= (x <= threshold) & (x >= -threshold)
    edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False)).reshape(-1, 2)
    a, b = edges.T
    return edges[(a == 0) | (b == len(samples)) | (b-a >= floor)]


class Engine:
    def __init__(self, suffix=".onnx"):
        self.graph = FrameProgram.open(HERE / ("gap"+suffix))
        self.limit = self.graph.limit

    runs = staticmethod(numpy_runs)

    def evaluate(self, records):
        return self.graph.run(records)


def source_arg(source):
    return str(source) if isinstance(source, Path) else source


def header(stream):
    rate, channels, n = stream.getframerate(), stream.getnchannels(), stream.getnframes()
    if (stream.getsampwidth() != 2 or stream.getcomptype() != "NONE" or channels not in (1, 2)
            or not 8000 <= rate <= 65535 or n < 1 or n * channels * 2 > 4294967259):
        raise ValueError("Użyj niepustego WAV PCM16, mono lub stereo, 8000…65535 Hz.")
    return rate, channels, n


def blocks(stream, channels, frames, checksum):
    for offset in range(0, frames, BLOCK):
        count = min(BLOCK, frames - offset)
        raw = stream.readframes(count)
        if len(raw) != count * channels * 2:
            raise ValueError("WAV jest urwany. Brakuje próbek.")
        checksum.update(raw)
        yield offset, raw


def intervals(stream, info, db, engine, checksum):
    rate, channels, frames = info
    threshold = int(32768 * 10**(db / 20))
    floor = (20 * rate + 999)//1000  # Żaden legalny profil nie skraca mniej niż 20 ms.
    tail = None
    for offset, raw in blocks(stream, channels, frames, checksum):
        x = np.frombuffer(raw, "<i2").reshape(-1, channels)
        spans = engine.runs(x, threshold, floor)
        if tail is not None and (not len(spans) or spans[0, 0] != 0):
            if offset - tail >= floor:
                yield tail, offset
            tail = None
        for a, b in spans:
            start = offset + int(a) if tail is None else tail
            tail = None
            if b == len(x):
                tail = start
            elif offset + int(b) - start >= floor:
                yield start, offset + int(b)
    if tail is not None and frames - tail >= floor:
        yield tail, frames


def pack(spans, rate, frames, options):
    a, b = spans.T
    rows = np.empty((len(spans), 5), dtype="<u2")
    rows[:, 0] = np.minimum(65535, (b-a) * 1000 // rate)
    rows[:, 1:4] = options.minimum, options.keep, rate
    part = np.where(a == 0, np.where(b == frames, 0, 2), np.where(b == frames, 4, 1))
    rows[:, 4] = part + 256 * SCOPES[options.scope]
    return rows.view(np.uint8)


def decide(spans, rate, frames, options, engine):
    records = pack(spans, rate, frames, options)
    out, length, status = engine.evaluate(records)
    if np.any(status) or np.any(out[:, 0] == 255) or np.any(length != np.where(out[:, 0], 7, 1)):
        raise ValueError("Niepoprawna decyzja dla przerwy.")
    for i in np.flatnonzero(out[:, 0]):
        a, b = map(int, spans[i])
        part = int(out[i, 0])
        left = int.from_bytes(out[i, 1:4], "little")
        right = int.from_bytes(out[i, 4:7], "little")
        if (part != records[i, 8] or not part & records[i, 9] or a >= b or b > frames
                or left+right != (options.keep*rate+999)//1000 or left+right >= b-a
                or (b-a)*1000 < options.minimum*rate or part == 2 and left or part == 4 and right):
            raise ValueError("Plan narusza zadane ograniczenia. Przerwano montaż.")
        yield Cut(part, a, b, left, right)


def analyze(source, options, engine):
    checksum = hashlib.sha256()
    with wave.open(source_arg(source), "rb") as stream:
        info = rate, channels, frames = header(stream)
        cuts, batch = [], []
        for pair in intervals(stream, info, options.db, engine, checksum):
            batch.append(pair)
            if len(batch) == engine.limit:
                cuts.extend(decide(np.asarray(batch, np.int64), rate, frames, options, engine))
                batch.clear()
        if batch:
            cuts.extend(decide(np.asarray(batch, np.int64), rate, frames, options, engine))
    all_quiet = len(batch) == 1 and batch[0] == (0, frames)
    return Plan(*info, checksum.digest(), tuple(cuts), all_quiet)


def render(source, dest, plan, skip=()):
    """Drugi przebieg. Zachowuje pozostałe bajty PCM bez przeliczania amplitud."""
    cuts = plan.chosen(skip)
    checksum = hashlib.sha256()
    size = plan.frames - sum(c.removed for c in cuts)
    with wave.open(source_arg(source), "rb") as stream, wave.open(dest, "wb") as target:
        target.setparams((plan.channels, 2, plan.rate, size, "NONE", "not compressed"))
        if header(stream) != (plan.rate, plan.channels, plan.frames):
            raise ValueError("Zmieniono nagranie. Powtórz analizę.")
        stride, i = plan.channels * 2, 0
        for offset, raw in blocks(stream, plan.channels, plan.frames, checksum):
            end = offset + len(raw) // stride
            pos = offset
            while i < len(cuts):
                c = cuts[i]
                a, b = c.start+c.left, c.stop-c.right
                if a >= end:
                    break
                if a > pos:
                    target.writeframesraw(raw[(pos-offset)*stride:(a-offset)*stride])
                pos = b
                if b > end:
                    break
                i += 1
            if pos < end:
                target.writeframesraw(raw[(pos-offset)*stride:])
        if target.tell() != size or checksum.digest() != plan.fingerprint:
            raise ValueError("Zmieniono nagranie. Powtórz analizę.")


def export(source, output, plan, skip=()):
    if Path(output).suffix.lower() != ".wav":
        raise ValueError("Podaj nowy plik .wav.")
    with tempfile.TemporaryFile() as staging:
        render(source, staging, plan, skip)
        staging.seek(0)
        with Path(output).open("xb") as target:
            shutil.copyfileobj(staging, target, 1048576)


def labels(output, plan, skip=()):
    """Regiony przeznaczone do wycięcia, na osi czasu oryginału."""
    if Path(output).suffix.lower() != ".txt":
        raise ValueError("Wybierz nowy plik etykiet .txt.")
    if not plan.chosen(skip):
        raise ValueError("Nie wybrano żadnych cięć.")
    omitted = set(skip)
    with Path(output).open("x", encoding="utf-8", newline="\n") as f:
        for i, cut in enumerate(plan.cuts, 1):
            if i not in omitted:
                a = (cut.start + cut.left) / plan.rate
                b = (cut.stop - cut.right) / plan.rate
                f.write(f"{a:.9f}\t{b:.9f}\tPauza {i}\n")


def demo(seconds=10, rate=44100, channels=2, seed=911):
    """Syntetyczna próba techniczna. Dwa niezależne kanały szumu, bez mowy."""
    rng = np.random.default_rng(seed)
    pcm = rng.integers(-16, 17, (seconds*rate, channels), dtype=np.int16)
    for t in range(0, seconds, 10):
        for start, end, side in ((1300, 2250, 0), (2490, 3070, 1), (5250, 6800, 0),
                                 (8300, 8500, 1)):
            samples = pcm[(t*1000+start)*rate//1000:(t*1000+end)*rate//1000, side % channels]
            samples[:] = rng.integers(700, 2100, len(samples), dtype=np.int16)
            samples[::2] *= -1
    result = BytesIO()
    with wave.open(result, "wb") as w:
        w.setparams((channels, 2, rate, len(pcm), "NONE", "not compressed"))
        w.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return result.getvalue()


def describe(plan):
    for i, c in enumerate(plan.cuts, 1):
        yield (i, PARTS[c.part], f"{c.start / plan.rate:.3f}", f"{(c.stop-c.start) / plan.rate:.3f}",
               f"{(c.left+c.right) / plan.rate:.6f}", f"{c.removed / plan.rate:.3f}")


def threshold_tip(plan, options):
    """Wyłącznie wskazówka po analizie. Nie prognozujemy liczby cięć."""
    if (plan.cuts or plan.all_quiet or options.scope not in ("middle", "all")
            or options.db >= -20 or (plan.frames-2)*1000 < options.minimum*plan.rate):
        return ""
    trial = "progu -42 dBFS" if options.db == -48 else "nieco wyższego progu (bliżej zera)"
    return f"Jeśli w przerwach słychać szum, spróbuj {trial}. Odsłuchaj cięcia, by zachować ciche głoski."


def main(argv=None):
    cli = argparse.ArgumentParser(description="Pauza • skracanie przerw w narracji WAV PCM16")
    cli.add_argument("source", type=Path, nargs="?", help="bez pliku uruchamia próbę techniczną")
    cli.add_argument("--minimum", type=int, default=1000, help="minimalna pauza w ms")
    cli.add_argument("--keep", type=int, default=500, help="zostaw co najmniej tyle ms")
    cli.add_argument("--db", type=int, default=-48, help="próg szczytowy dBFS")
    cli.add_argument("--scope", choices=SCOPES, default="middle")
    cli.add_argument("--skip", nargs="+", type=int, default=(), help="numery cięć do pominięcia")
    cli.add_argument("--model", choices=("onnx", "safetensors"), default="onnx")
    cli.add_argument("--native-scan", action="store_true",
                     help="użyj szybkiego detektora C obok modelu AIM, wymaga gcc")
    target = cli.add_mutually_exclusive_group()
    target.add_argument("-o", "--output", type=Path, help="nowy WAV, domyślnie tylko raport")
    target.add_argument("--labels", type=Path, help="zapisz regiony do wycięcia jako etykiety TXT")
    args = cli.parse_args(argv)
    try:
        options = Options(args.minimum, args.keep, args.db, args.scope)
        sample = demo() if args.source is None else None
        if sample:
            print("Próba techniczna • szum syntetyczny, bez głosu.")
        with ExitStack() as stack:
            engine = Engine("."+args.model)
            if args.native_scan:
                if __package__:
                    from .native import Native
                else:
                    from native import Native
                engine.runs = stack.enter_context(Native()).runs
            plan = analyze(args.source or BytesIO(sample), options, engine)
        cuts = plan.chosen(args.skip)
        print("Nr\tGdzie\tOd [s]\tByło [s]\tZostaje [s]\tCięcie [s]")
        for row in describe(plan):
            print(*row, "pomijam" if row[0] in args.skip else "", sep="\t")
        print(f"Wybrano {len(cuts)}. Łącznie krócej o {sum(c.removed for c in cuts)/plan.rate:.3f} s.")
        tip = threshold_tip(plan, options)
        if tip:
            print(tip)
        if args.output:
            export(args.source or BytesIO(sample), args.output, plan, args.skip)
            print("Zapisano", args.output)
        if args.labels:
            labels(args.labels, plan, args.skip)
            print("Zapisano", args.labels)
        return 0
    except (ValueError, OSError, EOFError, wave.Error, subprocess.SubprocessError) as exc:
        cli.error(str(exc) or "Niepełny lub błędny plik WAV.")


if __name__ == "__main__":
    raise SystemExit(main())
