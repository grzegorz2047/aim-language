"""AIM 5.9. Stałe progi, poprawne i błędne druki, obce obrazy i koszt decyzji."""

import argparse
from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
import tracemalloc
import zipfile

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from aim_lang.recognition.program import Reader
from aim_lang.recognition.runtime import (BAD_INPUT, CORRECTED, MATCH, PORTS, STATUS, decide, quantize,
                                 scores)


SEED = 82419
GROUPS, PER_GROUP = 128, 16
ERROR_SHARE, NOISE_LIMIT = 0.02, 0.01
CHUNK = 256
# Poziome od góry do dołu: a, g, d. Pionowe od prawej u góry: b, c, e, f.
SEGMENTS = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg",
            "acdefg", "abc", "abcdefg", "abcdfg")


def uci(archive):
    """Czytaj lokalne dane UCI bez rozpakowywania na dysk."""
    with zipfile.ZipFile(archive) as z:
        def read(name, size):
            items = [e for e in z.infolist() if e.filename == name]
            if len(items) != 1 or items[0].file_size > 1_048_576:
                raise ValueError(f"Wymagany jeden plik {name} do 1 MiB.")
            x = np.loadtxt(io.BytesIO(z.read(items[0])), delimiter=",", dtype=np.int64)
            if (x.shape != (size, 65) or x.min() < 0 or x[:, :64].max() > 16 or x[:, 64].max() > 9):
                raise ValueError(f"Niepoprawne dane {name}.")
            return x[:, :64].astype(np.uint8), x[:, 64]
        return read("optdigits.tra", 3823), read("optdigits.tes", 1797)


def segment_fonts(rng, groups):
    """Nowe syntetyczne wzorce. Położenie kresek, nachylenie i grubość wspólne w grupie."""
    table = np.empty((groups, 10, 64), np.uint8)
    y, column = np.mgrid[:32, :32]
    for i in range(groups):
        x = column + rng.uniform(-.17, .17) * (y - 16)
        l, r = rng.uniform(5, 10), rng.uniform(21, 26)
        a, b, c = rng.uniform(2, 4), rng.uniform(14, 17), rng.uniform(27, 30)
        t = rng.uniform(1.7, 3)

        def h(p):
            return (np.abs(y - p) <= t) & (l - 1 <= x) & (x <= r + 1)

        def v(p, start, end):
            return (np.abs(x - p) <= t) & (start - 1 <= y) & (y <= end + 1)

        ink = dict(a=h(a), g=h(b), d=h(c), b=v(r, a, b), c=v(r, b, c), e=v(l, b, c), f=v(l, a, b))
        for digit, names in enumerate(SEGMENTS):
            image = np.logical_or.reduce([ink[key] for key in names])
            table[i, digit] = image.reshape(8, 4, 8, 4).sum((1, 3)).ravel()
    return table


def forms(spec, rng, count):
    """Para formularzy różni się dokładnie jedną cyfrą. Ostatnie pole kontrolne to identity."""
    digits = rng.integers(0, 10, (count, 6))
    digits[:, -1] = 0
    check = np.asarray(spec.tables)[np.arange(6), digits].sum(1)
    digits[:, -1] = -check % 10
    broken = digits.copy()
    pos = np.arange(count), rng.integers(0, 6, count)
    broken[pos] = (broken[pos] + rng.integers(1, 10, count)) % 10
    for data, valid in ((digits, True), (broken, False)):
        sums = np.asarray(spec.tables)[np.arange(6), data].sum(1)
        if not ((sums % spec.modulus == spec.remainder) == valid).all():
            raise ValueError("Próba wymaga reguły Luhna dla sześciu pól.")
    return digits, broken


def panels(spec, test, groups=GROUPS, per_group=PER_GROUP):
    rng = np.random.default_rng(SEED)
    count = groups * per_group
    target, bad = forms(spec, rng, count)
    fresh = segment_fonts(rng, groups)
    fonts = np.arange(count) // per_group
    images, labels = test
    known = np.empty((count, 6, 10, 64), np.uint8)
    for i in range(10):
        known[:, :, i] = images[rng.choice(np.flatnonzero(labels == i), size=(count, 6))]
    rows = np.arange(count)[:, None], np.arange(6)
    valid = known[rows[0], rows[1], target]
    wrong = known[rows[0], rows[1], bad]
    moved = np.zeros_like(valid).reshape(count, 6, 8, 8)
    moved[:, :, :, 1:] = valid.reshape(count, 6, 8, 8)[:, :, :, :-1]
    noisy = rng.integers(0, 17, valid.shape, dtype=np.uint8)
    sparse = np.zeros_like(valid)
    sparse[rows[0], rows[1], rng.integers(0, 64, (count, 6))] = 16
    mixed = valid.copy()
    mixed[:, 0] = noisy[:, 0]
    shuffled = np.take_along_axis(valid, rng.random(valid.shape).argsort(2), axis=2)
    blank, invalid = valid.copy(), valid.copy()
    blank[:, 0] = 0
    invalid[:, 0, 0] = 17
    return target, bad, {
        "new": fresh[fonts[:, None], target],
        "new_bad_print": fresh[fonts[:, None], bad],
        "known": valid, "known_bad_print": wrong, "noise": noisy,
        "sparse": sparse, "shuffled": shuffled, "rotated": valid[:, :, ::-1],
        "one_noise": mixed, "shifted": moved, "blank": blank, "invalid": invalid,
    }


def eval_batch(reader, rows):
    return tuple(np.concatenate(items) for items in zip(*(
        reader.run(rows[i:i+CHUNK]) for i in range(0, len(rows), CHUNK)), strict=True))


def summarize(result, target):
    output, _, status, _, suggestion = result[:5]
    accepted, review = status == MATCH, status == CORRECTED
    good = accepted & (output == target + 48).all(1)
    correct = review & (suggestion == target + 48).all(1)
    counts = {name: int((status == i).sum()) for i, name in enumerate(STATUS)}
    data = {"rows": len(status), "status": counts, "correct_match": int(good.sum()),
            "wrong_match": int((accepted & ~good).sum()),
            "correct_suggestion": int(correct.sum()), "wrong_suggestion": int((review & ~correct).sum())}
    return data, np.stack((good, accepted & ~good), 1).astype(float)


def compare_clean(clean, errors, groups=GROUPS):
    """Sparowany bootstrap po całych grupach wzorców, bez losowania pojedynczych pól."""
    delta = (1-ERROR_SHARE) * (clean["review"] - clean["number"])
    delta += ERROR_SHARE * (errors["review"] - errors["number"])
    means = delta.reshape(groups, -1, 2).mean(1) * 100
    rng = np.random.default_rng(SEED + 1)
    chosen = rng.integers(0, groups, (2000, groups))
    intervals = np.percentile(means[chosen].mean(1), (2.5, 97.5), axis=0)
    return {name: {"delta_pp": float(means[:, i].mean()), "interval_pp": intervals[:, i].tolist()}
            for i, name in enumerate(("correct_match", "wrong_match"))}


def timing(reader, batch):
    for _ in range(5):
        reader.run(batch)
    values = []
    for _ in range(60):
        start = perf_counter_ns()
        reader.run(batch)
        values.append((perf_counter_ns()-start)/1000)
    tracemalloc.start()
    reader.run(batch)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"size": len(batch), "p50_us": float(np.median(values)),
            "p95_us": float(np.percentile(values, 95)), "traced_bytes": peak}


def process_peak():
    """Szczyt procesu od startu, łącznie z bibliotekami i całym zbiorem."""
    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), ("peak", c.c_size_t),
                        ("other", c.c_size_t * 7)]

        values = Counters()
        values.cb = c.sizeof(values)
        c.windll.kernel32.GetCurrentProcess.restype = w.HANDLE
        handle = c.windll.kernel32.GetCurrentProcess()
        if c.windll.psapi.GetProcessMemoryInfo(w.HANDLE(handle), c.byref(values), values.cb):
            return int(values.peak)
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def assess(archive):
    train, test = uci(archive)
    readers = {name: Reader.open(HERE / f"{name}.safetensors") for name in ("number", "review")}
    graphs = {name: Reader.open(HERE / f"{name}.onnx") for name in readers}
    model = readers["review"]
    spec = model.spec
    if (spec.scale, spec.threshold, spec.top, spec.limit) != (256, 940000, 8, 8):
        raise ValueError("Próba wymaga zamrożonych parametrów czytnika review.")
    if readers["number"].spec != replace(spec, name="number", limit=1):
        raise ValueError("Wymagany czytnik number z limitem jednej propozycji.")
    target, broken, samples = panels(spec, test)
    variants = {"number": readers["number"].spec, "four": replace(spec, top=4, limit=4),
                "three_per_field": replace(spec, top=3), "review": spec,
                "top1_rule": replace(spec, limit=1, threshold=0)}
    results = {}
    differences = {}
    checks = 0
    null = np.zeros_like(target, dtype=bool)[:, 0]
    reject = np.full_like(target, -1)
    for name, sample in samples.items():
        rows = np.ascontiguousarray(sample.reshape(-1, 384))
        truth = target if name in ("known", "new", "shifted") else reject
        available = {}
        for backend, reader in readers.items():
            safe = eval_batch(reader, rows)
            graph = eval_batch(graphs[backend], rows)
            for key, a, b in zip(PORTS, safe, graph, strict=True):
                if not np.array_equal(a, b):
                    raise ValueError(f"Niezgodność {backend} {key} {name}.")
            checks += len(rows)
            available[backend] = safe
        if name in ("blank", "invalid") and not (available["review"][2] == BAD_INPUT).all():
            raise ValueError("Przyjęcie błędnego formatu.")
        if name in ("known", "new", "known_bad_print", "new_bad_print"):
            q, numeric = quantize(spec, scores(model.layers, rows))
            for variant in ("four", "three_per_field", "top1_rule"):
                available[variant] = decide(variants[variant], q, null, numeric)
            # Idealne oceny przed klasyfikatorem sprawdzają samą regułę.
            ideal = np.zeros_like(q)
            printed = broken if name.endswith("_bad_print") else target
            np.put_along_axis(ideal, printed[:, :, None], 40*spec.scale, axis=2)
            available["ideal"] = decide(spec, ideal, null, null)
        results[name], differences[name] = {}, {}
        for method, result in available.items():
            stat, flags = summarize(result, truth)
            results[name][method] = stat
            differences[name][method] = flags
        if name in ("known", "new"):
            results[name]["classifier_only_correct"] = int((available["review"][3] == target+48).all(1).sum())
    paired = compare_clean(differences["new"], differences["new_bad_print"])
    noise = max(differences[name]["review"][:, 1].mean()
                for name in ("noise", "sparse", "one_noise", "shuffled", "rotated"))
    passed = (paired["correct_match"]["interval_pp"][0] >= 5 and
              paired["wrong_match"]["interval_pp"][1] <= 0 and noise <= NOISE_LIMIT)
    x = samples["known"][:CHUNK].reshape(-1, 384)
    rng = np.random.default_rng(SEED+2)
    controls, unscaled = [], []
    for _ in range(20):
        random = tuple((rng.normal(size=w.shape).astype("f4"), rng.normal(size=b.shape).astype("f4"))
                       for w, b in model.layers)
        unscaled.append(summarize(Reader(spec, random).run(x), target[:CHUNK])[0])
        he = tuple((w * np.float32((2/w.shape[1])**0.5), np.zeros_like(b)) for w, b in random)
        controls.append(summarize(Reader(spec, he).run(x), target[:CHUNK])[0])
    images, labels = train
    centroid = np.stack([images[labels == i].mean(0) for i in range(10)])
    # -||x-c||² / 64 z pominięciem wspólnego składnika -||x||² / 64.
    linear = ((np.asarray(2 * centroid / 64, "f4"), np.asarray(-(centroid**2).sum(1)/64, "f4")),)
    nearest = {name: summarize(eval_batch(Reader(spec, linear), samples[name].reshape(-1, 384)), target)[0]
               for name in ("new", "known")}
    timing_results = {name: [timing(reader, x[:size]) for size in (1, 64)]
                      for name, reader in (("numpy", model), ("onnx", graphs["review"]))}
    return {"seed": SEED, "groups": GROUPS, "per_group": PER_GROUP, "error_share": ERROR_SHARE,
            "noise_limit": NOISE_LIMIT, "max_foreign_match_rate": float(noise), "passed": bool(passed),
            "scale": spec.scale, "threshold": spec.threshold, "matched_ports_rows": checks,
            "archive_sha256": sha256(Path(archive).read_bytes()).hexdigest(),
            "models": {name: sha256((HERE / f"{name}.onnx").read_bytes()).hexdigest() for name in graphs},
            "system": [platform.system(), platform.machine(), platform.python_version(),
                       np.__version__, ort.__version__], "methods": results, "paired": paired,
            "centroid": nearest, "random_controls": controls, "unscaled": unscaled, "timing": timing_results,
            "process_peak_bytes": process_peak()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive", type=Path, default=ROOT / "dist/uci-digits.zip")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json" or args.output.exists() or args.output.is_symlink():
        parser.error("Podaj nowy plik .json.")
    try:
        result = assess(args.archive)
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
        print(args.output)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"study: {exc}\n")


if __name__ == "__main__":
    main()
