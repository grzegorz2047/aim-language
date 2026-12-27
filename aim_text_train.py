"""Uczenie sąsiedztwa słów i odtwarzalna deklaracja eksperymentu."""
from collections import Counter, defaultdict
from base64 import b64encode, b64decode
from pathlib import Path
import json
import re

import numpy as np

from aim_text_model import (ASSETS, DIM, LIMIT, MARGIN, PINNED, artifacts, digest,
                            encode, publish)
from aim_text_profile import _fingerprints, check_splits, plain, words

ROOT = Path(__file__).resolve().parent
DEFAULT = Path("examples") / "text9" / "model"


def default_folder():
    from aim_assets import example_model
    return example_model()


def base_assets(source=None):
    if source is not None:
        files = {k: (Path(source) / k).read_bytes() for k in ASSETS}
    else:
        root = ROOT / "examples"
        if not (root / "lab7" / "compact.onnx").is_file():
            return base_assets(default_folder())
        files = {"marks.onnx": (root / "lab7" / "compact.onnx").read_bytes(),
                 "marks.safetensors": (root / "lab7" / "weights.safetensors").read_bytes(),
                 "notes.onnx": (root / "lab6" / "notes.onnx").read_bytes(),
                 "features.json": encode(json.loads((root / "lab6" / "features.json").read_bytes()))}
    if {k: digest(v) for k, v in files.items()} != PINNED:
        raise ValueError("Niezgodne zasoby modeli znakowych i notatek.")
    return files


def read_lines(path):
    if Path(path).stat().st_size > 32*1024*1024:
        raise ValueError("Przekroczono limit 32 MiB tekstu.")
    return [s.strip() for s in Path(path).read_text("utf-8-sig").splitlines() if s.strip()]


def history_set(history):
    raw = b64decode(history, validate=True)
    if not raw or len(raw) % 12:
        raise ValueError("Nie można sprawdzić historii treningu.")
    return {raw[i:i+12] for i in range(0, len(raw), 12)}


def history_for(lines, old=None):
    known = history_set(old) if old else set()
    known.update(fp[:12] for line in lines for fp in _fingerprints(line))
    return b64encode(b"".join(sorted(known))).decode("ascii")


def vocabulary(lexicon):
    entries = lexicon["forms"]
    mapping = {word: i for i, (word, _) in enumerate(entries, 1)}
    groups = defaultdict(list)
    for word, count in entries:
        groups[plain(word)].append(word)
    for key, group in groups.items():
        group.sort(key=lambda word: (-entries[mapping[word]-1][1], word != key, word))
    # Identyfikator kontekstu zależy od hasła, a nie od jego pisowni w wejściu.
    context = {k: mapping[v[0]] for k, v in groups.items() if len(k) >= 3}
    return mapping, dict(groups), context


def optimize(params, samples, seed, *, epochs=32, local=False):
    """Warunkowy softmax. Gradienty uczą jednocześnie oba słowniki wektorów."""
    if not samples:
        return params
    rng = np.random.default_rng(seed)
    n = len(params["prior"])
    x = np.array([s[0] for s in samples], np.int32)
    y = np.array([s[1] for s in samples], np.int32)
    ids = np.full((len(samples), 8), -1, np.int32)
    for i, (_, _, values) in enumerate(samples):
        ids[i, :len(values)] = values
    weights = [params[k].astype(np.float64)/8 for k in ("context", "spelling")]
    ctx, prediction = weights
    if not local:
        for array, dataset in zip(weights, (x, ids)):
            active = np.unique(dataset)
            active = active[active > 0]
            array[active] = rng.normal(0, .24, (len(active), DIM))
    prior = params["prior"].astype(np.float64)/64
    rate = .072 if not local else .025
    # Losowanie dotyczy tylko materiału uczącego. Wyniki walidacji nie sterują wagami.
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 256):
            sample = order[start:start+256]
            rows, labels, group = x[sample], y[sample], ids[sample]
            known = np.maximum(0, group)
            h = ctx[rows].sum(axis=1)
            code = prediction[known]
            logits = (code*h[:, None, :]).sum(axis=2) + prior[known]
            logits[group < 0] = -1.e6
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            p[np.arange(len(rows)), labels] -= 1
            grad = np.sum(p[:, :, None]*code, axis=1)
            step = rate/(1 + epoch*.03)
            np.add.at(ctx, rows, -step * grad[:, None, :])
            np.add.at(prediction, known, -step * p[:, :, None] * h[:, None, :])
            if local:
                np.add.at(prior, known, -step * p)
            ctx[0] = prediction[0] = 0
            prior[0] = 0
            # Ogranicz krok także dla często powtarzanych słów w jednej partii.
            for array, idx in ((ctx, rows), (prediction, known)):
                unique = np.unique(idx)
                array[unique] = np.clip(array[unique], -3.875, 3.875)
    result = {"context": np.rint(ctx*8).astype(np.int8),
              "spelling": np.rint(prediction*8).astype(np.int8),
              "prior": np.clip(np.rint(prior*64), -8192, 8192).astype(np.int32)}
    return result


def fit(train, valid, *, seed=901):
    train, valid = list(train), list(valid)
    check_splits(train, valid)
    counts = Counter(token.original.lower() for line in train for token in words(line))
    if not counts or len(counts) >= LIMIT:
        raise ValueError(f"Wymagany słownik od 1 do {LIMIT-1} form.")
    lexicon = {"forms": sorted(counts.items())}
    mapping, groups, context = vocabulary(lexicon)
    n = len(mapping) + 1
    prior = np.rint(64*np.log1p([0] + [c for _, c in lexicon["forms"]])).astype(np.int32)
    params = {"context": np.zeros((n, DIM), np.int8),
              "spelling": np.zeros((n, DIM), np.int8), "prior": prior}
    pairs = Counter()
    samples = []
    for line in train:
        for token in words(line):
            variants = groups[token.key][:8]
            target = token.original.lower()
            if len(variants) < 2 or target not in variants:
                continue
            ctx = [context.get(c, 0) for c in token.context]
            ids = [mapping[w] for w in variants]
            for i in ctx:
                if i:
                    pairs[mapping[target], i] += 1
            samples.append((ctx, variants.index(target), ids))
    lexicon["pairs"] = [[i, j, count] for (i, j), count in sorted(pairs.items())]
    params = optimize(params, samples, seed)
    report = {"seed": seed, "train_lines": len(train), "validation_lines": len(valid),
              "forms": len(counts), "context_examples": len(samples),
              "train_digest": digest(encode(train)), "validation_digest": digest(encode(valid))}
    return params, lexicon, report


def train_model(train, valid, dest, *, seed=901, assets=None):
    lines = read_lines(train)
    params, lexicon, report = fit(lines, read_lines(valid), seed=seed)
    files = artifacts(params, lexicon, base_assets(assets))
    return publish(dest, files, report, history=history_for(lines))


def build(source, base_dir, dest, *, assets=None):
    """Ograniczona, jawna deklaracja do przyszłego połączenia z aim build."""
    code = re.sub(r"(?m)^\s*#[^\n]*", "", source)
    match = re.fullmatch(
        r'\s*text\s+[A-Za-z_][A-Za-z_0-9]*\s*\{\s*profile\s+pl\s+'
        r'train\s+"([^"\n]+)"\s+validate\s+"([^"\n]+)"\s+'
        rf'window\s+2\s+candidates\s+8\s+embedding\s+{DIM}\s+margin\s+{MARGIN}\s+'
        r'seed\s+([0-9]{1,9})\s*\}\s*', code)
    if not match:
        raise ValueError("Oczekiwano deklaracji text zgodnej z examples/text9/context.aim.")
    train, valid, seed = match.groups()
    return train_model(Path(base_dir)/train, Path(base_dir)/valid, dest,
                       seed=int(seed), assets=assets)
