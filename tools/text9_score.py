"""Frozen document-paired study. Save scores and sufficient statistics, never input text."""
from pathlib import Path
import argparse
import hashlib
import json
import random
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aim_lang.text.editor import Editor, METHODS
from aim_lang.text.profile import words, plain

BASE = ROOT / "dist/eval9"
SEED = 9081
PROFILES = {"intact": 0, "partial": .4, "full": 1}
FIELDS = ("need", "hit", "correct", "harm", "whole", "review", "review_harm",
          "available", "ambiguous", "winner_ok", "unseen", "unseen_hit")


def damage(text, p):
    rng = random.Random(f"{SEED}:{text}")
    # Only ordinary editable words. IDs, links and code are not restoration targets.
    raw = bytearray(text.encode())
    for item in reversed(list(words(text))):
        word = "".join(plain(c) if c != plain(c) and rng.random() < p else c for c in item.original)
        raw[item.start:item.end] = word.encode()
    return raw.decode()


def measure(targets, records):
    result = dict.fromkeys(FIELDS, 0)
    result["whole"] = 1
    for target, row in zip(targets, records, strict=True):
        expected = target.original
        assert plain(expected) == plain(row["original"])
        need = expected != row["original"]
        good = expected == row["suggestion"]
        result["whole"] &= int(good)
        result["need" if need else "correct"] += 1
        result["hit"] += int(need and good)
        result["harm"] += int(not need and not good)
        result["review"] += int(row["state"] == "REVIEW")
        result["review_harm"] += int(row["state"] == "REVIEW" and not need and row["winner"] != expected)
        result["available"] += int(need and expected in row["choices"])
        result["unseen"] += int(need and not row["seen"])
        result["unseen_hit"] += int(need and not row["seen"] and good)
        if row["known"] >= 2 and expected in row["choices"]:
            result["ambiguous"] += 1
            result["winner_ok"] += int(row["winner"] == expected)
    return list(result.values())


def evaluate(editor, lines, p):
    data = {method: [] for method in METHODS}
    for text in lines:
        gold = list(words(text))
        results = editor.compare(damage(text, p))
        for method in data:
            data[method].append(measure(gold, results[method]))
    return {k: np.array(v, np.int64) for k,v in data.items()}


def totals(data):
    out = {}
    for method, matrix in data.items():
        stats = dict(zip(FIELDS, matrix.sum(axis=0).tolist()))
        for rate, num, den in [("accuracy","hit","need"),("false_change","harm","correct"),
                               ("selection","winner_ok","ambiguous")]:
            stats[rate] = stats[num] / max(1, stats[den])
        out[method] = stats
    return out


def interval(data, left, right, score, den):
    idx = FIELDS.index
    a, b = data[left], data[right]
    diff, sizes = a[:,idx(score)] - b[:,idx(score)], a[:,idx(den)]
    if not sizes.sum():
        return None
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(20):
        rows = rng.integers(len(diff), size=(100, len(diff)))
        d = sizes[rows].sum(axis=1)
        values.extend((diff[rows].sum(axis=1)[d > 0] / d[d > 0]).tolist())
    return [float(diff.sum()/sizes.sum()), *np.quantile(values,[.025,.975]).tolist()]


def recommended_n(data, reference):
    # Approximation for the paired selection end point at 5 pp and 80% power.
    # Work in units of documents to account for clusters of ambiguous words.
    i = FIELDS.index
    a, b = data["network"], data[reference]
    n = a[:,i("ambiguous")]
    if not n.sum():
        return None
    diff = a[:,i("winner_ok")] - b[:,i("winner_ok")]
    residual = diff - n * (diff.sum()/n.sum())
    return int(np.ceil((2.802 * residual.std(ddof=1) / (0.05 * n.mean()))**2))


def read_split(name, plan):
    raw = (BASE / (name+".txt")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan["splits"][name]["sha256"]:
        raise ValueError(f"Zmieniono próbę {name}.")
    return raw.decode().splitlines()


def run(args):
    editor = Editor(args.model)
    lock = args.lock
    plan = json.loads((BASE / "splits.json").read_bytes())
    version = hashlib.sha256((args.model / "manifest.json").read_bytes()).hexdigest()
    if not args.test:
        dev = read_split("dev", plan)
        tables = {p:evaluate(editor, dev, rate) for p,rate in PROFILES.items()}
        scores = {p:totals(d) for p,d in tables.items()}
        allowed = [m for m in ("dictionary","ngram","no_context","ogonek")
                   if all(t[m]["false_change"] <= min(.01,t["dictionary"]["false_change"])
                          for t in scores.values())]
        references, controls, ns = {}, {}, {}
        for profile in PROFILES:
            eligible = allowed or ["dictionary"]
            references[profile] = max(eligible, key=lambda m:scores[profile][m]["accuracy"])
            controls[profile] = max(("dictionary","no_context","ogonek"),
                                    key=lambda m:scores[profile][m]["selection"])
            ns[profile] = recommended_n(tables[profile], controls[profile])
        freeze = dict(plan=plan, model=version, seed=SEED, allowed=allowed, validation=scores,
                      reference=references, control=controls, target_n_for_selection=ns)
        with lock.open("x", encoding="utf8", newline="\n") as f:
            json.dump(freeze, f, indent=2)
        print(allowed, references, controls, ns)
        return
    config = json.loads(lock.read_bytes())
    if (version, plan, SEED) != (config["model"], config["plan"], config["seed"]):
        raise ValueError("Zmiana modelu lub podziału danych po walidacji.")
    target = read_split("target", plan)
    general = read_split("general", plan)
    report = {"lock": hashlib.sha256(lock.read_bytes()).hexdigest(), "profiles": {}}
    for profile, p in PROFILES.items():
        data = evaluate(editor, target+general, p)
        ref, control = config["reference"][profile], config["control"][profile]
        item = {"reference": ref, "control": control}
        for name, end in [("all", len(target)+len(general)), ("target",len(target))]:
            subset = {k:v[:end] for k,v in data.items()}
            item[name] = dict(n=end, scores=totals(subset),
                accuracy_delta=interval(subset,"network",ref,"hit","need"),
                selection_delta=interval(subset,"network",control,"winner_ok","ambiguous"))
        report["profiles"][profile] = item
        print(profile,item["all"]["accuracy_delta"],item["all"]["selection_delta"],flush=True)
    with args.test.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE / "large", type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--test", type=Path)
    run(parser.parse_args())
