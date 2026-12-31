"""Reproduce the frozen Polish supplier experiment with published synthetic inputs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from aim_lang.learn.notes import Observer, skeleton

LOCK = {
    "notes.py": "195c2a25e1b8fe8fd10b38dd1dae9a6c487baac9a9ebfdf4b8104ac50f5ce7db",
    "train.jsonl": "4e1f690fa657d4da44a8e656a9b602305cb2dbb95d1ce7387f69118779967afd",
    "antigravity.jsonl": "f27da21cfbc288eb9cc030ca66813bef03bc07167eb5a49c02f50d537c39826f",
    "claude.jsonl": "a5f3fe61d463dd6f587f8b9b086b7206edeff55d7c7477262f92ecc9b45d632c",
}


def frozen(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != LOCK[path.name]:
        raise ValueError(f"{path.name} nie należy do zamrożonej próby.")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines()]


def assess():
    frozen(ROOT/"aim_lang/learn/notes.py")
    train = frozen(HERE/"train.jsonl")
    observer = Observer(train)
    seen = {skeleton(r["text"]) for r in train}
    if len(seen) != 20:
        raise ValueError("Potrzeba 20 odrębnych korekt.")
    excluded, scores = [], []
    for source in ("antigravity", "claude"):
        for i, row in enumerate(frozen(HERE/f"{source}.jsonl"), 1):
            key = skeleton(row["text"])
            if key in seen:
                excluded.append([source, i])
                continue
            seen.add(key)
            scores.append(dict(source=source, number=i, **row, **observer.observe(row["text"])))
    return scores, excluded


def report(rows):
    results = {"count": len(rows), "traps": sum(r["expected"] == "ASK" for r in rows)}
    for key in ("N0", "dictionary", "N1"):
        refused = sum(r[key] == "ASK" for r in rows)
        wrong = sum(r[key] not in ("ASK", r["expected"]) for r in rows)
        results[key] = dict(refused=refused, wrong=wrong, correct=len(rows)-refused-wrong)
    for name, changes in (("changed", True), ("unchanged", False)):
        group = [r for r in rows if (r["N0"] != r["N1"]) == changes]
        results[name] = dict(checked=len(group), harms=sum(
            r["N1"] not in ("ASK", r["expected"], r["N0"]) for r in group))
    results["passed"] = bool(results["N0"]["refused"] and
        results["N1"]["refused"]*4 <= results["N0"]["refused"]*3 and
        results["N1"]["refused"] < results["dictionary"]["refused"] and not results["changed"]["harms"])
    return results


if __name__ == "__main__":
    rows, skipped = assess()
    print("Pominięte szablony", skipped)
    print("Pełna próba", json.dumps(report(rows), ensure_ascii=False))
    for group in ("claude", "antigravity", "poprawka", "inne_nie", "inna_rola"):
        print(group, report([r for r in rows if group in (r["source"], r["group"])])["N1"])
    print("Nowe błędy według grup", Counter(r["group"] for r in rows if r["N1"] not in
                                            ("ASK", r["expected"], r["N0"])))
    if "--details" in sys.argv:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))
