"""Przygotuj pary do oceny albo policz głosy jednego jawnie oznaczonego recenzenta."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random


HERE = Path(__file__).resolve().parent
ERRORS = ("status", "number", "time", "unit", "action", "language")
BALLOT = ["id", "preferred", "error_A", "error_B"]


def prepare(folder):
    import numpy as np
    import onnxruntime as ort

    rng = Random(7741)
    sides = ["A"] * 50 + ["B"] * 50
    rng.shuffle(sides)
    rows, jobs = [], []
    for i, job in enumerate(rng.sample(range(1000000), 100)):
        number = f"{job:06}"
        minutes = rng.randint(*[(1, 60), (61, 240), (241, 1500)][i % 3])
        rows.append(list(number.encode()) + [minutes % 256, minutes // 256, rng.randrange(256)])
        jobs.append((number, minutes))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    model = (HERE / "notice.onnx").read_bytes()
    session = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])
    out, length, status, path = session.run(None, {"input": np.array(rows, np.uint8)})
    if np.any(status) or np.any(path != 1):
        raise ValueError("Generator nie dostarczył wszystkich komunikatów.")
    files = [folder / k for k in ("pairs.csv", "ballot.csv", "key.json")]
    if any(f.exists() for f in files):
        raise ValueError("Wybierz folder bez plików oceny.")
    folder.mkdir(parents=True, exist_ok=True)
    with files[0].open("x", encoding="utf-8", newline="") as a, files[1].open(
            "x", encoding="utf-8", newline="") as b:
        pairs = csv.writer(a, lineterminator="\n")
        votes = csv.writer(b, lineterminator="\n")
        pairs.writerow(["id", "number", "minutes", "A", "B"])
        votes.writerow(BALLOT)
        for i, (job, t) in enumerate(jobs):
            candidate = bytes(out[i, :length[i]]).decode()
            baseline = f"Potwierdzamy zlecenie {job}. Czas pracy {t} min. Zachowaj numer."
            texts = [candidate, baseline] if sides[i] == "A" else [baseline, candidate]
            pairs.writerow([i + 1, job, t, *texts])
            votes.writerow([i + 1, "", "", ""])
    key = {"pairs_sha256": sha256(files[0].read_text("utf-8").encode()).hexdigest(),
           "model_sha256": sha256(model).hexdigest(), "generator": sides}
    files[2].write_text(json.dumps(key, indent=2) + "\n", "utf-8")


def score(ballot, *, origin, reviewer, folder=HERE):
    if origin not in ("ai", "human") or not reviewer.strip():
        raise ValueError("Oznacz pochodzenie oceny i recenzenta.")
    key = json.loads((folder / "key.json").read_text("utf-8"))
    digest = sha256((folder / "pairs.csv").read_text("utf-8").encode()).hexdigest()
    if (digest != key["pairs_sha256"] or sorted(key["generator"]) != ["A"] * 50 + ["B"] * 50):
        raise ValueError("Niezgodność par z kluczem.")
    result = {"origin": origin, "reviewer": reviewer, "ties": 0, "pairs_sha256": digest,
              "votes_sha256": sha256(Path(ballot).read_bytes()).hexdigest()}
    for variant in ("generator", "template"):
        result[variant] = {"wins": 0, "with_errors": 0, "errors": dict.fromkeys(ERRORS, 0)}
    seen = set()
    with Path(ballot).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != BALLOT:
            raise ValueError("Niepoprawny nagłówek karty ocen.")
        for row in reader:
            if len(row) != 4:
                raise ValueError("Wymagane cztery kolumny.")
            idx, winner, *issues = row
            if (idx not in {str(i) for i in range(1, 101)} or idx in seen
                    or winner not in ("A", "B", "T")):
                raise ValueError(f"Wiersz {idx}. Oczekiwano unikatowego ID i oceny A, B lub T.")
            seen.add(idx)
            gen = key["generator"][int(idx) - 1]
            for side, issue in zip("AB", issues):
                stats = result["generator" if gen == side else "template"]
                codes = [] if issue == "ok" else issue.split("+")
                if len(set(codes)) != len(codes) or not set(codes).issubset(ERRORS):
                    raise ValueError(f"Wiersz {idx}. Wpisz ok lub kody błędów połączone przez +.")
                stats["wins"] += int(side == winner)
                stats["with_errors"] += int(bool(codes))
                for code in codes:
                    stats["errors"][code] += 1
            result["ties"] += int(winner == "T")
    if len(seen) != 100:
        raise ValueError("Do oceny potrzeba 100 wypełnionych par.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ballot", nargs="?", type=Path)
    parser.add_argument("--origin", choices=("ai", "human"))
    parser.add_argument("--reviewer")
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--folder", type=Path, default=HERE)
    args = parser.parse_args()
    try:
        if args.prepare and not args.ballot:
            prepare(args.prepare)
        elif args.ballot and args.origin and args.reviewer and not args.prepare:
            result = score(args.ballot, origin=args.origin, reviewer=args.reviewer, folder=args.folder)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            parser.error("Podaj kartę, --origin i --reviewer albo sam --prepare.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"review: {error}\n")


if __name__ == "__main__":
    main()
