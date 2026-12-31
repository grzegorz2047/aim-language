"""Build reproducible private train, development and sealed evaluation partitions."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aim_lang.text.profile import unique_lines

BASE = ROOT / "dist/eval9"


def sentences(name):
    lines = (BASE / name).read_text("utf8").splitlines()
    return [s[9:] for s in lines if s.startswith("# text = ")]


def main():
    sys.path.insert(0, str(BASE / "deps"))
    import duckdb
    sources = {}
    for filename in ["train.conllu", "dev.conllu", "test.conllu", "test.parquet", "validation.parquet"]:
        sources[filename] = sha256((BASE / filename).read_bytes()).hexdigest()
    def own(path):
        return (ROOT / path).read_text("utf8").splitlines()
    train = unique_lines(own("examples/text9/train.txt") + sentences("train.conllu"))
    dev = unique_lines(sentences("dev.conllu"), exclude=train)
    previous = sentences("../aim-89/pl_lfg-ud-train.conllu") + own("examples/lab7/train.txt")
    excluded = train + dev + previous + own("examples/text9/valid.txt")
    calendar = []
    for split in ("test", "validation"):
        # MASSIVE pl-PL, calendar / email / lists / alarm. Keep author order by id.
        rows = duckdb.execute("select utt from read_parquet(?) where scenario in (2,7,11,16) order by id",
                              [str(BASE / (split + ".parquet"))])
        calendar.extend(x for (x,) in rows.fetchall())
    target = unique_lines(calendar, exclude=excluded)
    general = unique_lines(sentences("test.conllu"), exclude=excluded + target)
    result = {"source_sha256": sources, "splits": {}}
    for name, lines in dict(train=train, dev=dev, target=target, general=general).items():
        data = ("\n".join(lines) + "\n").encode()
        (BASE / (name + ".txt")).write_bytes(data)
        result["splits"][name] = {"n": len(lines), "sha256": sha256(data).hexdigest()}
    print(json.dumps(result, indent=2))
    (BASE / "splits.json").write_text(json.dumps(result, indent=2)+"\n", "utf8", newline="\n")


if __name__ == "__main__":
    main()
