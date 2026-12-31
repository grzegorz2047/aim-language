"""Frozen post-development sample. Evaluate without adapting the policy to these notes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))

from aim_lang.learn.notes import Observer, skeleton
from aim_lang.learn.reader import benchmark
from aim_lang.learn.project import Project
from demos.uczenie17.ocena import run_trial, verify, train_demo

FROZEN = {
    "aim_lang/learn/reader.py":"d879313ce42e2043c769717a4cd8764d8b6734f5039e1e2c1fee758741fe97d2",
    "demos/proba17/antigravity.jsonl":"e983de3bc9808494607561278abb60df182352ea32184a171a5ea30225395896",
    "demos/proba17/claude.jsonl":"88caed5ee1b8d4573ff94efe9f7e99fad2162c651cf655370fb467b0b5a41bf4"
}


def assess(details=False):
    for name, digest in FROZEN.items():
        raw = (ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        if sha256(raw).hexdigest()!=digest:
            raise ValueError(f"Zmieniono {name}. Utwórz nową próbę.")
    verify()
    train, old = train_demo(confirm=True)
    observer = Observer(train)
    seen = {skeleton(row["text"]) for row in train}
    paths = [ROOT / "demos" / folder / (who+".jsonl")
             for folder in ("lekcje","uczenie17/proby") for who in ("antigravity","claude")]
    known = run_trial(old, observer, paths, seen, False)
    if known["unique"]["count"] != 219:
        raise ValueError("Zmieniono zestaw kontrolny.")

    class Candidate:
        def observe(self, texts):
            return benchmark(train, texts)

    files = [HERE/"antigravity.jsonl", HERE/"claude.jsonl"]
    control = run_trial(old, observer, files, set(seen), False)
    # Separate regression on the actual, opt-in product with no name expansion.
    with tempfile.TemporaryDirectory() as temp:
        project = Project.create(Path(temp)/"projekt")
        for quote, value in (("Alfa Druk","ALFA"),("Beta Papier","BETA")):
            edit = project.correct("Wystawca: " + quote, quote, value)
            entry = project.learn(edit, confirm=edit["token"])
            review = project.compare(entry["id"])
            project.activate(entry["id"], confirm=review["token"])

        class Active:
            def observe(self, texts):
                return project.predict_many(texts, source="document")

        product = run_trial(Active(), observer, files, set(seen), False)
    result = run_trial(Candidate(), observer, files, seen, True)
    unique = [x for x in result["rows"] if not x["duplicate"]]
    result["project"] = product["unique"]["candidate"]
    result["project_sources"] = [s["candidate"] for s in product["by_source"]]
    result["previous"] = control["unique"]["candidate"]
    result["mistakes"] = [[r["source"],r["number"],r["group"],r["expected"],r["candidate"]]
                          for r in unique if r["candidate"] not in ("ASK",r["expected"])]
    result["human_trial"] = False
    result["general_activation"] = False
    if not details:
        result.pop("rows")
    return result


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--details", action="store_true", help="Wypisz też przykłady i grupy")
    args = cli.parse_args()
    report = assess(args.details)
    if not args.details:
        report.pop("groups")
    print(json.dumps(report,ensure_ascii=False))
