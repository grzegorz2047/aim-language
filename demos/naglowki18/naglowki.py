"""Eksperyment AIM Lab. Tylko zamknięty format i jawne zgody w projekcie tymczasowym."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.learn.project import Project
from aim_lang.learn.reader import canonical, span

LESSONS = [("Alfa Druk", "ALFA"), ("Beta Papier", "BETA")]
# Lista nabywców wyłącznie do sprawdzenia, czy drugie pole ma przewidzianą postać.
BUYERS = {"alfa druk", "beta papier", "łąka meble"}
ROLE = {"sprzedawca": "issuer", "wystawca": "issuer",
        "kupujący": "buyer", "nabywca": "buyer", "odbiorca": "buyer"}
TITLE = re.compile(r"(?:faktura(?: vat)?|fv|rachunek)(?: (?:nr )?[0-9]{1,10}(?:[/.-][0-9]{1,10}){0,2})?")
FIELD = re.compile(r"([a-zA-ZĄąĆćĘęŁłŃńÓóŚśŹźŻż]+)[ \t]*:[ \t]*(.*)")
NAME = re.compile(r"[A-Za-zĄąĆćĘęŁłŃńÓóŚśŹźŻż]{1,40}[ \t]+[A-Za-zĄąĆćĘęŁłŃńÓóŚśŹźŻż]{1,40}")


def issuer(text):
    """Przetwarzamy cały nagłówek albo odmawiamy. Cytat zachowuje białe znaki."""
    if not isinstance(text, str) or not 1 <= len(text) <= 1024:
        return None
    if ("\r" in text.replace("\r\n", "") or "\n" not in text
            or any(not c.isprintable() and c not in "\r\n\t" for c in text)):
        return None
    lines = []
    for line in re.finditer(r"[^\r\n]+", text):
        raw = line.group()
        if raw.strip(" \t"):
            lines.append((raw.strip(" \t"), line.start() + len(raw) - len(raw.lstrip(" \t"))))
    if not 2 <= len(lines) <= 5:
        return None
    if TITLE.fullmatch(canonical(lines[0][0])):
        lines.pop(0)
    fields = {}
    while lines:
        current, offset = lines.pop(0)
        match = FIELD.fullmatch(current)
        if not match:
            return None
        role = ROLE.get(match[1].casefold())
        if not role or role in fields:
            return None
        value, start = match[2], offset + match.start(2)
        if not value and lines:
            value, start = lines.pop(0)
        if not NAME.fullmatch(value):
            return None
        fields[role] = (value, start)
    if "issuer" not in fields:
        return None
    quote, start = fields["issuer"]
    if "buyer" in fields:
        buyer = canonical(fields["buyer"][0])
        if buyer not in BUYERS or buyer == canonical(quote):
            return None
    return {"quote": quote, "span": span(text, start, start + len(quote))}


def observe(project, texts):
    proofs = [issuer(text) for text in texts]
    # Ten sam projekt i modele, bez skrótu od nazwy do wyniku w Pythonie.
    notes = ["Wystawca: " + proof["quote"] if proof else "" for proof in proofs]
    predictions = project.predict_many(notes, source="document")
    result = []
    for proof, row in zip(proofs, predictions, strict=True):
        if row["candidate"] != "ASK" and (proof is None or row["evidence"]["quote"] != proof["quote"]):
            raise ValueError("Brak zgodności cytatu z modelem.")
        result.append(dict(candidate=row["candidate"], evidence=proof, authorized=False))
    return result


def approve(project, quote, value):
    correction = project.correct("Wystawca: " + quote, quote, value)
    stage = project.learn(correction, confirm=correction["token"])
    review = project.compare(stage["id"])
    return project.activate(stage["id"], confirm=review["token"])


def measure(rows, results):
    summary = {}
    for case, prediction in zip(rows, results, strict=True):
        actual, expected = prediction["candidate"], case["expected"]
        key = ("needed" if expected == "ASK" else "correct") if actual == expected else (
            "missed" if actual == "ASK" else "wrong")
        for group in ("all", case["group"]):
            count = summary.setdefault(group, dict(correct=0, wrong=0, needed=0, missed=0))
            count[key] += 1
    return summary


def trial(details=False, separate=False):
    casefile = HERE / ("oddzielne.jsonl" if separate else "proby.jsonl")
    rows = [json.loads(line) for line in casefile.read_text("utf8").splitlines()]
    texts = [row["text"] for row in rows]
    with tempfile.TemporaryDirectory() as temp:
        project = Project.create(Path(temp)/"projekt")
        for quote, value in LESSONS:
            approve(project, quote, value)
        baseline = project.predict_many(texts, source="document")
        next_version = observe(project, texts)
    report = dict(before=measure(rows, baseline), after=measure(rows, next_version), count=len(rows),
                  synthetic=True, separate_author=separate, activated=False)
    if details:
        report["rows"] = [dict(**case, before=b["candidate"], after=a["candidate"],
                               evidence=a["evidence"]) for case, b, a in
                          zip(rows, baseline, next_version, strict=True)]
    return report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--confirm-demo", required=True, action="store_true",
                     help="Utwórz dwie fikcyjne lekcje w folderze tymczasowym.")
    cli.add_argument("--details", action="store_true")
    cli.add_argument("--separate", action="store_true", help="Próba drugiego autora.")
    args = cli.parse_args()
    print(json.dumps(trial(args.details, args.separate), ensure_ascii=False, indent=2))
