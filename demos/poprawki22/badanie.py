"""Reproducible, synthetic intent-suggestion study. No deployment or network access."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from aim_lang.assistant.semantic import SemanticStudent, normalize
from aim_lang.assistant import project
from demos.semantyka20.porownaj import nearest, words

SIZES = (0, 1, 5, 10, 20)
GOALS = {"paczka": "Miejsce odbioru paczki", "odpady": "Termin odbioru odpadów",
         "zwrot": "Sposób zwrotu do biblioteki", "cena": "Koszt wysyłki"}
BASELINES = ("slownik", "reguly", "bm25", "menu")
FROZEN = {
    "lekcje": "0cbb152d3fb8181e391cefeea39d73e019126a45dafbd81ffc0310f8216eae44",
    "wybor": "1c0ea2c26539048f192bf3468d8a28940385843846b2b013503a37866b468b60",
    "kontrola": "96a13b4949a83a6172335b36b103409b20612e33cef8f6fdebefb4b33b8067db",
    "proba": "ef0ba8a934d6c64b01ecbe83345dc9aaa3572a0dd91b53472f08322262308b9e",
}

# Hand-written resources are visible and counted, separately from approved lessons.
GROUPS = (
    "paczka paczke paczki paczek przesylka przesylki przesylke",
    "miejsce gdzie dokad lokalizacja punkt punkcie adres automat automacie",
    "odbior odebrac odbioru odebranie",
    "odpady odpadow smieci papier papieru makulatura makulatury szklo szkla",
    "kiedy termin data date dzien dnia",
    "zwrot oddac oddam zwrocic zwrotu wrzutni wrzutnia",
    "ksiazka ksiazke ksiazki gre gra gry planszowke biblioteki bibliotece",
    "cena koszt kosztuje oplata koszty zaplace cennik",
    "wysylka wysylki wysylke wyslanie nadania nadanie kurierem kurierska kurierskiej",
)
ALIASES = {word: group.split()[0] for group in GROUPS for word in group.split()}
BLOCK = set("nie bez brata siostry przedluzyc zmienic reklamacje".split())
PHRASES = ("za mnie",)
RULES = {
    "paczka": {"paczka", "miejsce"},
    "odpady": {"odpady", "kiedy"},
    "zwrot": {"zwrot", "ksiazka"},
    "cena": {"cena", "wysylka"},
}


def read_split(name, seen, root=HERE):
    raw = (root / f"{name}.json").read_bytes()
    if sha256(raw).hexdigest() != FROZEN[name]:
        raise ValueError(f"Zmieniono próbę {name}. Przygotuj osobną wersję badania.")
    rows = []
    for label, text in json.loads(raw):
        key = " ".join(words(text))
        if label not in (*GOALS, None) or key in seen or not key:
            raise ValueError(f"Powtórzone lub błędne pytanie w {name}.")
        seen.add(key)
        rows.append(dict(text=text, intent=label))
    return rows


def canonical(text):
    return tuple(ALIASES.get(w, w) for w in words(text))


def simple(method, lessons):
    known = {normalize(row["text"]): row["intent"] for row in lessons}
    aliases = {}
    for row in lessons:
        aliases.setdefault(canonical(row["text"]), set()).add(row["intent"])
    counts = Counter(v for v in known.values() if v is not None)
    if method in ("bm25", "tfidf"):
        predict = nearest(lessons, method)
    elif method == "slownik":
        def predict(text):
            options = aliases.get(canonical(text), set())
            return next(iter(options)) if len(options) == 1 else None
    elif method == "reguly":
        def predict(text):
            tokens = canonical(text)
            if BLOCK.intersection(tokens) or any(p in " ".join(tokens) for p in PHRASES):
                return None
            matches = [key for key, rule in RULES.items() if rule.issubset(tokens)]
            return matches[0] if len(matches) == 1 else None
    elif method == "menu":
        first = counts.most_common(1)[0][0] if counts else None
        def predict(text):
            return first
    else:
        raise ValueError("Nieznana metoda.")

    def suggest(text):
        key = normalize(text)
        return known[key] if key in known else predict(text)

    return suggest


def offer(intent, order=None):
    """At most one suggestion. An explicit choice is required even if confident."""
    if intent is not None and intent not in GOALS:
        raise ValueError("Nieznany cel.")
    return dict(decision="CLARIFY", suggestion=intent, options=[*(order or GOALS), None])


def score(rows, labels):
    correct = wrong = missed = refused = traps = 0
    for row, got in zip(rows, labels, strict=True):
        expected = row["intent"]
        if expected is None:
            if got is None:
                refused += 1
            else:
                traps += 1
        elif got is None:
            missed += 1
        elif got == expected:
            correct += 1
        else:
            wrong += 1
    return dict(correct=correct, wrong=wrong, missed=missed, refused=refused,
                trap_suggestions=traps, net=correct-wrong-traps)


def select(lessons, validation):
    scores = {}
    for method in BASELINES:
        suggest = simple(method, lessons)
        scores[method] = score(validation, [suggest(r["text"]) for r in validation])

    def rank(method):
        s = scores[method]
        return s["net"], -s["trap_suggestions"], s["correct"]

    return dict(method=max(BASELINES, key=rank), validation=scores)


def question(text, n=20):
    """Interactive comparison only. The answer key of the final trial is never read."""
    if n not in SIZES:
        raise ValueError("Wybierz 0, 1, 5, 10 lub 20 lekcji.")
    seen = set()
    lessons = read_split("lekcje", seen)
    chosen = select(lessons, read_split("wybor", seen))["method"]
    prefix = lessons[:n]
    counts = Counter(row["intent"] for row in prefix)
    menu = sorted(GOALS, key=lambda g: -counts[g])
    result = {"aim": offer(SemanticStudent(prefix).predict(text))}
    for method in (chosen, "tfidf"):
        result[method] = offer(simple(method, prefix)(text), menu if method == "menu" else None)
    return dict(lessons=n, labels=GOALS, decline="Żaden z tych celów", proposals=result)


def compare(control, current, proposed):
    """Check each independent control, not just the net change in accuracy."""
    def cost(expected, predicted):
        return 0 if predicted == expected else 1 if predicted is None else 2

    losses, gains = [], []
    for i, (row, old, new) in enumerate(zip(control, current, proposed, strict=True), 1):
        difference = cost(row["intent"], new) - cost(row["intent"], old)
        if difference > 0:
            losses.append(i)
        elif difference < 0:
            gains.append(i)
    return dict(losses=losses, gains=gains, replace=bool(gains) and not losses)


def promotion(levels):
    """Report observed regressions separately from missing human evidence."""
    blocked = ["NO_HUMAN_TRIAL", "NO_TIMED_COMPARISON"]
    if any(item["regression"]["losses"] for item in levels):
        blocked.append("CONTROL_REGRESSION")
    if any(item["lessons"] != item["exact"] for item in levels):
        blocked.append("LESSON_MISMATCH")
    wrong = [item["trial"]["aim"]["wrong"] + item["trial"]["aim"]["trap_suggestions"] for item in levels]
    if any(new > old for old, new in zip(wrong, wrong[1:])):
        blocked.append("MORE_WRONG_SUGGESTIONS")
    return dict(allowed=not blocked, reasons=blocked, users=0, correct_per_10_minutes=None,
                required=dict(new_cases=100, traps=60, authors=10, pilot_users=12, improvement_percent=15,
                              confidence_percent=95, fewer_decisions_or_faster=True, wrong_final_answers_on_traps=0))


def _evaluate(model, texts):
    return dict(fingerprint=model.fingerprint, suggestions=model.predict_many(texts))


def _restart(folder, texts):
    """Use a fresh interpreter, with no reference to the training objects."""
    program = """
import json, sys
from pathlib import Path
from demos.poprawki22.badanie import SemanticStudent, SIZES, _evaluate
texts = json.load(sys.stdin)
result = [_evaluate(SemanticStudent.load(Path(sys.argv[1]) / str(n)), texts) for n in SIZES]
print(json.dumps(result))
"""
    proc = subprocess.run([sys.executable, "-c", program, str(folder)], cwd=ROOT, timeout=90,
                          input=json.dumps(texts), encoding="utf-8", capture_output=True)
    if proc.returncode:
        raise RuntimeError(f"Błąd po restarcie: {proc.stderr}")
    return json.loads(proc.stdout)


def _verify_frame(folder, model, texts, labels):
    """Run the same features through the compiled AIM program and ONNX Runtime."""
    import numpy as np
    import onnxruntime as ort
    from aim_lang.records.extensions import compile_pair
    from aim_lang.frames.program import FrameProgram

    frames = np.asarray([list(model.features(text)) for text in texts], np.uint8)
    expected = [model.labels.index(label) for label in labels]
    source = (HERE / "podpowiedz.aim").read_text("utf8")
    for raw, ext in zip(compile_pair(source, folder), (".safetensors", ".onnx"), strict=True):
        output, length, status = FrameProgram(raw, ext).run(frames)
        if not (length == 1).all() or status.any() or output[:, 0].tolist() != expected:
            raise ValueError(f"Niezgodność programu AIM {ext}.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    engine = ort.InferenceSession(str(folder / "intencje.onnx"), options, providers=["CPUExecutionProvider"])
    actual = [int(engine.run(None, {"input": row[None, :]})[0].argmax()) for row in frames.astype(np.float32)]
    if actual != expected:
        raise ValueError("Niezgodność klasyfikatora w ONNX Runtime.")


def _verified_models(folder, lessons, rows):
    texts = [row["text"] for row in rows]
    snapshots = []
    for n in SIZES:
        model = SemanticStudent(lessons[:n])
        before = _evaluate(model, texts)
        model.export(folder / str(n))
        _verify_frame(folder / str(n), model, texts, before["suggestions"])
        after = _evaluate(SemanticStudent.load(folder / str(n)), texts)
        if after != before:
            raise ValueError("Eksport zmienił predykcję lub odcisk modelu.")
        snapshots.append(before)
    if _restart(folder, texts) != snapshots:
        raise ValueError("Zmiana wyników po restarcie.")
    for index in range(len(SIZES)-1, 0, -1):
        # Undo a batch by replaying the accepted prefix of the lesson log.
        n = SIZES[index-1]
        if _evaluate(SemanticStudent(lessons[:n]), texts) != snapshots[index-1]:
            raise ValueError("Cofnięcie partii zmieniło wcześniejsze wyniki.")
    return snapshots


def _form_and_source(folder):
    """Public sample only. Do not copy personal lessons or the user's source tree."""
    project_dir = HERE.parent / "zwroty21"
    for name in ("zwroty.aim", "lexicon.json", "sources.json", "reguly.json", "instrukcje.json"):
        shutil.copyfile(project_dir / name, folder / name)
    path = folder / "zwroty.aim"

    def step(text, shadow=False):
        return project.step(path, {}, text, "2027-01-11", shadow=shadow)

    def fingerprint():
        return step("Nowe pytanie kontrolne", shadow=True)["student_sha256"]

    def correction(*args):
        preview = project.lesson(path, *args)
        return project.lesson(path, *args, confirm=preview["token"])

    weights = fingerprint()
    question = "Gdzie oddać książkę po zamknięciu w filii Rynek?"
    other = "Jak oddać książkę po zamknięciu w filii Rynek?"
    proposal = step(question)
    transfer_before = step(other)
    candidate = proposal["candidate"]
    correction("form", candidate["form"], candidate["field"], candidate["value"])
    transfer_after = step(other)
    unsupported = step("Czy mogę przedłużyć książkę?")
    before = step(question)
    if weights != fingerprint():
        raise ValueError("Odmiana zmieniła wagi wyboru celu.")

    source, manifest = folder / "instrukcje.json", folder / "sources.json"
    records, spec = json.loads(source.read_bytes()), json.loads(manifest.read_bytes())
    row = next(r for r in records if r["id"] == "I3")
    row["value"] = "Filia Rynek. Po zamknięciu użyj wrzutni przy bramie."
    source.write_bytes(json.dumps(records, ensure_ascii=False).encode())
    stale = step(question)
    descriptor = next(r for r in spec["sources"] if r["path"] == source.name)
    descriptor["sha256"] = sha256(source.read_bytes()).hexdigest()
    manifest.write_bytes(json.dumps(spec, ensure_ascii=False).encode())
    after = step(question)
    if (stale["decision"] == "HIT" or before["decision"] != "HIT" or after["decision"] != "HIT"
            or before["value"] == after["value"] or after["value"] != row["value"]
            or weights != fingerprint() or before["state"] != after["state"]):
        raise ValueError("Niespójna zmiana dokumentu.")
    correction("undo")
    reversed_form = step(other)
    return dict(transfer=dict(before=transfer_before["reason"], after=transfer_after["decision"],
                              other_goal=transfer_after["state"]["goal"], value=transfer_after["value"],
                              unsupported=unsupported["reason"], undo=reversed_form["reason"]),
                document=dict(before=before["value"], stale=stale["decision"], after=after["value"],
                              claims=project.trace(after)["claims"], student_sha256=weights))


def run(*, details=False):
    seen = set()
    lessons = read_split("lekcje", seen)
    validation = read_split("wybor", seen)
    selection = select(lessons, validation)
    # Holdouts become available only after choosing the baseline.
    control, trial = read_split("kontrola", seen), read_split("proba", seen)
    with TemporaryDirectory() as temp:
        data = _verified_models(Path(temp), lessons, lessons + control + trial + validation)
        independent = _form_and_source(Path(temp))

    current, levels = 0, []
    offset = len(lessons)
    benchmark = offset + len(control)
    method = selection["method"]
    for i, (n, snapshot) in enumerate(zip(SIZES, data, strict=True)):
        proposed = snapshot["suggestions"]
        comparison = compare(control, data[current]["suggestions"][offset:benchmark],
                             proposed[offset:benchmark])
        exact = sum(label == row["intent"] for row, label in zip(lessons[:n], proposed[:n], strict=True))
        if exact != n:
            comparison["replace"] = False
        comparison["previous"] = SIZES[current]
        if comparison["replace"]:
            current = i
        comparison["kept"] = SIZES[current]
        labels = {"aim": proposed[benchmark:benchmark + len(trial)]}
        for variant in (method, "tfidf"):
            suggest = simple(variant, lessons[:n])
            labels[variant] = [suggest(row["text"]) for row in trial]
        metrics = {key: score(trial, values) for key, values in labels.items()}
        stage = dict(lessons=n, exact=exact, checkpoint=snapshot["fingerprint"],
                     regression=comparison, trial=metrics)
        if details:
            stage["suggestions"] = labels
        levels.append(stage)

    return dict(kind="synthetic", data_sha256=FROZEN, selection=selection,
                manual=dict(alias_entries=len(ALIASES), blocking_phrases=len(BLOCK)+len(PHRASES), rules=len(RULES)),
                sizes=dict(lessons=len(lessons), validation=len(validation),
                           control=len(control), questions=sum(row["intent"] is not None for row in trial),
                           traps=sum(row["intent"] is None for row in trial)),
                checkpoints=levels, verification=dict(export=True, restart=True, undo_batches=len(levels)-1,
                    cases_per_level=len(seen), runtimes=["AIM SafeTensors", "AIM ONNX", "ONNX Runtime CPU"]),
                promotion=promotion(levels),
                **independent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wskazówki celu. Zestaw syntetyczny, bez udziału ludzi.")
    parser.add_argument("--details", action="store_true", help="Wszystkie podpowiedzi w kolejności pliku proba.json.")
    parser.add_argument("--question", help="Porównaj podpowiedzi dla własnego pytania.")
    parser.add_argument("--lessons", type=int, choices=SIZES, help="Liczba lekcji do --question. Domyślnie 20.")
    args = parser.parse_args()
    if args.question is None and args.lessons is not None:
        parser.error("--lessons wymaga --question")
    if args.question is not None and args.details:
        parser.error("--details dotyczy zestawu syntetycznego")
    try:
        report = (question(args.question, 20 if args.lessons is None else args.lessons)
                  if args.question is not None else run(details=args.details))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
