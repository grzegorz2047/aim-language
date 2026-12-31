"""Two generations of accepted examples in an isolated, temporary registry."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aim_lang.text.editor import Editor
from aim_lang.text.tune import record, tune, activate, rollback

HERE = Path(__file__).resolve().parent
ROUND_TWO = ("Kupujemy pączki", "Świeże pączki", "Ciepłe pączki", "Wybieramy pączki",
             "Pyszne pączki", "Odbieram paczki", "Wyślij paczki", "Paczki pod drzwiami",
             "Paczki odebrane", "Paczki dotarły")


def run():
    with TemporaryDirectory() as work:
        root = Path(work)
        registry, valid = root / "registry", HERE / "valid.txt"
        activate(registry, HERE / "model", confirm=True)
        journal = root / "two.jsonl"
        for text in ROUND_TWO:
            record(journal, text.replace("pączki","paczki"), text, consent=True)

        def sample():
            model = Editor(registry)
            outcome = [model.scan("Wybieramy " + w, method="network")[-1]["suggestion"]
                       for w in ("sad", "paczki")]
            return {"version": model.version, "words": outcome}

        history = [sample()]
        for i, data in enumerate((HERE / "consented.jsonl", journal), 1):
            candidate = root / f"model-{i}"
            report = tune(registry, data, valid, candidate)
            if not report["published"] or report["parent"] != history[-1]["version"]:
                raise ValueError(f"Wstrzymano wersję {i}. Sprawdź raport walidacji.")
            # This example explicitly approves only the two prewritten tutorial journals.
            activate(registry, candidate, confirm=True, valid_path=valid)
            history.append(sample())
        rollback(registry)
        history.append(sample())
        if history[-1] != history[1]:
            raise ValueError("Po wycofaniu otrzymano inną odpowiedź.")
        return history


if __name__ == "__main__":
    for label, item in zip(("Start", "Runda 1", "Runda 2", "Powrót"), run(), strict=True):
        print(f"{label:8} {item['version'][:12]}  {' / '.join(item['words'])}")
