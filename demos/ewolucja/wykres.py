"""Trzy zatwierdzone programy demonstracyjnego magazynu w jednej stronie offline."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.learn.evolve import Project
from aim_lang.learn.evolve_model import ORDERS, special
from aim_lang.tools.wasm import compile_plan
from aim_lang.frames.program import FrameProgram


def collect(folder):
    profile = folder / "Magazyn"
    project = Project.create(profile, simulator=True)
    deadline = project.status()["deadline"]
    actual = [special(order) for order in ORDERS]
    inputs = np.asarray([(*order, deadline) for order in ORDERS], np.uint8)
    output = {"deadline": deadline, "times": actual, "models": []}
    previous = None
    for level, lesson in enumerate((None, (0, 3, 0, 9), (0, 0, 2, 8))):
        project = Project(profile)
        if lesson:
            proposal = project.propose(lesson, unit="min", confirm=True)
            review = project.review(proposal["id"], simulate=True, confirm=True)
            if not review["eligible"]:
                raise ValueError("Symulator nie dopuścił zmiany.")
            status = project.activate(confirm=review["receipt"], replace=True)
        else:
            status = project.status()
        name = f"N{level}"
        if status["active"] != name:
            raise ValueError("Nieoczekiwane pokolenie symulatora.")
        target = folder / name
        project.export(target, confirm=status["revision"])
        safe = FrameProgram((target / "deadline.safetensors").read_bytes(), ".safetensors")
        wasm, layout = compile_plan(safe.plan, safe.networks)
        y, lengths, flags = safe.run(inputs)
        if any(flags) or not np.all(lengths == 1) or not np.all(y[:, 0] <= 1):
            raise ValueError("Oczekiwano decyzji 0/1 dla każdego zamówienia.")
        decisions = y[:, 0].tolist()
        errors = sum(guess != (n <= deadline) for guess, n in zip(decisions, actual))
        changed = 0 if previous is None else sum(a != b for a, b in zip(previous, decisions))
        if changed != status.get("switched", 0):
            raise ValueError("Zakres zmiany w eksporcie jest inny niż w zatwierdzeniu.")
        output["models"].append({
            "name": name, "lesson": lesson, "errors": errors, "changed": changed,
            "proposed": review["changed_decisions"] if lesson else 0,
            "kept": review["counts"]["keep"] if lesson else 0,
            "at": layout["at"], "wasm": base64.b64encode(wasm).decode("ascii"),
        })
        previous = decisions
    project.revoke(status["versions"][0], confirm=True)
    restored = Project(profile)
    if restored.status()["active"] != "N0" or not restored.predict((0, 4, 2))["fits"]:
        raise ValueError("Wycofanie pierwszej zmiany nie odtworzyło N0.")
    if [m["errors"] for m in output["models"]] != [66, 41, 18]:
        raise ValueError("Wyniki symulatora uległy zmianie. Sprawdź treść pokazu.")
    return output


def dataset():
    with tempfile.TemporaryDirectory(prefix="aim-pokolenia-") as work:
        return collect(Path(work))


def render(data):
    template = (HERE / "szablon.html").read_text("utf8")
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    html = template.replace("__DATA__", text.replace("<", "\\u003c"))
    for tag in ("script", "style"):
        part = html.split("<" + tag + ">", 1)[1].split("</" + tag + ">", 1)[0]
        digest = base64.b64encode(hashlib.sha256(part.encode()).digest()).decode()
        html = html.replace("__" + tag.upper() + "_HASH__", digest)
    return html.encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE / "pokolenia.html")
    dest = cli.parse_args().output
    if dest.suffix.lower() != ".html" or dest.resolve() == HERE / "szablon.html":
        cli.error("Wybierz nazwę pliku HTML inną niż szablon.")
    html = render(dataset())
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(html)
    print(dest, len(html), "B")
