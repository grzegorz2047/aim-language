"""Zbuduj stronę Asystent kursu z dwóch wersji fikcyjnego planu i programu AIM."""
import argparse
import base64
import hashlib
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.assistant import core as assistant
from aim_lang.records.extensions import compile_pair, FORMATS
from aim_lang.tools.wasm import compile_plan
from aim_lang.frames.program import FrameProgram

GOALS = ("sala", "termin", "koszt")


def snapshot(project, manifest):
    """Preserve the actual quotes, including any superseded rows, for each verdict."""
    answers = []
    for group in project.scopes:
        for goal in GOALS:
            answer = project.fact(goal, group, manifest=manifest)
            if answer["decision"] != "HIT" or len(answer["evidence"]) != 1:
                raise ValueError(f"Brak jednoznacznego wpisu dla {group}/{goal}.")
            item = {key: answer[key] for key in ("decision", "value", "unit", "evidence", "replaced",
                                                  "query", "manifest_sha256", "policy_sha256")}
            for record in item["evidence"] + item["replaced"]:
                data = (project.root / (record["source_id"] + ".json")).read_bytes()
                start, stop = record["span"]
                if (hashlib.sha256(data).hexdigest() != record["source_sha256"]
                        or data[start:stop].decode("utf8") != record["quote"]):
                    raise ValueError("Niezgodny fragment źródła.")
            if item["evidence"][0]["fields"]["value"]["value"] != item["value"]:
                raise ValueError("Cytat nie uzasadnia odpowiedzi.")
            answers.append(item)
    # Different layouts prevent confusing the result id with an intent number.
    if manifest != project.manifest:
        answers.reverse()
    return answers


def cases():
    with TemporaryDirectory() as work:
        root = Path(work) / "kurs"
        assistant.initialize(root)
        project = assistant.Project(root)
        if project.scopes != ["A", "B"] or set(project.routes) != set(GOALS):
            raise ValueError("Sprawdź układ grup i celów w przykładzie.")
        manifest = json.loads(project.manifest.read_text("utf8"))
        manifest["sources"] = [s for s in manifest["sources"] if s["id"] != "zmiany"]
        earlier = root / "wczesniej.json"
        earlier.write_bytes(assistant.encode(manifest))
        plans = [snapshot(project, path) for path in (earlier, project.manifest)]
        config = project.config
        lessons = [dict(text=row["text"], goal=GOALS.index(row["intent"]) + 1 if row["intent"] else 4)
                   for row in config["lessons"]]
        return dict(contextWords=assistant.CONTEXT_WORDS, plans=plans, day=config["day"], lessons=lessons, guards=config["guards"],
                    labels=[project.routes[g]["label"] for g in GOALS], goals=GOALS, groups=project.scopes)


def test_matrix():
    rows, expected = [], []
    for facts in ([1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1], [1, 0, 3, 0, 5, 0]):
        for group, goal in itertools.product(range(3), range(5)):
            rows.append([group, goal, *facts])
            if not group:
                expected.append([2, 1])
            elif not goal:
                expected.append([2, 2])
            else:
                index = facts[(group-1)*3 + goal-1] if goal <= 3 else 0
                expected.append([int(bool(index)), index])
    return rows, expected


def compile_demo():
    pair = compile_pair((HERE / "wybor.aim").read_text("utf8"), HERE)
    rows, expected = test_matrix()
    invalid = [[1, 1, 1, 2, 3, 4, 5, 7], [3, 1, 1, 2, 3, 4, 5, 6]]
    for raw, ext in zip(pair, FORMATS, strict=True):
        model = FrameProgram(raw, ext)
        out, n, status = model.run(np.array(rows + invalid, np.uint8))
        if (out[:len(rows)].tolist() != expected or status.tolist() != [0]*len(rows)+[1,1]
                or n.tolist() != [2]*len(rows)+[0,0]):
            raise ValueError(f"Niezgodny wynik {ext}.")
    model = FrameProgram(pair[0], FORMATS[0])
    wasm, meta = compile_plan(model.plan, model.networks)
    print(f"{len(rows)+len(invalid)} prób na format w ONNX i SafeTensors.")
    return dict(meta, data=base64.b64encode(wasm).decode("ascii"),
                sha256=hashlib.sha256(pair[0]).hexdigest())


def build(output):
    data = dict(cases(), model=compile_demo())
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (HERE / "widok.html").read_text("utf8").replace("__DATA__", body)
    output = Path(output)
    if output.suffix.lower() != ".html" or output.resolve() == (HERE / "widok.html").resolve():
        raise ValueError("Wybierz osobny plik HTML.")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(html, "utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist/kurs20.html"))
    build(parser.parse_args().output)
