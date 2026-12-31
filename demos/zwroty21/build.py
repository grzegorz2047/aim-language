"""Build the example from public files only. Emit independent CLI traces for CI."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.assistant.pack import pack
from aim_lang.assistant.project import step, trace
from tools.pages_home import with_home


def traces():
    cases = json.loads((HERE / "rozmowy.json").read_text("utf8"))
    for case in cases["conversations"]:
        state = {}
        for turn in case["turns"]:
            result = step(HERE / "zwroty.aim", state, turn["say"], cases["today"], personal=False)
            state = result["state"]
            turn["cli"] = trace(result)
            for k, expected in turn["expect"].items():
                if expected != turn["cli"][k]:
                    raise ValueError(f"{case['name']} • {turn['say']} • {k}")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--output", type=Path)
    option.add_argument("--traces", action="store_true")
    args = parser.parse_args()
    if args.traces:
        print(json.dumps(traces(), ensure_ascii=False))
    else:
        dest = args.output
        if dest.suffix.lower() != ".html" or dest.is_symlink():
            parser.error("Wybierz .html")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            page = Path(tmp) / "zwroty.html"
            pack(HERE / "zwroty.aim", page, ["reguly", "instrukcje"], title="Zwroty w bibliotece")
            html = with_home(page.read_text("utf8"), '<nav><b>AIM<span>', "<nav><b>{home}<span>")
            page.write_bytes(html.encode())
            page.replace(dest)
