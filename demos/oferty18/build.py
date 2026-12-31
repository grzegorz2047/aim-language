"""Zbuduj jeden dokument offline z określonym w kodzie układem wejść i modułem Wasm."""

import argparse
import base64
import html
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.records.source import compile_record
from aim_lang.tools.wasm import compile_plan
from aim_lang.frames.program import FrameProgram, metadata


def page(source):
    raw, _ = compile_record(source)
    model = FrameProgram(raw, ".safetensors")
    desc = metadata(raw, ".safetensors")
    fields = json.loads(desc["aim.layout"])
    measures = json.loads(desc["aim.measures"])
    price = dict(low=0, high=50000, unit="PLN", scale=100, units={"PLN": 100})
    mass = dict(low=1, high=10000, unit="kg", scale=1000, units={"kg": 1000, "g": 1})
    keys = ("cenaA", "masaA", "cenaB", "masaB")
    expected = {name: dict(element="u16le", offset=i*2, size=2, shape=[])
                for i, name in enumerate(keys)}
    if fields != expected or measures != dict(zip(keys, [price, mass, price, mass])):
        raise ValueError("Obie ceny i masy muszą mieć zgodne skale, jednostki i układ formularza.")
    module, info = compile_plan(model.plan, model.networks)
    packed = dict(info, measures=measures, data=base64.b64encode(module).decode("ascii"))
    template = HERE.joinpath("page.html").read_text("utf8")
    return template.replace("__MODEL__", json.dumps(packed)).replace("__SOURCE__", html.escape(source))


def build():
    return page(HERE.joinpath("oferty.aim").read_text("utf8").strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("oferty.html"))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(build(), encoding="utf-8", newline="\n")
