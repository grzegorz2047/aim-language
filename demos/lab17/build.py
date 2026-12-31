"""Długie nagrania. Budowa niezależnego pliku do użytku offline."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.records.source import compile_record
from aim_lang.tools.wasm import compile_plan
from aim_lang.frames.program import FrameProgram


def models():
    safe, onnx = compile_record((HERE / "zdarzenie.aim").read_text("utf8"), HERE)
    graph = FrameProgram(safe, ".safetensors")
    wasm, meta = compile_plan(graph.plan, graph.networks)
    return safe, onnx, wasm, meta


def digest(text):
    return base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


def render(wasm, meta):
    module = dict(meta, data=base64.b64encode(wasm).decode())
    code = "\n".join((HERE / name).read_text("utf8") for name in ("wave.js", "app.js"))
    code = code.replace("__WASM__", json.dumps(module, sort_keys=True))
    style = (HERE / "style.css").read_text("utf8")
    template = (HERE / "page.html").read_text("utf8")
    return (template.replace("__SCRIPT_HASH__", digest(code)).replace("__STYLE_HASH__", digest(style))
            .replace("__STYLE__", style).replace("__SCRIPT__", code)).encode()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, help="Zapisz wyłącznie samodzielny HTML.")
    target = cli.parse_args().output
    safe, onnx, wasm, meta = models()
    html = render(wasm, meta)
    if target is None:
        target = HERE / "Nagrania.html"
        for ext, raw in (("onnx", onnx), ("safetensors", safe), ("wasm", wasm)):
            (HERE / ("zdarzenie." + ext)).write_bytes(raw)
    if target.suffix.lower() != ".html" or target.resolve() == HERE / "page.html":
        cli.error("Wybierz nazwę pliku HTML inną niż szablon.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(html)
    print(target, len(html), "B", meta)


if __name__ == "__main__":
    main()
