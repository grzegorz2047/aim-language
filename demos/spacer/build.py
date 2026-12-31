"""Build the two fixed browser examples from the same models, limits, variants and fixtures as aim tool."""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.tools.tool import Tool, decode
from aim_lang.tools.wasm import compile_plan


def module(graph):
    wasm, meta = compile_plan(graph.plan, graph.networks)
    return dict(meta, data=b64encode(wasm).decode())


def demo(folder, endpoint):
    t = Tool(folder / "settings.json")
    c = t.config
    if c["endpoint"] != endpoint or any(f["size"] != 1 for f in t.schema.layout):
        raise ValueError("Check endpoint and byte types before publishing.")
    items = []
    for variant in c["variants"]:
        proposal = t.propose(values=variant["args"])
        if proposal["status"] != "PROPOSE" or proposal["args"] != variant["args"]:
            raise ValueError("Proposal does not match public variant.")
        items.append(dict(city=variant["args"]["miasto"], label=proposal["label"], url=proposal["url"],
                          expect=variant.get("expect", {})))
    fixture = folder / "przyklad.json"
    result = t.execute(values=c["variants"][0]["args"], fixture=fixture)
    fields = [dict(c["fields"][f["name"]], shape=f["shape"]) for f in t.schema.layout]
    return dict(items=items, request=module(t.router.models[0]), response=module(t.models[0]),
                fields=fields, freshness=c["freshness"], expect=c["expect"], timeline=c.get("timeline"),
                limit=c["max_bytes"], timeout=c["timeout"], fixture=decode(fixture.read_bytes()),
                example=result["output_bytes"])


def digest(s):
    return b64encode(sha256(s.encode()).digest()).decode()


def build():
    apps = [demo(HERE, "https://api.open-meteo.com/v1/forecast"),
            demo(HERE / "api2", "https://www.timeapi.io/api/Time/current/zone")]
    data = json.dumps(apps, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    script = (HERE / "decode.js").read_text("utf8") + "\n" + (HERE / "app.js").read_text("utf8").replace("__APPS__", data)
    style = (HERE / "style.css").read_text("utf8")
    page = (HERE / "page.html").read_text("utf8")
    return (page.replace("__JS_HASH__", digest(script)).replace("__CSS_HASH__", digest(style))
            .replace("__CSS__", style).replace("__JS__", script)).encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    file = cli.parse_args().output
    if file.suffix.lower() != ".html" or file.resolve() == HERE / "page.html":
        cli.error("Wybierz nazwę pliku HTML inną niż szablon.")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(build())
