"""Składa jeden samodzielny plik Polka.html z lokalnych źródeł i bez pobierania danych."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"aim.py").is_file())
sys.path.insert(0,str(ROOT))

from aim_lang.records.source import compile_record
from aim_lang.tools.wasm import compile_plan
from aim_lang.frames.program import FrameProgram


def compile_all(name="spis"):
    safe,onnx=compile_record((HERE/f"{name}.aim").read_text("utf8"),HERE)
    program=FrameProgram(safe,".safetensors")
    wasm,meta=compile_plan(program.plan,program.networks)
    return safe,onnx,wasm,meta


def render(wasm,meta):
    template=(HERE/"page.html").read_text("utf8")
    script=(HERE/"stock.js").read_text("utf8")
    model={"binary":base64.b64encode(wasm).decode(),**meta}
    _,_,queue,layout=compile_all("kolejka")
    model["queue"]={"binary":base64.b64encode(queue).decode(),**layout}
    demo=[(HERE/p).read_text("utf8") for p in ("system.csv","liczenie.csv")]
    script=script.replace("__MODULE__",json.dumps(model)).replace("__SAMPLE__",json.dumps(demo).replace("<","\\u003c"))
    digest=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return template.replace("__HASH__",digest).replace("__SCRIPT__",script).encode()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,help="Zapisz tylko samodzielny HTML w podanym miejscu.")
    target=cli.parse_args().output
    safe,onnx,wasm,meta=compile_all()
    if target is None:
        target=HERE/"Polka.html"
        for name,compiled in (("spis",(safe,onnx,wasm)),("kolejka",compile_all("kolejka")[:3])):
            for ext,data in zip(("safetensors","onnx","wasm"),compiled):
                (HERE/f"{name}.{ext}").write_bytes(data)
    if target.suffix.lower()!=".html" or target.resolve()==(HERE/"page.html").resolve():
        cli.error("Podaj nazwę nowego pliku .html inną niż szablon.")
    html=render(wasm,meta)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(html)
    print(target,len(html),"B",meta)
