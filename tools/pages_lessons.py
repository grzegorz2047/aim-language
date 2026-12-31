"""Compile the fixed public lesson models to small, import-free Wasm modules."""
from base64 import b64encode
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from aim_lang.records.extensions import compile_pair
from aim_lang.learn.generations_model import STEP, TRIAL, VERIFIER
from aim_lang.tools.wasm import compile_plan
from aim_lang.frames.program import FrameProgram
from demos.shadow import export_shadow, shadow

HERE=ROOT/"examples/use13"


def build():
    output={}
    examples=json.loads((HERE/"catalog.json").read_text("utf8"))
    programs={Path(key).stem:(ROOT/"examples"/key).read_text("utf8") for key in examples}
    programs.update(step=STEP, time=TRIAL, verifier=VERIFIER)
    programs["deadline"]=export_shadow.assemble(*shadow.forecasts(), shadow.special)[0]
    for name,src in programs.items():
        raw, graph=compile_pair(src,HERE)
        model=FrameProgram(raw,".safetensors")
        wasm,spec=compile_plan(model.plan,model.networks)
        entry=dict(spec, code=b64encode(wasm).decode(), source=src)
        if name in ("time","step","verifier","deadline"):
            entry.update(safe=b64encode(raw).decode(),onnx=b64encode(graph).decode())
        output[name]=entry
    path=ROOT/"dist/pages-catalog/lessons.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(output,separators=(",",":"),ensure_ascii=False),"utf8",newline="\n")


if __name__=="__main__":
    build()
