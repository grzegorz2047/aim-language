import base64, json, sys
from pathlib import Path
H=Path(__file__).parent; sys.path.insert(0,str(H.parent/"act"))
import aim_lang.tools.wasm as aim_wasm
from aim_lang.records.extensions import Artifact, compile_pair
from aim_lang.frames.program import FrameProgram
raw=compile_pair((H/"narzedzia2.aim").read_text("utf-8"),H)
for x,d in zip(("safetensors","onnx"),raw):(H/f"narzedzia2.{x}").write_bytes(d)
a=Artifact(raw[0],".safetensors"); p=FrameProgram(raw[0],".safetensors"); m,spec=aim_wasm.compile_plan(p.plan,p.networks)
(H/"plan2.json").write_text(json.dumps(dict(modul=base64.b64encode(m).decode(),dzialania=a.spec["actions"],slowniki=json.loads((H/"slowniki.json").read_text("utf-8")),pola=a.spec["fields"],**spec),ensure_ascii=False),"utf-8")
print("moduł",len(m),"SafeTensors",len(raw[0]),"działań",len(p.plan.ops),json.dumps(a.spec["actions"],ensure_ascii=False))
