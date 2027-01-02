import base64, importlib.util, json, sys
from pathlib import Path
H=Path(__file__).parent; ACT=H.parent/"act"; sys.path.insert(0,str(ACT))
def _load_act(name):
    mod=sys.modules.get(name)
    if mod is not None:
        return mod
    path=ACT/f"{name}.py"
    if not path.is_file():
        raise ModuleNotFoundError(f"No module named {name!r} in {ACT}", name=name, path=str(path))
    spec=importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod
aim_wasm=_load_act("aim_wasm")
_ext=_load_act("aim_extensions"); Artifact, compile_pair=_ext.Artifact, _ext.compile_pair
FrameProgram=_load_act("frame_io").FrameProgram
raw=compile_pair((H/"narzedzia2.aim").read_text("utf-8"),H)
for x,d in zip(("safetensors","onnx"),raw):(H/f"narzedzia2.{x}").write_bytes(d)
a=Artifact(raw[0],".safetensors"); p=FrameProgram(raw[0],".safetensors"); m,spec=aim_wasm.compile_plan(p.plan,p.networks)
(H/"plan2.json").write_text(json.dumps(dict(modul=base64.b64encode(m).decode(),dzialania=a.spec["actions"],slowniki=json.loads((H/"slowniki.json").read_text("utf-8")),pola=a.spec["fields"],**spec),ensure_ascii=False),"utf-8")
print("moduł",len(m),"SafeTensors",len(raw[0]),"działań",len(p.plan.ops),json.dumps(a.spec["actions"],ensure_ascii=False))
