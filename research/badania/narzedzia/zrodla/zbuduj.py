"""Kompiluje narzedzia.aim do SafeTensors i WebAssembly. Moduł i plan trafiają do jednego JSON."""
import base64, json, sys
from pathlib import Path
H = Path(__file__).parent; sys.path.insert(0, str(H.parents[2]))    # katalog AIM 13.0 lub nowszy
import aim_lang.tools.page as aim_pack
import aim_lang.tools.wasm as aim_wasm
from aim_lang.records.extensions import compile_pair
from aim_lang.frames.program import metadata
raw = compile_pair((H / "narzedzia.aim").read_text("utf-8"), H)
for x, d in zip(("safetensors", "onnx"), raw): (H / f"narzedzia.{x}").write_bytes(d)
p = aim_pack.load(H / "narzedzia.safetensors"); p = p[0] if isinstance(p, tuple) else p
from aim_lang.frames.program import FrameProgram
p = FrameProgram(raw[0], ".safetensors"); m, spec = aim_wasm.compile_plan(p.plan, p.networks)
layout = json.loads(metadata(raw[0], ".safetensors")["aim.layout"])
(H / "plan.json").write_text(json.dumps(dict(modul=base64.b64encode(m).decode(), slowniki=json.loads((H / "slowniki.json").read_text("utf-8")), pola=layout, **spec), ensure_ascii=False), "utf-8")
print("moduł", len(m), "B, SafeTensors", len(raw[0]), "B, działań", len(p.plan.ops), "wejście", spec["input"])
