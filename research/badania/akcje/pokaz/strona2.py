"""Składa stronę i porównuje WebAssembly z SafeTensors oraz ONNX na wszystkich zdaniach."""
import importlib.util, json, subprocess, sys, base64
from pathlib import Path
H = Path(__file__).parent; ACT = H.parent / "act"; sys.path[:0] = [str(ACT)]
import numpy as np
def _load_act(name):
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    path = ACT / f"{name}.py"
    if not path.is_file():
        raise ModuleNotFoundError(f"No module named {name!r} in {ACT}", name=name, path=str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod
Artifact = _load_act("aim_extensions").Artifact
JS = """const fs=require('fs'),{czytaj}=require('./czytnik.js'),SILNIK=require('./silnik2.js'),P=JSON.parse(fs.readFileSync('plan2.json','utf8'));
const e=new WebAssembly.Instance(new WebAssembly.Module(Buffer.from(P.modul,'base64')),{}).exports,S=SILNIK(e,P),M=new Uint8Array(e.memory.buffer);
const Z=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(Z.map(t=>{const o=Buffer.from(typeof t==='string'?S.uruchom(S.pola(czytaj(t))):S.uruchom(t)).toString('base64');return [Buffer.from(M.slice(0,P.input)).toString('base64'),o]})));"""
Z = [z["text"] for f in ("nauka", "wzory", "sprawdzian-zwykly", "sprawdzian-pulapki") for z in json.loads((H / f"zdania/{f}.json").read_text("utf-8"))]
kroki = [dict(step=1, tool=t, outcome=o, amount=a, count=o + 7, day=d, month=m, weekday=w, year=2027) for t in range(5) for o in range(5) for a, d, m, w in ((1, 1, 1, 0), (180, 31, 12, 6), (90, 9, 10, 3))]
R = json.loads(subprocess.run(["node", "-e", JS], input=json.dumps(Z + kroki), cwd=H, capture_output=True, text=True, encoding="utf-8", check=True).stdout)
X = np.stack([np.frombuffer(base64.b64decode(b), np.uint8) for b, _ in R])
for x in ("safetensors", "onnx"):
    out, n, st = Artifact((H / f"narzedzia2.{x}").read_bytes(), "." + x).run(X)
    zle = sum(bool(s) or base64.b64encode(o[:k].tobytes()).decode() != t for o, k, s, (_, t) in zip(out, n, st, R)); print(x, len(R), "wejść, różnic", zle); assert not zle
P = json.loads((H / "plan2.json").read_text("utf-8")); s = 2166136261
for b in base64.b64decode(P["modul"]): s = (s ^ b) * 16777619 & 0xffffffff
for b in json.dumps([P["slowniki"], P["pola"], P["dzialania"]], ensure_ascii=False, separators=(",", ":")).encode(): s = (s ^ b) * 16777619 & 0xffffffff
P.update(suma=s, proby=[[Z[i], R[i][1]] for i in range(0, 360, 6)])
t = (H / "szablon2.html").read_text("utf-8")
for k, v in (("__CZYTNIK__", (H / "czytnik.js").read_text("utf-8")), ("__SILNIK__", (H / "silnik2.js").read_text("utf-8")), ("__BRAMA__", (H.parent / "act/site/actions.mjs").read_text("utf-8").replace("export ", "")), ("__DANE__", json.dumps(P, ensure_ascii=False).replace("<", "\\u003c"))):
    assert t.count(k) == 1; t = t.replace(k, v)
O = Path(sys.argv[1]); O.mkdir(exist_ok=True); (O / "narzedzia.html").write_text(t, "utf-8", newline="\n"); print("strona", len(t.encode()), "B")
