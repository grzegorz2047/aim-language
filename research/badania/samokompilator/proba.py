import sys,time,pathlib,json,random,subprocess
sys.path.insert(0,"."); import numpy as np, onnxruntime as ort
from safetensors.numpy import load,load_file; from aim_lang.core.runtime import infer; import aim
D=pathlib.Path(sys.argv[1]); part=sys.argv[2]
o=ort.SessionOptions(); o.intra_op_num_threads=1
S=ort.InferenceSession(str(D/"kompilator.onnx"),o,providers=["CPUExecutionProvider"])
def comp(src):
    r=dict(zip([x.name for x in S.get_outputs()],S.run(None,{"input":np.frombuffer(src.encode()+b"\x80",np.uint8)}))); return r["output"].tobytes(),int(r.get("status",0))
def official(src,name):
    d=D/f"wz-{part}"; d.mkdir(exist_ok=True); f=d/f"{name}.aim"; f.write_text(src,encoding="utf8",newline="\n"); aim.build(f); return f.with_suffix(".safetensors").read_bytes()
def one(src,name,run=True):
    t=time.time(); out,st=comp(src); t=time.time()-t; ref=official(src,name); a,b=load(out),load(ref)
    same=a.keys()==b.keys() and all(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and (a[k]==b[k]).all() for k in a)
    print(f"{name}: status {st}, {len(out)} B, {t:.1f} s, wagi równe {same}, plik identyczny {out==ref}, wynik {infer(a)!r}",flush=True); return out
import io,contextlib
if part=="a":
    out=one('print "hello world"\n',"hello"); (D/"hello-z-wag.safetensors").write_bytes(out)
    one('print "Cena: "\nprint "12 zl\\n"\nprint "\\"ok\\" \\\\"',"kilka")
elif part=="b": one('print "Ten program powstal bez Pythona. Skompilowala go siec. OK!!!!!"',"dlugi")
elif part=="c":
    one("","pusty") 
    for s in ('print hello','pront "a"','print "a','print "'+"x"*64+'"','print "ż"'): print(repr(s[:20]),"->",comp(s))
else:
    r=random.Random(int(part)); t=time.time(); k=ok=ident=0
    while time.time()-t<40:
        s="".join(chr(r.randrange(32,127)) for _ in range(r.randrange(0,30))); src="".join("print "+json.dumps(x)+"\n" for x in (s[:7],s[7:])); out,st=comp(src)
        a=load(out); b=load(official(src,"los")); k+=1; ok+=all((a[q]==b[q]).all() and a[q].dtype==b[q].dtype for q in b) and infer(a)==s.encode()
    print("losowe programy:",k,"zgodne:",ok)
