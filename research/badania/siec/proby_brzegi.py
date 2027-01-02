"""Rozmiary na granicy i limity: oba silniki mają liczyć to samo albo oba odmówić. Uruchom: python proby_brzegi.py"""
import sys,time,tempfile; import siec,numpy as np,onnxruntime as ort
from pathlib import Path
from safetensors.numpy import save_file
zle=0
def oba(prog,wagi,*dane):
    global zle
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as f:
        f=Path(f); save_file({k:np.array(v,np.float32) for k,v in wagi.items()},f/"w.safetensors"); (f/"p.aim").write_text(prog,encoding="utf8")
        t=time.time()
        try: p=siec.Program(f/"p.aim")
        except siec.Blad as e: print(f"check odmawia ({time.time()-t:.1f}s):",str(e)[:120]); return
        (f/"p.onnx").write_bytes(p.onnx().SerializeToString()); o=ort.SessionOptions(); o.log_severity_level=4; s=ort.InferenceSession(str(f/"p.onnx"),o)
        for d in dane:
            r=[]
            for g in (lambda:p.licz(*d),lambda:s.run(None,{i.name:np.array(x,np.int64 if "int64" in i.type else np.float32) for i,x in zip(s.get_inputs(),d)})[0]):
                try: r.append(np.round(g(),4).tolist())
                except siec.Blad as e: r.append("odmowa")
                except Exception as e: r.append("odmowa" if type(e).__module__.startswith("onnxruntime") else "WYJĄTEK "+repr(e)[:90])
            ok=r[0]==r[1] and "WYJ" not in str(r); zle+=not ok; print("dobrze" if ok else "ŹLE   ",[np.shape(x) for x in d],str(r[0])[:50],"|",str(r[1])[:50])
W="record W { a: [f32; %s] }\nmodel w: W from \"w.safetensors\"\n"
j=lambda n:np.ones((n,2))*np.arange(1,n+1)[:,None]
print("x[N-3]"); oba("net f(x: [f32; N, 2]) -> [f32; 2] { return x[N - 3] }",{},[j(2)],[j(3)],[j(5)])
print("x[N-3:N]"); oba("net f(x: [f32; N, 2]) -> [f32; 3, 2] { return x[N - 3:N] }",{},[j(2)],[j(3)],[j(5)])
print("x[0:4]+w"); oba(W%"4, 2"+"net f(x: [f32; N, 2]) -> [f32; 4, 2] { return x[0:4] + w.a }",{"a":j(4)},[j(1)],[j(4)],[j(6)])
print("x+w[0:N]"); oba(W%"1, 2"+"net f(x: [f32; N, 2]) -> [f32; N, 2] { return x + w.a[0:N] }",{"a":j(1)},[j(3)],[j(1)])
print("w[t]"); oba(W%"3, 2"+"net f(t: [token; N]) -> [f32; N, 2] { return w.a[t] }",{"a":j(3)},[[0,2]],[[-1]],[[3]],[[0,-3]])
print("x+y"); oba("net f(x: [f32; N, 2], y: [f32; N, 2]) -> [f32; N, 2] { return x + y }",{},[j(3),j(1)],[j(1),j(3)],[j(3),j(3)])
print("2*N"); oba("net f(x: [f32; N, 2], y: [f32; 2 * N, 2]) -> [f32; 2 * N, 2] { return y * mean(x[0]) }",{},[j(3),j(5)],[j(3),j(6)])
print("pusty wycinek"); oba("net f(x: [f32; N, 2]) -> [f32; N - 1, 1] { return mean(x[1:N]) }",{},[j(1)],[j(3)])
print("limity")
oba("net f(x: [f32; 2]) -> [f32; 2] { return "+"x + "*600+"x }",{},[[1,2]]); oba("net f(x: [f32; 2]) -> [f32; 2] { return "+"x + "*150+"x }",{},[[1,2]])
oba("net f(x: [f32; 2]) -> [f32; 2] { "+"".join(f"for {c} in 0..256 {{ " for c in "abcd")+"let q = 1 "+"} "*4+"return x }",{},[[1,2]])
oba("const A = 9999\n"+"".join(f"const {b} = {a} * {a}\n" for a,b in zip("ABCDEFGH","BCDEFGHI"))+"net f(x: [f32; 2]) -> [f32; 2] { return x * I }",{},[[1,2]])
oba("net f(x: [f32; 2]) -> [f32; 2] { return x * "+"9"*400+" }",{},[[1,2]]); oba("".join(f"const K{i} = K{i+1}\n" for i in range(600))+"const K600 = 1\nnet f(x: [f32; 2]) -> [f32; 2] { return x * K0 }",{},[[1,2]])
oba("net f(x: [f32; 2]) -> [f32; 2] { return x * 1E3 }",{},[[1,2]]); oba("net f(x: [f32; N, 2]) -> [f32; N, 2] { return x / N }",{},[j(2)])
print("wycinki w bloku test")
for q,oczek in (("[2:3] near [] within 0","nie porównuje"),("[1:3] near [2] within 0","którego nie ma"),("[0:0] near [] within 0","pusty"),("[5] near [1] within 0","którego nie ma"),
                ("[0:2] near [1, 2] within 0",True),("[0:2] near [1, 9] within 0",False)):
    with tempfile.TemporaryDirectory() as f:
        (Path(f)/"p.aim").write_text('net f(x: [f32; N]) -> [f32; N] { return x }\ntest "z" { assert f([1, 2])'+q+" }\n",encoding="utf8")
        try: p=siec.Program(Path(f)/"p.aim"); w=[all(x[2] for x in p.testy(l)) for l in (p.licz,p.sesja())]; ok=w==[oczek,oczek]
        except siec.Blad as e: w=str(e); ok=isinstance(oczek,str) and oczek in w
    zle+=not ok; print("dobrze" if ok else "ŹLE   ",q,"|",w)
print("źle:",zle)
