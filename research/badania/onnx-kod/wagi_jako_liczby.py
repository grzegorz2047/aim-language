"""Próba: mała sieć ONNX (Gemm/MatMul+Add i Relu) → zwykły program AIM record/frame z wagami jako liczby."""
import onnx,sys; from onnx import numpy_helper as h; import numpy as np
m=onnx.load(sys.argv[1]); I={t.name:h.to_array(t).astype(np.float64) for t in m.graph.initializer}
inny={n.op_type for n in m.graph.node}-{"Gemm","MatMul","Add","Relu"}
if inny: sys.exit("Nie umiem zapisać operacji: "+", ".join(sorted(inny)))
W=[]
for n in m.graph.node:
    a={x.name:onnx.helper.get_attribute_value(x) for x in n.attribute}
    if n.op_type=="Gemm": w=I[n.input[1]]; W.append([w if a.get("transB",0) else w.T, I[n.input[2]] if len(n.input)>2 else np.zeros(w.shape[0])]); print("Gemm",a,W[-1][0].shape,file=sys.stderr)
    elif n.op_type=="MatMul": w=I[n.input[1]].T; W.append([w,np.zeros(len(w))])
    elif n.op_type=="Add": W[-1][1]=I[n.input[1]]
K=int(sys.argv[2]) if len(sys.argv)>2 else 16                       # wagi jako liczby całkowite w skali 2**K
z=lambda x:(f"({int(x)})" if x>=0 else f"(0 - {-int(x)})")
N=W[0][0].shape[1]; o=["# Sieć przepisana z ONNX. Wagi razy 2^%d, zaokrąglone."%K,"record Dane {",",\n".join(f"    x{i}: u8" for i in range(N)),"}","","frame p: Dane output 1 {"]; p=[f"p.x{i}" for i in range(N)]
for k,(w,b) in enumerate(W):
    q=[]
    for i,r in enumerate(w):
        t=[(x,round(c*2**K)) for x,c in zip(p,r)]+[(None,round(b[i]*2**(K*(k+1))))]; g=lambda zn:" + ".join((f"{x} * {abs(c)}" if x else str(abs(c))) for x,c in t if c*zn>0) or "0"; e=f"({g(1)}) - ({g(-1)})"; n=f"w{k}n{i}"; q.append(n); o.append(f"    let {n} = "+(f"max(0, {e})" if k<len(W)-1 else e))
    p=q
o.append("    let naj = "+__import__("functools").reduce(lambda a,b:f"max({a}, {b})",p))
o.append("    "+" else ".join([f"if {x} >= naj {{ emit {i} }}" for i,x in enumerate(p[:-1])]+[f"{{ emit {len(p)-1} }}"])); o.append("}"); print("\n".join(o))
