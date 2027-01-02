"""Warunek powrotu do oryginału dla podziału: splot w ONNX, klasyfikator całkowity. Granica liczona osobno dla każdego obrazu."""
import numpy as np, onnx, onnxruntime as ort, time
from pathlib import Path
A=str(Path(__file__).resolve().parents[1])+"/"
m=onnx.load(A+"claude-onnx-kod/przyklady-aim/cyfry-splot.onnx"); w={t.name:onnx.numpy_helper.to_array(t).astype(np.float64) for t in m.graph.initializer}
V,B=w["W"],w["b"]; o=ort.SessionOptions(); o.intra_op_num_threads=1
cel=ort.InferenceSession(m.SerializeToString(),o); rdz=ort.InferenceSession(A+"codex-hybryda/splot/rdzen.onnx",o)
m2=onnx.ModelProto(); m2.CopyFrom(m); m2.graph.output.append(onnx.helper.make_tensor_value_info("p",1,None)); pel=ort.InferenceSession(m2.SerializeToString(),o)
licz=lambda s,x: np.vstack([s.run(None,{"x":r[None].astype(np.float32)})[0] for r in x])
def decyzja(f,sk):
    x=np.rint(f*sk); Wq=np.rint(V*1024); bq=np.rint(B*sk*1024)
    s=(x@Wq.T+bq); l=s.argmax(1); g=s/(sk*1024)
    dV=V-Wq/1024; db=B-bq/(sk*1024)
    e=(x/sk)@dV.T+db                                      # dokładny wpływ zaokrąglenia wag dla tego obrazu
    pol=np.abs(V[:,None]-V[None]).sum(-1)/(2*sk)           # zaokrąglenie cech: najwyżej pół jednostki każda
    n=2*54+1; u=2.0**-24; fp=n*u/(1-n*u)*(f@np.abs(V).T+np.abs(B))+n*2.0**-126   # błąd mnożeń i sum w FP32
    i=np.arange(len(f)); zapas=g[i,l][:,None]-g - (e-e[i,l][:,None]) - pol[l] - (fp+fp[i,l][:,None]) - 1e-9
    zapas[i,l]=1; return l,(zapas>0).all(1)
d=np.loadtxt(A+"digits/test.csv",skiprows=1,delimiter=",")[:,:64]; r=np.random.default_rng(20261228)
proby={"cyfry":d,"szum":r.integers(0,17,(16384,64),dtype="u1").astype(float),"narozniki":r.choice([0.,16.],(3000,64))}
# obrazy celowo przy granicy: połączenia dwóch cyfr z przeszukaniem najmniejszej przewagi
i,j=r.integers(0,len(d),(2,3000)); best=None
for a in np.linspace(.2,.8,13):
    x=np.rint(d[i]*a+d[j]*(1-a)); q=np.sort(licz(cel,x),1); z=q[:,-1]-q[:,-2]
    if best is None: best,bz=x,z
    else: k=z<bz; best[k]=x[k]; bz[k]=z[k]
proby["przy granicy"]=best
for n,x in proby.items():
    y=licz(cel,x); f=licz(rdz,x); f2=np.vstack([pel.run(["p"],{"x":q[None].astype(np.float32)})[0] for q in x[:2000]])
    c=y.argmax(1)
    for sk in (16,4096):
        l,ok=decyzja(f.astype(np.float64),sk); print(f"{n:13} u{8 if sk==16 else 16}: {len(x)} obrazów, różne klasy {(l!=c).sum()}, do oryginału {(~ok).sum()} ({100*(~ok).mean():.2f}%), złych po powrocie {((l!=c)&ok).sum()}",end="; ")
    print("cechy bit w bit:",np.array_equal(f[:2000],f2))
