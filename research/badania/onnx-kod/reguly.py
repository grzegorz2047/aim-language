"""Próba: mała sieć → czytelne reguły AIM. Drzewo uczy się wyłącznie z odpowiedzi sieci. python reguly.py REPO"""
import sys,time; R=sys.argv[1]; sys.path.insert(0,R); import numpy as np,onnx; from onnx import numpy_helper as h; from aim_lang.assistant.binding import models
w0,b0,w1,b1=[h.to_array(t) for t in onnx.load(R+"/examples/models/color.onnx").graph.initializer]
def siec(X): return (np.maximum(X.astype(np.float32)@w0.T+b0,0)@w1.T+b1).argmax(1)
NAZ=["czarny","biały","czerwony","zielony","niebieski","żółty"]
def cechy(X,bogate):
    X=X.astype(np.int32); r,g,b=X.T; C=[r,g,b]; N=["p.r","p.g","p.b"]
    if bogate: C+=[r+g+b,r-g,r-b,g-b]; N+=["p.r + p.g + p.b","p.r - p.g","p.r - p.b","p.g - p.b"]
    return np.stack(C,1),N
def drzewo(F,y,lisci):                                      # najlepszy podział najpierw, kryterium Giniego
    def podz(ix):
        t=y[ix]; n=len(ix); c=np.bincount(t,minlength=6); g0=n-(c**2).sum()/n; naj=(0,)
        if g0==0: return naj
        for j in range(F.shape[1]):
            v=F[ix,j]; o=np.argsort(v,kind="stable"); vs=v[o]; L=np.cumsum(np.eye(6,dtype=np.int32)[t[o]],0)[:-1]; k=np.arange(1,n); P=c-L; q=n-((L**2).sum(1)/k+(P**2).sum(1)/(n-k)); q[vs[1:]==vs[:-1]]=1e18; i=q.argmin()
            if g0-q[i]>naj[0]: naj=(g0-q[i],j,int(vs[i]))
        return naj
    kor=dict(ix=np.arange(len(y))); kor["p"]=podz(kor["ix"]); lis=[kor]
    while len(lis)<lisci:
        m=max(lis,key=lambda z:z["p"][0])
        if m["p"][0]<=0: break
        _,j,t=m["p"]; a=F[m["ix"],j]<=t; m.update(j=j,t=t,l=dict(ix=m["ix"][a]),r=dict(ix=m["ix"][~a])); lis=[z for z in lis if z is not m]+[m["l"],m["r"]]
        for z in(m["l"],m["r"]): z["p"]=podz(z["ix"])
    return kor
def kod(kor,y,N):
    def g(z,w):
        s="    "*w
        if "j" not in z: k=int(np.bincount(y[z["ix"]],minlength=6).argmax()); return f"{s}emit {k}  # {NAZ[k]}\n"
        n=N[z["j"]]; t=z["t"]
        if " - " in n: a,b=n.split(" - "); war=f"{a} <= {b} + {t}" if t>=0 else f"{a} + {-t} <= {b}"
        else: war=f"{n} <= {t}"
        return f"{s}if {war} {{\n{g(z['l'],w+1)}{s}}} else {{\n{g(z['r'],w+1)}{s}}}\n"
    return "record Kolor { r: u8, g: u8, b: u8 }\n\nframe p: Kolor output 1 {\n"+g(kor,1)+"}\n"
ucz=np.random.default_rng(1).integers(0,256,(60000,3)); tst=np.random.default_rng(99).integers(0,256,(200000,3)); y,yt=siec(ucz),siec(tst); print("rozkład klas sieci",np.bincount(yt,minlength=6)/len(yt))
for bog in (False,True):
    F,N=cechy(ucz,bog)
    for l in (6,8,12,24,60,200):
        src=kod(drzewo(F,y,l),y,N); m=models(src); X=tst.astype(np.uint8); o=[np.concatenate([q.run(X[i:i+8192])[0][:,0] for i in range(0,len(X),8192)]) for q in m]; assert (o[0]==o[1]).all()
        print("z różnicami kanałów" if bog else "tylko r, g, b",f"reguł {l}: zgodność programu AIM z siecią {100*(o[0]==yt).mean():.2f}%",flush=True)
        if l==8 and bog: ladny=src
        if bog: open(f"reguly{l}.aim","w",encoding="utf8").write(src)
print(ladny)
