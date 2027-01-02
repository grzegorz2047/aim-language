"""Czy mechanizmy da się wstrzyknąć samą zmianą kodu AIM? Mała sieć o losowych wagach, FP64, porównanie z NumPy."""
import sys,hashlib,difflib,numpy as np
sys.path.insert(0,sys.argv[1])
from safetensors.numpy import save
import onnxruntime as ort
from aim_lang.net.build import build_net
from aim_lang.net.syntax import parse_net
T,W,H,D,N,V,L=6,16,2,8,24,20,4
rng=np.random.default_rng(3);half=D//2;swap=np.zeros((D,D));i=np.arange(half);swap[i+half,i]=-1;swap[i,i+half]=1
ang=np.arange(T)[:,None]*1e4**(-np.arange(0,D,2)/D);cos,sin=(np.concatenate([f(ang)]*2,1) for f in(np.cos,np.sin))
w={"eps":np.array([1e-5]),"kosinus":cos,"sinus":sin,"zamiana":swap,"maska":np.where(np.tri(T,dtype=bool),0,-1e30),"skala":np.array([D**.5]),"norma":rng.normal(1,.1,W),"slowa":rng.normal(0,1,(W,V)),"kierunek":rng.normal(0,.5,W)}
for l in range(L):
    w|={f"n1_{l}":rng.normal(1,.1,W),f"n2_{l}":rng.normal(1,.1,W),f"G{l}":rng.normal(0,.3,(W,N)),f"U{l}":rng.normal(0,.3,(W,N)),f"Z{l}":rng.normal(0,.3,(N,W))}
    for h in range(H):w|={f"{k}{l}_{h}":rng.normal(0,.3,(W,D)) for k in"QKV"}|{f"O{l}_{h}":rng.normal(0,.3,(D,W))}
A=lambda *s:"[f64; "+", ".join(map(str,s))+"]"
FN=f"""fn normalizuj(x: {A(T,W)}, waga: {A(W)}, eps: {A(1)}) -> {A(T,W)} {{
    let k = x * x
    let s = reducemean(k, axes=[1], keepdims=1)
    let d = s + eps
    let p = sqrt(d)
    let r = x / p
    let y = r * waga
    return y
}}
fn obroc(x: {A(T,D)}, c: {A(T,D)}, s: {A(T,D)}, z: {A(D,D)}) -> {A(T,D)} {{
    let a = x * c
    let b = x @ z
    let e = b * s
    let y = a + e
    return y
}}
fn glowica(x: {A(T,W)}, Q: {A(W,D)}, K: {A(W,D)}, V: {A(W,D)}, O: {A(D,W)}, c: {A(T,D)}, s: {A(T,D)}, z: {A(D,D)}, skala: {A(1)}, maska: {A(T,T)}) -> {A(T,W)} {{
    let q0 = x @ Q
    let k0 = x @ K
    let q = obroc(q0, c, s, z)
    let k = obroc(k0, c, s, z)
    let kt = transpose(k, perm=[1, 0])
    let i = q @ kt
    let o = i / skala
    let m = o + maska
    let a = softmax(m, axis=1)
    let v = x @ V
    let g = a @ v
    let y = g @ O
    return y
}}
fn mlp(x: {A(T,W)}, G: {A(W,N)}, U: {A(W,N)}, Z: {A(N,W)}) -> {A(T,W)} {{
    let b = x @ G
    let s = sigmoid(b)
    let r = b * s
    let u = x @ U
    let a = r * u
    let y = a @ Z
    return y
}}
"""
par=lambda l:[f"n1_{l}",f"Q{l}_0",f"K{l}_0",f"V{l}_0",f"O{l}_0",f"Q{l}_1",f"K{l}_1",f"V{l}_1",f"O{l}_1",f"n2_{l}",f"G{l}",f"U{l}",f"Z{l}"]
com=["eps","kosinus","sinus","zamiana","skala","maska"]
names=["n1","Q0","K0","V0","O0","Q1","K1","V1","O1","n2","G","U","Z"]
FN+=f"fn warstwa(x: {A(T,W)}, "+", ".join(f"{n}: {A(*w[p].shape)}" for n,p in zip(names,par(0)))+", "+", ".join(f"{n}: {A(*w[n].shape)}" for n in com)+f") -> {A(T,W)} {{\n    let a = normalizuj(x, n1, eps)\n"+"".join(f"    let h{h} = glowica(a, Q{h}, K{h}, V{h}, O{h}, kosinus, sinus, zamiana, skala, maska)\n" for h in range(H))+"    let u = h0 + h1\n    let s = x + u\n    let b = normalizuj(s, n2, eps)\n    let m = mlp(b, G, U, Z)\n    let y = s + m\n    return y\n}\n"
call=lambda y,x,l:f"    let {y} = warstwa({x}, {', '.join(par(l)+com)})\n"
def prog(body,out="logity",shape=(T,V),extra=""):
    names_=sorted({n for n in w if n in body or n in com});used={n:w[n] for n in w if __import__('re').search(rf"\b{n}\b",body)};data=save({k:np.ascontiguousarray(v) for k,v in used.items()})
    src="opset 17 ir 8\n\n"+f'weights "s.safetensors" sha256 "{hashlib.sha256(data).hexdigest()}"\n'+"".join(f"weight {k}: {A(*v.shape)}\n" for k,v in used.items())+"\n"+FN+extra+f"net siec(stan: {A(T,W)}) -> {A(*shape)} {{\n{body}    return {out}\n}}\n";return src,data
def run(p,x):
    src,data=p;net=parse_net(src);m=build_net(net,{"s.safetensors":data});o=ort.SessionOptions();o.intra_op_num_threads=1;o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(m.SerializeToString(),o,providers=["CPUExecutionProvider"]).run(None,{net.input.name:x})[0],len(m.graph.node)
END="    let k = normalizuj({0}, norma, eps)\n    let logity = k @ slowa\n"
nrm=lambda x,g:x/np.sqrt((x*x).mean(1,keepdims=True)+1e-5)*g
def lay(x,l,rule=None):
    a=nrm(x,w[f"n1_{l}"]);u=0
    for h in range(H):
        r=lambda v:v*cos+v@swap*sin;s=r(a@w[f"Q{l}_{h}"])@r(a@w[f"K{l}_{h}"]).T/D**.5+w["maska"];p=np.exp(s-s.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        if rule==(l,h):p=np.eye(T,k=-1);p[0,0]=1
        u=u+p@(a@w[f"V{l}_{h}"])@w[f"O{l}_{h}"]
    s=x+u;b=nrm(s,w[f"n2_{l}"]);g=b@w[f"G{l}"];return s+(g/(1+np.exp(-g))*(b@w[f"U{l}"]))@w[f"Z{l}"]
fin=lambda x:nrm(x,w["norma"])@w["slowa"]
x0=rng.normal(0,1,(T,W));base="".join(call(f"x{l+1}",f"x{l}" if l else "stan",l) for l in range(L))+END.format("x4");B=prog(base)
def ref(f):return fin(f)
s=[x0]
for l in range(L):s.append(lay(s[-1],l))
def rep(old,new):assert base.count(old)==1;return base.replace(old,new)
w["alfa"]=np.array([.25]);w["poprzednie"]=np.eye(T,k=-1);w["poprzednie"][0,0]=1
c2=call("x2","x1",1);c3=call("x3","x2",2)
def twice(a):
    x=s[1]
    x=lay(lay(x,1),2);F=lay(lay(x,1),2);x=x+a*(F-x);return fin(lay(x,3))
loop=rep(c3,call("p1","x2",2)+call("p2","p1",1)+call("x3","p2",2))
damp=rep(c3,call("p1","x2",2)+call("p2","p1",1)+call("p3","p2",2)+"    let zmiana = p3 - p1\n    let czesc = zmiana * alfa\n    let x3 = p1 + czesc\n")
steer=rep(c3,"    let y2 = x2 + kierunek\n"+call("x3","y2",2))
head=FN[FN.index("fn glowica"):FN.index("fn mlp")]
rule=f"fn glowica_regula(x: {A(T,W)}, V: {A(W,D)}, O: {A(D,W)}, wzor: {A(T,T)}) -> {A(T,W)} {{\n    let v = x @ V\n    let g = wzor @ v\n    let y = g @ O\n    return y\n}}\n"
i=FN.index("fn warstwa");lr=FN[i:].replace("fn warstwa(","fn warstwa_z_regula(").replace("Q1: [f64; 16, 8], K1: [f64; 16, 8], ","").replace("maska: [f64; 6, 6])","maska: [f64; 6, 6], wzor: [f64; 6, 6])").replace("glowica(a, Q1, K1, V1, O1, kosinus, sinus, zamiana, skala, maska)","glowica_regula(a, V1, O1, wzor)")
ruleb=rep(c2,c2.replace("warstwa(","warstwa_z_regula(").replace("Q1_1, K1_1, ","").replace("maska)","maska, poprzednie)"))
gate="".join(call(f"x{l+1}",f"x{l}" if l else "stan",l) for l in range(2))
def show(name,body,want,**k):
    got,n=run(prog(body,**k),x0);d=[q for q in difflib.ndiff(B[0].splitlines(),prog(body,**k)[0].splitlines()) if q[0] in"+-" and "sha256" not in q]
    print(f"{name:34} dzialan {n:4}  linii + {sum(q[0]=='+' for q in d)}  - {sum(q[0]=='-' for q in d)}  max roznica {abs(got-want).max():.1e}  po FP32 innych {(got.astype('f4')!=want.astype('f4')).sum()}  zmiana wobec zwyklej {abs(got-fin(s[4])).max():.2f}")
show("zwykla siec",base,fin(s[4]));show("petla warstw 1-2, dwa razy",loop,twice(1));show("petla lagodna, alfa 0,25",damp,twice(.25))
w["alfa"]=np.array([0.]);show("petla lagodna, alfa 0",damp,fin(s[4]));show("sterowanie kierunkiem",steer,fin(lay(lay(s[2]+w["kierunek"],2),3)))
show("regula zamiast glowicy 1/1",ruleb,fin(lay(lay(lay(s[1],1,(1,1)),2),3)),extra=rule+lr)
# wyjscie: dwa programy. Pierwszy oddaje stan i w dodatkowej kolumnie sygnal wzglednej zmiany.
sig=gate+"    let z = x2 - x1\n    let zz = z * z\n    let a = reducemean(zz, axes=[1], keepdims=1)\n    let tt = x2 * x2\n    let b = reducemean(tt, axes=[1], keepdims=1)\n    let r = a / b\n    let razem = concat(x2, r, axis=1)\n"
p1,n1=run(prog(sig,"razem",(T,W+1)),x0);rest=call("x3","stan",2)+call("x4","x3",3)+END.format("x4");p2,n2=run(prog(rest),p1[:,:W])
print("dwa programy: stan+sygnal",p1.shape,"dzialan",n1,n2,"zgodnosc reszty z cala siecia",abs(p2-run(B,x0)[0]).max(),"sygnal zgodny",abs(p1[:,W]-((s[2]-s[1])**2).sum(1)/(s[2]**2).sum(1)).max())
