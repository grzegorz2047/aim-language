"""Próba: ONNX → czytelny kod układu sieci (wagi osobno, powtórzenia jako funkcje) i z powrotem.
python struktura.py MODEL WYJŚCIE   → WYJŚCIE.txt, WYJŚCIE.npz, WYJŚCIE.onnx (odbudowany wyłącznie z .txt i .npz)"""
import onnx,sys,ast,re,collections,hashlib,numpy as np
from onnx import numpy_helper as nh,helper as oh
DT={1:"f32",7:"i64",6:"i32",9:"bool",10:"f16",11:"f64",2:"u8"}; TD={v:k for k,v in DT.items()}; NP=dict(f32=np.float32,i64=np.int64,i32=np.int32,bool=np.bool_,f16=np.float16,f64=np.float64,u8=np.uint8); ND={np.dtype(v):k for k,v in NP.items()}
def lit(a): return f"{ND[a.dtype]}({a.tolist()!r})"                                 # tolist+repr są dokładne dla f32
def ident(s): s=re.sub(r"\W+","_",s).strip("_"); return s if s and not s[0].isdigit() else "v"+s
class Lit(str): pass
class W(str): pass
class St:                                                                          # jedna linia: wyjścia, operacja, atrybuty, wejścia
    def __init__(s,out,op,attr,inp): s.out,s.op,s.attr,s.inp=out,op,attr,inp
def attr(a):
    v=oh.get_attribute_value(a)
    if a.type==4: return lit(nh.to_array(v))
    if a.type in(5,10): raise SystemExit("Podgrafy nie są obsługiwane w próbie.")
    if a.type==3: return repr(v.decode())
    if a.type==8: return repr([x.decode() for x in v])
    if a.type==1: return repr(float(v))
    if a.type==6: return repr([float(x) for x in v])
    return repr(int(v)) if a.type==2 else repr([int(x) for x in v])
def do_kodu(m):
    g=m.graph; wagi={}; mapa={"":None}; uz=set()
    def nowa(n):
        k=ident(n); b=k; i=2
        while k in uz: k=f"{b}_{i}"; i+=1
        uz.add(k); return k
    we=[]
    def stala(n,a):
        if a.size<=8: mapa[n]=Lit(lit(a))
        else: k=nowa(n); wagi[k]=a; mapa[n]=W(k)
    for t in g.initializer: stala(t.name,nh.to_array(t))
    for v in g.input:
        if v.name not in mapa: mapa[v.name]=nowa(v.name); we.append(v)
    st=[]; wyj={v.name for v in g.output}; ile=0
    for n in g.node:
        assert n.domain in("","ai.onnx"),n.domain
        if n.op_type=="Constant" and n.output[0] not in wyj:
            a=n.attribute[0]; v=oh.get_attribute_value(a); stala(n.output[0],nh.to_array(v) if a.type==4 else np.asarray(v,np.float32 if a.type in(1,6) else np.int64)); continue
        for o in n.output:
            if o: 
                if o in wyj: mapa[o]=nowa(o)
                else: ile+=1; mapa[o]=f"t{ile}"
        st.append(St([mapa[o] or "_" for o in n.output],n.op_type,tuple((a.name,attr(a)) for a in sorted(n.attribute,key=lambda a:a.name)),[mapa[i] for i in n.input]))
    fun={}; ciala={"main":st}
    wy=[mapa[v.name] for v in g.output]
    def okna(s,LM=260):
        for i in range(len(s)):
            wew={}; zew={}; h=hashlib.blake2b(digest_size=12)
            for L,x in enumerate(s[i:i+LM]):
                k=[]
                for a in x.inp:
                    if a is None: k.append("-")
                    elif isinstance(a,Lit): k.append("L"+a.split("(")[0])
                    elif a in wew: k.append("i%d.%d"%wew[a])
                    else: k.append(("w" if isinstance(a,W) else "e")+str(zew.setdefault(a,len(zew))))
                for j,o in enumerate(x.out): wew[o]=(L,j)
                h.update(repr((x.op,x.attr,k,len(x.out))).encode()); yield i,L+1,h.digest()
    def uzycia(s,konc): 
        u=collections.defaultdict(list)
        for i,x in enumerate(s):
            for a in x.inp:
                if a is not None: u[a].append(i)
        for a in konc: u[a].append(10**9)
        return u
    konce={"main":wy}
    while len(fun)<40:
        gr=collections.defaultdict(list)
        for n,s in ciala.items():
            for i,L,h in okna(s):
                q=gr[h,L]
                if not q or q[-1][0]!=n or q[-1][1]+L<=i: q.append((n,i))
        naj=max(gr.items(),key=lambda z:(len(z[1])*(z[0][1]-1)-z[0][1]-2,z[0][1]),default=None)
        if not naj or len(naj[1])<2 or naj[0][1]<2 or len(naj[1])*(naj[0][1]-1)-naj[0][1]-2<4: break
        L,wys=naj[0][1],naj[1]; U={n:uzycia(s,konce[n]) for n,s in ciala.items()}
        out=[(a,b) for a in range(L) for b in range(len(ciala[wys[0][0]][wys[0][1]+a].out)) if any(any(not(i<=u<i+L) for u in U[n][ciala[n][i+a].out[b]]) for n,i in wys)]
        ar=[]                                                                       # argumenty: zewnętrzne, wagi, różniące się stałe
        def pola(n,i): return [(a,b,x) for a in range(L) for b,x in enumerate(ciala[n][i+a].inp)]
        PO=[pola(n,i) for n,i in wys]; WE=[{o for a in range(L) for o in ciala[n][i+a].out} for n,i in wys]
        par={}; opis=[]; 
        for z in range(len(PO[0])):
            x=[p[z][2] for p in PO]
            if x[0] is None or x[0] in WE[0]: continue
            if isinstance(x[0],Lit):
                if len(set(x))==1: continue
                kl=("L",tuple(x)); pre="s"
            else: kl=(x[0],tuple(x)); pre="w" if isinstance(x[0],W) else "x"
            if kl not in par: par[kl]=f"{pre}{sum(v[0]==pre for v in par.values())+1}"; opis.append(x)
        f=f"blok{len(fun)+1}"; n0,i0=wys[0]; lok={}; cialo=[]
        z=0
        for a in range(L):
            x=ciala[n0][i0+a]; inp=[]
            for b,v in enumerate(x.inp):
                xs=[p[z][2] for p in PO]; z+=1
                if v is None: inp.append(None)
                elif v in lok: inp.append(lok[v])
                elif isinstance(v,Lit): inp.append(par.get(("L",tuple(xs)),v))
                else: q=par[v,tuple(xs)]; inp.append(q)
            for o in x.out: lok[o]="_" if o=="_" else f"a{len(lok)+1}"
            cialo.append(St([lok[o] for o in x.out],x.op,x.attr,inp))
        fun[f]=list(par.values()); wyw=collections.defaultdict(list)
        for k,(n,i) in enumerate(wys): wyw[n].append((i,St([ciala[n][i+a].out[b] for a,b in out],f,(),[x[k] for x in opis])))
        for n,l in wyw.items():
            for i,s in sorted(l,key=lambda q:-q[0]): ciala[n][i:i+L]=[s]
        ciala[f]=cialo; konce[f]=[lok[ciala_o] for ciala_o in []]
        inv={}; 
        konce[f]=[cialo[a].out[b] for a,b in out]
    def typ(v): t=v.type.tensor_type; return DT[t.elem_type]+"["+",".join(str(d.dim_value) if d.HasField("dim_value") else d.dim_param or "?" for d in t.shape.dim)+"]"
    L=[f"opset = {next(o.version for o in m.opset_import if o.domain in ('','ai.onnx'))}",f"ir = {m.ir_version}"]
    def pokaz(n): 
        for x in ciala[n]:
            a=[("None" if v is None else "wagi."+v if isinstance(v,W) else v) for v in x.inp]+[f"{k}={v}" for k,v in x.attr]; L.append(f"    {', '.join(x.out)} = {x.op}({', '.join(a)})")
        L.append("    return "+", ".join(konce[n]))
    for f in reversed(list(fun)) if False else fun: L+=["",f"def {f}({', '.join(fun[f])}):"]; pokaz(f)
    L+=["",f"def main({', '.join(mapa[v.name]+': '+repr(typ(v)) for v in we)}) -> {tuple(typ(v) for v in g.output)!r}:"]; pokaz("main")
    return "\n".join(L)+"\n",wagi,[v.name for v in we],[v.name for v in g.output]
def z_kodu(txt,wagi):
    T=ast.parse(txt); F={n.name:n for n in T.body if isinstance(n,ast.FunctionDef)}; G={n.targets[0].id:n.value.value for n in T.body if isinstance(n,ast.Assign)}
    nodes=[]; init=[]; licz=[0]; byly=set()
    def nowy(): licz[0]+=1; return f"n{licz[0]}"
    def tens(e): return np.array(ast.literal_eval(e.args[0]),NP[e.func.id])
    def war(e,env):
        if isinstance(e,ast.Constant) and e.value is None: return ""
        if isinstance(e,ast.Name): return env[e.id]
        if isinstance(e,ast.Attribute):
            if e.attr not in byly: byly.add(e.attr); init.append(nh.from_array(wagi[e.attr],"wagi."+e.attr))
            return "wagi."+e.attr
        n=nowy(); init.append(nh.from_array(tens(e),n)); return n
    def wyk(f,arg):
        d=F[f]; env=dict(zip([a.arg for a in d.args.args],arg)); assert len(arg)==len(d.args.args)
        for s in d.body:
            if isinstance(s,ast.Return): return [env[e.id] for e in (s.value.elts if isinstance(s.value,ast.Tuple) else [s.value])]
            t=s.targets[0]; out=[e.id for e in (t.elts if isinstance(t,ast.Tuple) else [t])]; c=s.value; inp=[war(e,env) for e in c.args]
            if c.func.id in F: r=wyk(c.func.id,inp)
            else:
                r=["" if o=="_" else nowy() for o in out]; kw={k.arg:(nh.from_array(tens(k.value)) if isinstance(k.value,ast.Call) else ast.literal_eval(k.value)) for k in c.keywords}; nodes.append(oh.make_node(c.func.id,inp,r,**kw))
            env.update(zip(out,r))
    d=F["main"]
    def vi(n,t): k,w=t[:-1].split("["); return oh.make_tensor_value_info(n,TD[k],[(int(x) if x.isdigit() else None if x=="?" else x) for x in w.split(",") if x])
    we=[a.arg for a in d.args.args]; r=wyk("main",we); wy=ast.literal_eval(d.returns); on=[e.id for e in (lambda v:v.elts if isinstance(v,ast.Tuple) else [v])(d.body[-1].value)]
    for a,b in zip(r,on): nodes.append(oh.make_node("Identity",[a],[b]))
    return oh.make_model(oh.make_graph(nodes,"g",[vi(a.arg,a.annotation.value) for a in d.args.args],[vi(n,t) for n,t in zip(on,wy)],init),opset_imports=[oh.make_opsetid("",G["opset"])],ir_version=G["ir"])
if __name__=="__main__":
    txt,w,_,_=do_kodu(onnx.load(sys.argv[1])); o=sys.argv[2]; open(o+".txt","w",encoding="utf8",newline="\n").write(txt); np.savez(o+".npz",**w)
    m=z_kodu(open(o+".txt",encoding="utf8").read(),np.load(o+".npz")); onnx.save(m,o+".onnx")
