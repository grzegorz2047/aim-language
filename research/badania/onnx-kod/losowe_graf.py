"""Werdykty porównania kontra prawdziwe wyniki. python losowe_graf.py [ILE] [ziarno]
Losowy mały model, 1–3 losowe zmiany, oba uruchomione w ONNX Runtime bez optymalizacji.
„Różnice w zapisie” → wyniki co do bitu te same. „Tylko wartości” → pierwszy model z liczbami drugiego liczy to samo co drugi. Sama zmiana zapisu nigdy nie daje fałszywego alarmu."""
import sys,copy,random,collections,time; import numpy as np,onnx,onnxruntime as ort; from onnx import helper as h,TensorProto as TP,numpy_helper as nh
import graf as G
ort.set_default_logger_severity(4); F=TP.FLOAT; vi=h.make_tensor_value_info; ILE=int(sys.argv[1]) if len(sys.argv)>1 else 4000; R=random.Random(int(sys.argv[2]) if len(sys.argv)>2 else 1)
U=["Neg","Relu","Tanh","Abs","Identity"]; D=["Add","Sub","Mul","Max"]; so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL; so.intra_op_num_threads=1; so.inter_op_num_threads=1
WE=[dict(x=np.float32(v),z=np.float32(v[::-1]),c=np.array(b)) for v,b in (([1.5,-2,.25],True),([-3,.5,7],False),([.1,.2,-.3],True))]
def licz(m): s=ort.InferenceSession(m.SerializeToString(),so,providers=["CPUExecutionProvider"]); return [np.asarray(o).tobytes()+str(np.asarray(o).shape).encode() for w in WE for o in s.run(None,w)]
def liczba(): return nh.from_array(np.float32([R.choice([1,2,-1,.5,3,100]) for _ in range(3)]))
def nazwij(t,n): t.name=n; return t
def cialo(pre,zn,ile,stale):
    L=[]; zn=list(zn)
    for i in range(ile):
        q=R.random(); o=f"{pre}{i}"
        if q<.18: L.append(h.make_node("Constant",[],[o],value=nazwij(liczba(),o)))
        elif q<.45: L.append(h.make_node(R.choice(U),[R.choice(zn)],[o]))
        elif q<.55: L.append(h.make_node("LeakyRelu",[R.choice(zn)],[o],alpha=R.choice([.1,.5])))
        elif q<.65 and stale: L.append(h.make_node("Gather",[R.choice(zn),R.choice(stale)],[o]))
        elif q<.75 and pre=="v" and i: L.append(h.make_node("Fun",[R.choice(zn),R.choice(zn)],[o],domain="d"))
        else: L.append(h.make_node(R.choice(D),[R.choice(zn),R.choice(zn)],[o]))
        zn.append(o)
    return L,zn
def model():
    W=[nazwij(liczba(),f"w{i}") for i in range(R.randint(1,4))]; I=[nazwij(nh.from_array(np.int64(R.sample(range(3),3))),f"i{i}") for i in range(2)]; zn=["x","z"]+[w.name for w in W]; L,zn=cialo("v",zn,R.randint(3,9),[i.name for i in I])
    if R.random()<.5:
        g=[]
        for k in "ab": q,z=cialo(k,zn,R.randint(1,4),[i.name for i in I]); wl=[nazwij(liczba(),f"{k}w")]; q.append(h.make_node("Add",[z[-1],R.choice([f"{k}w",R.choice(z)])],[f"{k}_wy"])); g.append(h.make_graph(q,k,[],[vi(f"{k}_wy",F,None)],wl))
        L.append(h.make_node("If",["c"],["iff"],then_branch=g[0],else_branch=g[1])); zn.append("iff")
    L.append(h.make_node("Add",[zn[-1],R.choice(zn)],["y"])); f,z=cialo("f",["p","q"],R.randint(1,4),[]); f.append(h.make_node("Sub",[z[-1],R.choice(z)],["r"]))
    m=h.make_model(h.make_graph(L,"g",[vi("x",F,[3]),vi("z",F,[3]),vi("c",TP.BOOL,[])],[vi("y",F,None),vi(R.choice(zn[2+len(W):]),F,None)],W+I),opset_imports=[h.make_opsetid("",18),h.make_opsetid("d",1)],functions=[h.make_function("d","Fun",["p","q"],["r"],f,[h.make_opsetid("",18)])]); m.ir_version=9; return m
def grafy(m): return [m.graph]+[a.g for n in m.graph.node for a in n.attribute if a.type==5]
def przenies(g,f):                                                             # zmiana nazw wartości także w gałęziach
    for n in g.node:
        for l in(n.input,n.output):
            for i,v in enumerate(l): l[i]=f(v)
        for a in n.attribute:
            if a.type==5: przenies(a.g,f)
    for t in g.initializer: t.name=f(t.name)
    for o in g.output: o.name=f(o.name)
def nazwy(m): wy={"x","z","c",""}|{o.name for o in m.graph.output}; przenies(m.graph,lambda v:v if v in wy else "n/"+v[::-1])
def kolej(m):
    g=R.choice([m.graph]+list(m.functions)); L=list(g.node); wsz={o for n in L for o in n.output}; got=set(); out=[]
    def uz(n): return set(n.input)|{x for a in n.attribute if a.type==5 for q in a.g.node for x in q.input}
    while L: q=R.choice([n for n in L if not (uz(n)&wsz)-got]); L.remove(q); out.append(copy.deepcopy(q)); got|=set(q.output)
    del g.node[:]; g.node.extend(out)
def wagi_kolej(m): g=m.graph; L=[copy.deepcopy(t) for t in g.initializer]; R.shuffle(L); del g.initializer[:]; g.initializer.extend(L)
def stala_do_wag(m):
    g=m.graph; L=[i for i,n in enumerate(g.node) if n.op_type=="Constant"]
    if L: i=R.choice(L); t=copy.deepcopy(g.node[i].attribute[0].t); t.name=g.node[i].output[0]; del g.node[i]; g.initializer.append(t)
def martwa(m): m.graph.node.insert(0,h.make_node("Neg",["x"],["nieuzywane"])) if all("nieuzywane" not in n.output for n in m.graph.node) else None
def pola(m):
    for g in grafy(m):
        for t in g.initializer:
            if t.data_type==F and t.raw_data: v=nh.to_array(t).tolist(); t.ClearField("raw_data"); t.float_data.extend(v)
def wezly(m): return [n for g in grafy(m)+list(m.functions) for n in g.node]
def ten(m): return [t for g in grafy(m) for t in g.initializer]+[n.attribute[0].t for n in wezly(m) if n.op_type=="Constant"]
def wartosc(m): t=R.choice(ten(m)); n=t.name; t.CopyFrom(liczba() if t.data_type==F else nh.from_array(np.int64(R.sample(range(3),3)))); t.name=n
def zamien_wagi(m):
    L=[t for t in ten(m) if t.data_type==F]
    if len(L)>1: a,b=R.sample(L,2); n,k=a.name,b.name; t=copy.deepcopy(a); a.CopyFrom(b); b.CopyFrom(t); a.name,b.name=n,k
def zamien_nazwy(m):
    L=[t for t in m.graph.initializer if t.data_type==F]
    if len(L)>1: a,b=R.sample(L,2); a.name,b.name=b.name,a.name
def wejscia(m):
    n=R.choice([n for n in wezly(m) if len(n.input)==2] or [None])
    if n: a,b=n.input; n.input[0]=b; n.input[1]=a
def podlacz(m): n=R.choice([n for n in m.graph.node if n.input and n.op_type not in("If","Gather")]); n.input[R.randrange(len(n.input))]=R.choice(["x","z"]+[t.name for t in m.graph.initializer if t.data_type==F])
def operacja(m):
    n=R.choice([n for n in wezly(m) if n.op_type in U+D] or [None])
    if n: n.op_type=R.choice(U if n.op_type in U else D)
def atrybut(m):
    L=[n for n in wezly(m) if n.op_type=="LeakyRelu"]
    if L: R.choice(L).attribute[0].f=R.choice([.1,.5,.9])
def galezie(m):
    for n in m.graph.node:
        if n.op_type=="If": n.attribute[0].name,n.attribute[1].name=n.attribute[1].name,n.attribute[0].name
def wyniki(m): a,b=m.graph.output[0].name,m.graph.output[1].name; m.graph.output[0].name=b; m.graph.output[1].name=a
def ciche(m): m.producer_name="p"; m.graph.node[0].doc_string="opis"; m.graph.name="inna"
LAG=[nazwy,kolej,wagi_kolej,stala_do_wag,martwa,pola,ciche]; OST=[wartosc,wartosc,zamien_wagi,zamien_nazwy,wejscia,podlacz,operacja,atrybut,galezie,wyniki]
if __name__=="__main__":
    t0=time.time(); c=collections.Counter(); zle=0
    for i in range(ILE):
        a=model(); b=copy.deepcopy(a); Z=[R.choice(LAG) if R.random()<.55 else R.choice(OST) for _ in range(R.randint(1,3))]
        for f in Z: f(b)
        try: wa,wb=licz(a),licz(b)
        except Exception as e: c["nie działa w ORT"]+=1; continue
        r=G.porownaj(a,b); w=r["werdykt"]; r2=G.porownaj(b,a)["werdykt"]; c[w+(" / inny wynik" if wa!=wb else " / ten sam wynik")]+=1; bl=None
        if w!=r2: bl=f"niesymetrycznie {r2}"
        if w in("TEN SAM MODEL","RÓŻNICE W ZAPISIE") and wa!=wb: bl="inne wyniki"
        if all(f in LAG for f in Z) and w not in("TEN SAM MODEL","RÓŻNICE W ZAPISIE"): bl="fałszywy alarm"
        if w in("TYLKO WARTOŚCI WAG","WARTOŚCI STERUJĄCE"):
            q=copy.deepcopy(a); X,Y=G.Slad(q,"."),G.Slad(b,".")
            for (t,n,_),(t2,_,_) in zip(X.miejsca,Y.miejsca): t.CopyFrom(t2); t.name=n
            if licz(q)!=wb: bl="po przeniesieniu liczb wynik nadal inny"
        if w=="NIE ROZSTRZYGNIĘTO": bl="nierozstrzygnięte: "+str(r["powod"])
        if bl:
            zle+=1
            if zle<6: print("ŹLE",i,bl,w,[f.__name__ for f in Z],{k:v[:3] for k,v in r.items() if v and k not in("werdykt","opis")})
    print("modeli",ILE,"ZGODNE" if not zle else f"NIEZGODNE {zle}",f"{time.time()-t0:.0f} s"); [print(f"{v:6} {k}") for k,v in c.most_common()]
