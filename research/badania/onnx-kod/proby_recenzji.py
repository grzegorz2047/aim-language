"""Przypadki z recenzji #1113 (Antigravity) i #1114 (codex) z poprawnym oczekiwaniem. python proby_recenzji.py"""
import sys,copy,struct,tempfile,subprocess,warnings; from pathlib import Path; import numpy as np,onnx,onnxruntime as ort; from onnx import helper as h,TensorProto as TP,numpy_helper as nh
import graf as G
warnings.simplefilter("error"); F=TP.FLOAT; vi=h.make_tensor_value_info; ile=zle=0; Z="RÓŻNICE W ZAPISIE"; W="TYLKO WARTOŚCI WAG"; S="WARTOŚCI STERUJĄCE"; I="INNY GRAF"; N="NIE ROZSTRZYGNIĘTO"
def czy(w,*o):
    global ile,zle; ile+=1
    if not w: zle+=1; print("ŹLE",*o)
def T(n,*v,t=np.float32): return nh.from_array(np.array(v,t),n)
def C(n,*v): return h.make_node("Constant",[],[n],value=T(n,*v))
def M(L,we,wy,wagi=(),fun=(),dom=(),**k): m=h.make_model(h.make_graph(L,"g",we,wy,list(wagi),**k),opset_imports=[h.make_opsetid("",18)]+[h.make_opsetid(d,1) for d in dom],functions=list(fun)); m.ir_version=9; return m
def por(co,a,b,*ocz):
    for x,y in((a,b),(b,a)): r=G.porownaj(x,y); czy(r["werdykt"] in ocz,co,"oczekiwano",ocz,r)
    czy(G.porownaj(a,copy.deepcopy(a))["werdykt"]=="TEN SAM MODEL",co,"sam ze sobą"); return G.porownaj(a,b)
n=h.make_node; x=[vi("x",F,[1])]; y=[vi("y",F,[1])]; w1,w2=T("w1",1),T("w2",100)
def mno(p,q,wagi,L=()): return M(list(L)+[n("Mul",["x",p],["h"]),n("Add",["h",q],["y"])],x,y,wagi)
por("01 zamiana wag",mno("w1","w2",[w1,w2]),mno("w2","w1",[w1,w2]),I); c=[C("c1",2),C("c2",100)]; por("02 zamiana stałych",mno("c1","c2",[],c),mno("c2","c1",[],c),I)
d=lambda p:M([n("Add",["x",p],["y"])],x,y,[w1,w2]); por("03 inna waga",d("w1"),d("w2"),I); o=lambda p,q:M([n("Sub",[p,q],["y"])],[],y,[w1,w2]); por("04 odwrócone odejmowanie",o("w1","w2"),o("w2","w1"),I)
por("05 kolejność stałych",mno("c1","c2",[],c),mno("c1","c2",[],c[::-1]),Z)
k=lambda *v:M([n("Identity",["w"],["y"])],[],[vi("y",TP.COMPLEX128,[1])],[TP(name="w",data_type=TP.COMPLEX128,dims=[1],double_data=v)]); por("06 liczby zespolone",k(1,2),k(999,-500),W,S)
k=lambda v:M([n("Identity",["w"],["y"])],[],y,[TP(name="w",data_type=999,dims=[1],int64_data=[v])]); por("07 nieznany typ",k(1),k(999),W,S)
a=M([n("Identity",["x"],["y"])],x,y); b=copy.deepcopy(a); b.opset_import.append(h.make_opsetid("",17)); por("08 powtórzona domena w dwóch wersjach",a,b,N)
def If(p):
    g=lambda q,L,wagi:h.make_graph(L,q,[],[vi("a",F,[1])],wagi)
    return M([n("If",["c"],["y"],then_branch=g("t",[n("Add",["x",p],["a"])],[T("w_in",500)]),else_branch=g("e",[n("Identity",["x"],["a"])],[]))],x+[vi("c",TP.BOOL,[])],y,[T("w_out",1)])
por("09 gałąź If",If("w_out"),If("w_in"),I)
r=por("11 minus zero",d("w1"),(lambda m:(m.graph.initializer[0].CopyFrom(T("w1",1.)),m)[1])(d("w1")),"TEN SAM MODEL"); r=por("11b",M([n("Add",["x","w"],["y"])],x,y,[T("w",0.)]),M([n("Add",["x","w"],["y"])],x,y,[T("w",-0.)]),W); czy("te same liczby" in r["wagi"][0],r)
def fu(p,q): return M([n("Fn",["x"],["y"],domain="d")],x,y,fun=[h.make_function("d","Fn",["x"],["y"],c+[n("Mul",["x",p],["h"]),n("Add",["h",q],["y"])],[h.make_opsetid("",18)])],dom=["d"])
por("12 stałe w funkcji",fu("c1","c2"),fu("c2","c1"),I)
k=lambda b:M([n("Add",["x","w"],["y"])],x,y,[TP(name="w",data_type=F,dims=[1],raw_data=struct.pack("<I",b))]); por("13 NaN",k(0x7FC00001),k(0x7FC00002),W)
por("14 zamiana i zmiana",mno("w1","w2",[w1,w2]),mno("w2","w1",[T("w1",2),w2]),I)
sp=lambda q,v:h.make_sparse_tensor(T(q,v),T("i"+q,0,t=np.int64),[2]); k=lambda q:M([n("Identity",[q],["y"])],[],[vi("y",F,[2])],sparse_initializer=[sp("v1",1),sp("v2",99)]); por("15 rzadkie",k("v1"),k("v2"),I)
k=lambda *v:M([n("Reshape",["x","shape"],["y"])],[vi("x",F,[6])],[vi("y",F,["A","B"])],[T("shape",*v,t=np.int64)]); r=por("codex: kształt",k(2,3),k(3,2),S); czy("shape" in r["sterujace"][0] and "Reshape, wejście 2" in r["sterujace"][0],r)
a=If("w_out"); b=copy.deepcopy(a); [q for q in b.graph.node[0].attribute if q.name=="then_branch"][0].g.initializer[0].name="w_out"; r=G.porownaj(a,b); czy(r["werdykt"]==N and r["powod"],"zasłonięta nazwa",r)
L=[n("Identity",["x" if i==0 else f"n{i-1}"],["y" if i==49999 else f"n{i}"]) for i in range(50000)]; a=M(L,x,y); b=copy.deepcopy(a); b.graph.node[7].op_type="Neg"; czy(G.porownaj(a,b)["werdykt"]==I,"głęboki graf"); czy(G.porownaj(a,copy.deepcopy(a))["werdykt"]=="TEN SAM MODEL","głęboki graf 2")
# dane zewnętrzne
def polec(*q): return subprocess.run([sys.executable,"graf.py",*map(str,q)],capture_output=True,text=True,encoding="utf8")
with tempfile.TemporaryDirectory() as t:
    t=Path(t); s=t/"a"; s.mkdir(); (s/"wagi.bin").write_bytes(np.float32([7,2]).tobytes())
    def zew(q,o): e=TP(name=q,data_type=F,dims=[1],data_location=TP.EXTERNAL); [e.external_data.add(key=k,value=str(v)) for k,v in(("location","wagi.bin"),("offset",o),("length",4))]; return e
    m=M([n("Sub",["a","b"],["d"]),n("Add",["x","d"],["y"])],x,y,[zew("a",0),zew("b",4)]); (s/"m.onnx").write_bytes(m.SerializeToString()); czy(polec("zapisz",s/"m.onnx",s/"plan").returncode==0,"zapis")
    e=t/"e"; e.mkdir(); q=polec("odbuduj",s/"plan",e/"n.onnx"); czy(q.returncode and not(e/"n.onnx").exists(),"brak danych obok wyniku",q); (e/"wagi.bin").write_bytes(np.float32([1,9]).tobytes()); q=polec("odbuduj",s/"plan",e/"n.onnx"); czy(q.returncode and not(e/"n.onnx").exists(),"inne dane obok wyniku",q)
    (e/"wagi.bin").write_bytes((s/"wagi.bin").read_bytes()); q=polec("odbuduj",s/"plan",e/"n.onnx"); czy(q.returncode==0 and ort.InferenceSession(str(e/"n.onnx"),providers=["CPUExecutionProvider"]).run(None,dict(x=np.float32([1])))[0].tolist()==[6],"właściwe dane",q)
    try: G.skrot_zewn(zew("a",99999),s); czy(False,"początek za końcem pliku")
    except G.Blad: czy(True)
    m2=copy.deepcopy(m); (e/"wagi.bin").write_bytes(np.float32([7,3]).tobytes()); r=G.porownaj(m,m2,s,e); czy(r["werdykt"]==W,"ten sam opis, inne dane w pliku",r)
# przypadki niezależnych łamaczy z 28 grudnia 2026
g=lambda q,we,wy,L,wagi=():h.make_graph(L,q,we,wy,list(wagi)); I64,BO=TP.INT64,TP.BOOL
def petla(wsrodku):
    r=n("RandomUniform",[],["r"],shape=[2],seed=3.0); b=g("b",[vi("i",I64,[]),vi("c",BO,[])],[vi("c2",BO,[]),vi("w",F,[2])],([r] if wsrodku else [])+[n("Identity",["c"],["c2"]),n("Identity",["r"],["w"])]); return M(([] if wsrodku else [r])+[n("Loop",["ile",""],["y"],body=b)],[],[vi("y",F,None)],[nh.from_array(np.array(3,np.int64),"ile")])
por("losowanie w pętli i przed nią",petla(True),petla(False),I)
def typy(d): b=g("b",[vi("i",I64,d),vi("c",BO,[])],[vi("c2",BO,[]),vi("w",I64,None)],[n("Identity",["c"],["c2"]),n("Identity",["i"],["w"])]); return M([n("Loop",["ile",""],["y"],body=b)],[],[vi("y",I64,None)],[nh.from_array(np.array(3,np.int64),"ile")])
por("typ wejścia pętli",typy([]),typy([1]),I)
fn=lambda q,v,d="d":h.make_function(d,q,["x"],["y"],[C("k",v),n("Mul",["x","k"],["y"])],[h.make_opsetid("",18)]); kto=lambda p,q:M([n(p,["x"],["a"],domain="d"),n(q,["x"],["b"],domain="d"),n("Sub",["a","b"],["y"])],x,y,fun=[fn("F",2),fn("G",3)],dom=["d"]); por("zamienione funkcje",kto("F","G"),kto("G","F"),I)
k=lambda q,d:M([n(q,["x"],["y"],domain=d)],x,y,fun=[fn(q,2,d)],dom=[d] if d else []); por("funkcja udaje Relu",k("Foo","d"),k("Relu",""),I)
k=lambda v:M([n("Cast",["s"],["o"],to=I64),n("ReduceSum",["x","o"],["y"])],[vi("x",F,[2,3])],[vi("y",F,None)],[T("s",v)]); por("oś przez Cast",k(0),k(1),S); k=lambda v:M([n("Cast",["s"],["o"],to=BO),n("Where",["o","x","z"],["y"])],x,y,[T("s",v),T("z",42)]); por("codex: warunek przez Cast",k(0),k(1),S)
k=lambda v:M([n("Shape",["x"],["a"]),n("Cast",["a"],["b"],to=F),n("Mul",["b","k"],["d"]),n("Cast",["d"],["e"],to=I64),n("Expand",["x","e"],["y"])],x,[vi("y",F,None)],[T("k",v)]); por("rachunek na kształcie",k(1),k(2),S)
r=por("codex: ta sama treść",o("w1","w2").__class__.FromString(M([n("Sub",["w1","w2"],["y"])],[],y,[w1,T("w2",1)]).SerializeToString()),M([n("Sub",["w2","w1"],["y"])],[],y,[w1,T("w2",1)]),Z); czy("innego tensora" in str(r) or "inny tensor o tej samej treści" in str(r["zapis"]),r)
a=M([n("Exp",["x"],["a"]),n("Neg",["a"],["y"])],x,y); b=copy.deepcopy(a); b.graph.node.reverse(); r=G.porownaj(a,b); czy(r["werdykt"]==N,"zła kolejność",r)
i4=lambda pole:TP(name="w",data_type=TP.INT4,dims=[4],**{pole:bytes([0x21,0x43]) if pole=="raw_data" else [0x21,0x43]}); k=lambda p:M([n("DequantizeLinear",["w","s"],["y"])],[],[vi("y",F,[4])],[i4(p),nh.from_array(np.float32(1),"s")]); a,b=k("raw_data"),k("int32_data"); por("int4 w innym polu",a,b,Z)
k=lambda L,wagi=():M(L+[n("Mul",["x","c"],["y"])],x,y,wagi); por("krótki Constant",k([n("Constant",[],["c"],value_floats=[2.0])]),k([],[T("c",2)]),Z); por("puste na końcu",M([n("Clip",["x","w1"],["y"])],x,y,[nh.from_array(np.float32(0),"w1")]),M([n("Clip",["x","w1",""],["y"])],x,y,[nh.from_array(np.float32(0),"w1")]),Z)
a=mno("w1","w2",[w1,w2]); b=copy.deepcopy(a); b.opset_import.append(h.make_opsetid("com.microsoft",1)); por("nieużywany zestaw operacji",a,b,Z)
k=lambda p,v:M([n("MatMul",["x" if i==0 else f"h{i-1}",f"onnx::MatMul_{10+i+p}"],["y" if i==2 else f"h{i}"]) for i in range(3)],[vi("x",F,[1,3])],[vi("y",F,[1,3])],[nh.from_array(np.random.default_rng(v+i).normal(size=(3,3)).astype(np.float32),f"onnx::MatMul_{10+i+p}") for i in range(3)]); por("przesunięte nazwy, nowe wagi",k(0,1),k(1,50),W); por("przesunięte nazwy, te same wagi",k(0,1),k(1,1),Z)
def dekoder(nazwa): q=lambda t,op:g(t,[],[vi(nazwa,F,[1])],[n(op,["x"],[nazwa])]); return M([n("If",["c"],["present"],then_branch=q("t","Neg"),else_branch=q("e","Exp")),n("Identity",["present"],["y"])],x+[vi("c",BO,[])],y)
por("wynik gałęzi o nazwie wyniku If (Whisper)",dekoder("present"),dekoder("inna"),Z)
L=[n(["Relu","LeakyRelu"][i%2],["x" if i==0 else f"n{i-1}"],["y" if i==3999 else f"n{i}"],**({"alpha":.1} if i%2 else {})) for i in range(4000)]; a=M(L,x,y); b=copy.deepcopy(a); [setattr(q.attribute[0],"f",.2) for q in b.graph.node if q.op_type=="LeakyRelu"]; r=G.porownaj(a,b); czy(len(r["struktura"])==2000 and "alpha: 0.1 → 0.2" in r["struktura"][0],"wiele drobnych zmian",r["struktura"][:2]); czy(len(G.pokaz(r).splitlines())<12,"raport zbiorczy")
with tempfile.TemporaryDirectory() as t:
    t=Path(t); p=[t/"a",t/"b"]; [q.mkdir() for q in p]; (p[0]/"w.bin").write_bytes(np.float32([7,2]).tobytes()); (p[1]/"w.bin").write_bytes(np.float32([1,9]).tobytes())
    def zw(**e): q=TP(name="a",data_type=F,dims=[2],data_location=TP.EXTERNAL); [q.external_data.add(key=k,value=v) for k,v in dict(location="w.bin",**e).items()]; return q
    c=h.make_node("Constant",[],["a"],value=zw()); c.attribute[0].doc_string="opis"; fd=h.make_function("d","F",["x"],["y"],[n("Constant",[],["k"]),n("Add",["x","k"],["y"])],[h.make_opsetid("",18)],attribute_protos=[h.make_attribute("d",zw())]); q=fd.node[0].attribute.add(); q.name="value"; q.ref_attr_name="d"; q.type=onnx.AttributeProto.TENSOR
    for co,m in(("stała z opisem",M([c,n("Add",["x","a"],["y"])],[vi("x",F,[2])],[vi("y",F,[2])])),("długość 0",M([n("Add",["x","a"],["y"])],[vi("x",F,[2])],[vi("y",F,[2])],[zw(length="0")])),("atrybut domyślny funkcji",M([n("F",["x"],["y"],domain="d")],[vi("x",F,[2])],[vi("y",F,[2])],fun=[fd],dom=["d"]))):
        txt,wa=G.do_tekstu(m,p[0])
        try: G.z_tekstu(txt,wa,p[1]); czy(False,"inne dane przyjęte",co)
        except G.Blad: czy(True)
        czy(G.porownaj(m,copy.deepcopy(m),*p)["werdykt"] in(W,S),"inne dane w porównaniu",co)
    txt,wa=G.do_tekstu(M([n("Relu",["x" if i==0 else f"zz{i-1}"],["y" if i==9 else f"zz{i}"]) for i in range(10)],x,y,[w1]))
    for co,z2 in(("ucięty",txt[:txt.rstrip("\n").rfind("\n")+1]),("wcięcia",txt.replace("\n  ","\n")),("bez końcówki",txt.replace(".koniec_modelu\n",""))):
        try: G.z_tekstu(z2,wa); czy(False,"przyjęty zepsuty opis",co)
        except G.Blad: czy(True)
# druga runda łamaczy, 28 grudnia 2026
def wersje(m,*w): q=copy.deepcopy(m); del q.opset_import[:]; q.opset_import.extend(h.make_opsetid(d,v) for d,v in w); return q
sm=M([n("Softmax",["x"],["y"])],x,y); por("kolejność dwóch wersji zestawu",wersje(sm,("",12),("",13)),wersje(sm,("",13),("",12)),N)
f1=h.make_function("d","F",["x"],["y"],[n("Softmax",["x"],["y"])],[h.make_opsetid("",13)]); k=lambda v:wersje(M([n("F",["x"],["y"],domain="d")],x,y,fun=[f1],dom=["d"]),("",v),("d",1)); por("wersja widoczna tylko w funkcji",k(12),k(13),I)
k=lambda w:M([n("Split",["x"],w,axis=0)],[vi("x",F,[6])],[vi("a",F,None),vi("b",F,None)]); por("liczba wyników Split",wersje(k(["a","b"]),("",13)),wersje(k(["a","b",""]),("",13)),I); por("puste wejście Mean",M([n("Mean",["x","w1"],["y"])],x,y,[w1]),M([n("Mean",["x","w1",""],["y"])],x,y,[w1]),I)
k=lambda w:M([n("Dropout",["x"],w)],x,y); por("nieużywany wynik Dropout",k(["y","maska"]),k(["y"]),Z)
dl=lambda c:[n("Shape",["x"],["s"]),n("Cast",["s"],["sf"],to=F),n("Mul",["sf",c],["m"]),n("Cast",["m"],["o"],to=I64)]; X4=[vi("x",F,[2,2])]; Y4=[vi("y",F,None)]; c2=lambda a,b:nh.from_array(np.float32([a,b]),"c"); r2=n("Reshape",["x","o"],["y"])
k=lambda a,b:M([n("K",["x"],["o"],domain="d"),r2],X4,Y4,fun=[h.make_function("d","K",["x"],["o"],[C("c",[a,b])]+dl("c"),[h.make_opsetid("",18)])],dom=["d"]); por("sterowanie przez wynik funkcji",k(1,1),k(2,.5),S)
k=lambda a,b:M([n("If",["w"],["o"],then_branch=g("t",[],[vi("o",I64,None)],dl("c"),[c2(a,b)]),else_branch=g("e",[],[vi("o2",I64,None)],[n("Shape",["x"],["o2"])])),r2],X4+[vi("w",BO,[])],Y4); por("sterowanie przez wynik gałęzi",k(1,1),k(2,.5),S)
def krok(v): b=g("b",[vi("i",I64,[]),vi("c",BO,[]),vi("a",F,[])],[vi("c2",BO,[]),vi("a2",F,[]),vi("w",F,[])],[n("Add",["a","krok"],["a2"]),n("Less",["a2","gr"],["c2"]),n("Identity",["a2"],["w"])]); return M([n("Loop",["ile","","x0"],["kon","y"],body=b)],[],Y4,[nh.from_array(np.array(9,np.int64),"ile"),*[nh.from_array(np.float32(q),m) for m,q in(("x0",0),("krok",v),("gr",6))]])
por("krok pętli decyduje o liczbie powtórzeń",krok(1),krok(2),S)
for co,L in(("NonZero",[n("Add",["x","w1"],["a"]),n("Relu",["a"],["b"]),n("NonZero",["b"],["y"])]),("Erf i Compress",[n("Sub",["x","w1"],["a"]),n("Erf",["a"],["b"]),n("Greater",["b","z"],["c"]),n("Compress",["x","c"],["y"],axis=0)])):
    k=lambda v:M(L,x,[vi("y",F,None)],[T("w1",v),T("z",0)]); por("sterowanie: "+co,k(1),k(3),S)
k=lambda v:M([n("MatMul",["x","w"],["a"]),n("Cast",["a"],["o"],to=I64),n("Reshape",["d","o"],["y"])],[vi("x",F,[1,2]),vi("d",F,[2,3])],Y4,[nh.from_array(np.float32(v),"w")]); r=por("warstwa przed kształtem",k([[1,0],[0,1]]),k([[0,1],[1,0]]),W); czy("Reshape" in str(r["uwagi"]) and "Uwaga" in G.pokaz(r),"uwaga o warstwach",r["uwagi"])
k=lambda v:M([n("Identity",["c"],["j"])]+[n("Mul",["x" if q==0 else f"m{q-1}","j"],[f"m{q}"]) for q in range(250)]+[n("Clip",["m249","j"],["y"])],x,y,[nh.from_array(np.float32(v),"c")]); r=por("251 użyć jednej stałej",k(1),k(2),S); czy("i 250 innych" in str(r["sterujace"]),"liczba użyć",r["sterujace"])
lin=lambda a,b,v,extra=():M([n("Sub",["x",a],["q"]),n("Mul",["q",b],["y"])],x,y,[T("enc",v),T("dec",v+1)]+list(extra)); por("zamiana i nowe wagi, obok nieużywany tensor",lin("enc","dec",3,[T("luz",1)]),lin("dec","enc",7),I)
k=lambda v:M([n("Add",["x","w1"],["y"])],x+[vi("w1",F,[1])],y,[w1]); a,b=k(0),k(0); a.ir_version=3; b.ir_version=4; por("wartość wstępna i wersja formatu",a,b,I)
def gal(d,typ=True): q=lambda t,op,o:g(t,[],[vi(o,F,[d]) if typ else onnx.ValueInfoProto(name=o)],[n(op,["x"],[o])]); return M([n("If",["c"],["y"],then_branch=q("t","Neg","p"),else_branch=q("e","Exp","r"))],x+[vi("c",BO,[])],y)
por("nazwa wymiaru w gałęzi",gal("Neg_0"),gal("Neg_1"),Z); por("dopisany typ w gałęzi",gal("a",False),gal("a"),Z); k=lambda d:M([n("Neg",["x"],["y"])],x,[vi("y",F,[d])]); por("nazwa wymiaru wyniku",k("Neg_0"),k("Neg_1"),Z); k=lambda a,b:M([n("Add",["x","z"],["y"])],[vi("x",F,[a]),vi("z",F,[b])],y); por("dwa wymiary przestają być równe",k("N","N"),k("N","K"),I)
def pust(o): b=g("b",[vi("i",I64,[]),vi("c",BO,[])],[vi("c2",BO,[]),vi("w",F,o)],[n("Identity",["c"],["c2"]),n("Identity",["x"],["w"])]); return M([n("Loop",["ile",""],["y"],body=b)],[vi("x",F,None),vi("ile",I64,[])],Y4)
por("kształt wyniku pętli bez powtórzeń",pust([2]),pust(None),I); por("nazwa wymiaru w pętli",pust(["a"]),pust(["b"]),Z)
def dw(a,b,al): q=lambda t,u,v:g(t,[],[vi(u,F,[1]),vi(v,F,[1])],[n("Neg",["x"],["p"]),n("Exp",["x"],["q"])]); return M([n("If",["c"],["u","w"],then_branch=q("t",a,b),else_branch=q("e","p","q")),n("LeakyRelu",["u"],["l"],alpha=al),n("Sub",["l","w"],["y"])],x+[vi("c",BO,[])],y)
r=por("zamienione wyniki gałęzi i atrybut",dw("p","q",.1),dw("q","p",.2),I); czy("then_branch, wynik 1: p → q" in str(r["polaczenia"]) and "alpha" in str(r["struktura"]),"obie zmiany",r)
k=lambda w,L:M([n("Add",["x",w],["a"])]+L,x,[vi("y",F,[1]),vi("p",F,[1]),vi("q",F,[1])],[T("W1",1),T("W2",3),T("z",5)]); wsp=[n("Identity",["W1"],["p"]),n("Identity",["W2"],["q"])]; r=por("przepięcie i nowa operacja",k("W1",[n("Identity",["a"],["y"])]+wsp),k("W2",[n("Mul",["a","z"],["y"])]+wsp),I); czy("W1 → W2" in str(r["polaczenia"]) and "W1" not in str(r["wagi"]),"przepięcie na liście",r)
cs=lambda v,o:h.make_node("ConstantOfShape",["s"],[o],value=nh.from_array(np.float32([v]),"")); k=lambda al:M([n("Shape",["x"],["s"]),cs(1,"j"),cs(2,"d"),n("LeakyRelu",["x"],["l"],alpha=al),n("Add",["l","j"],["a"]),n("Mul",["a","d"],["y"])],x,y); r=por("ConstantOfShape bez zmian",k(.1),k(.2),I); czy(not r["wagi"],"fałszywe wagi",r["wagi"])
def fu(al,ov=18): return M([n("F",["x"],["y"],domain="d")],x,y,fun=[h.make_function("d","F",["x"],["y"],[(lambda q:(q.attribute.append(onnx.AttributeProto(name="alpha",ref_attr_name="al",type=onnx.AttributeProto.FLOAT)),q)[1])(n("LeakyRelu",["x"],["y"]))],[h.make_opsetid("",ov)],attribute_protos=[h.make_attribute("al",al)])],dom=["d"])
r=por("atrybut domyślny",fu(.1),fu(.5),I); czy("al: 0.1 → 0.5" in str(r["struktura"]) and not r["polaczenia"],"opis atrybutu domyślnego",r); r=por("wersja w funkcji",fu(.1,17),fu(.1),I); czy("17 → 18" in str(r["struktura"]) and not r["polaczenia"],"opis wersji funkcji",r)
k=lambda a,o:M([n("Softmax",["x"],[o],name="/Softmax",axis=a),n("Neg",[o],["y"])],[vi("x",F,[2,2])],Y4); r=por("atrybut i nowa nazwa wyniku",k(1,"/S_0"),k(0,"/S_3"),I); czy(len(r["struktura"])==1 and "axis: 1 → 0" in r["struktura"][0],"jedna zmiana",r["struktura"])
k=lambda v,al:M([q for i in range(3) for q in(n("Add",["x" if i==0 else f"l{i-1}",f"layers.{i}.b"],[f"a{i}"]),n("LeakyRelu",[f"a{i}"],["y" if i==2 else f"l{i}"],name=f"/l.{i}/act",alpha=al[i]))],[vi("x",F,[8])],[vi("y",F,[8])],[nh.from_array(np.float32([j]+[0]*7),f"layers.{i}.b") for i,j in enumerate(v)])
t=G.pokaz(por("grupy wag",k([0,0,0],[.1]*3),k([-0.,1,1000],[.1]*3),W)); czy("różnica 1e+03" in t and "inny zapis bitowy" in t,"największa zmiana widoczna",t); t=G.pokaz(por("grupy atrybutów",k([0]*3,[.1,.2,.3]),k([0]*3,[.2,5000,.3]),I)); czy("5000" in t,"duża zmiana atrybutu",t)
ov=lambda p,q:M([h.make_node("B",["x"],["p"],domain="d",overload=p),h.make_node("B",["x"],["q"],domain="d",overload=q),n("Sub",["p","q"],["y"])],x,y,fun=[h.make_function("d","B",["x"],["y"],[n(o,["x"],["y"])],[h.make_opsetid("",18)],overload=v) for o,v in(("Neg",""),("Abs","1"))],dom=["d"]); por("zamienione warianty funkcji",ov("","1"),ov("1",""),I); czy(G.widok(ov("","1"))!=G.widok(ov("1","")),"warianty w widoku")
with tempfile.TemporaryDirectory() as t:                                         # duże wagi zostają w pliku
    t=Path(t); w=np.random.default_rng(5).normal(size=(160,160)).astype(np.float32); m=M([n("MatMul",["x","W"],["y"])],[vi("x",F,[1,160])],[vi("y",F,[1,160])],[nh.from_array(w,"W")]); s0=m.SerializeToString()
    def plik(q,b): (t/q).write_bytes(b); return t/q
    def kolo(co,b):
        p=plik("k.onnx",b); G.main(["zapisz",str(p),str(t/"k")]); G.main(["odbuduj",str(t/"k"),str(t/"n.onnx")]); czy(G.ser(G.wczytaj(t/"n.onnx"))==G.ser(G.wczytaj(p)),"koło",co); [(t/q).unlink() for q in("k.graf","k.safetensors","n.onnx")]
    war=G.warint; W0=war(9<<3|2)+war(w.nbytes); pocz=s0.index(W0+w.tobytes()[:16]); a=plik("a.onnx",s0); A0=G.lekko(a); czy(G.duza(A0.graph.initializer[0].raw_data),"znacznik")
    for co,tag in(("numer na 7 bajtach",b"\xca\x80\x80\x80\x80\x80\x00"+war(w.nbytes)),("długość na 10 bajtach",b"\x4a"+bytes([w.nbytes&127|128,w.nbytes>>7&127|128,w.nbytes>>14|128]+[128]*6+[0]))):
        d=len(tag)-len(W0); e=bytearray(s0); e[pocz:pocz+len(W0)]=tag; dt=G.pola(s0,0,len(s0)); gr=next(q for q in dt if q[0]==7); tn=next(q for q in G.pola(s0,gr[3],gr[4]) if q[0]==5); wt=s0[tn[3]:pocz]+tag+s0[pocz+len(W0):tn[4]]; wg=s0[gr[3]:tn[2]]+b"\x2a"+war(len(wt))+wt+s0[tn[4]:gr[4]]; zly=plik("z.onnx",s0[:gr[2]]+b"\x3a"+war(len(wg))+wg+s0[gr[4]:])
        try: G.lekko(zly); czy(False,"naprawiony uszkodzony plik",co)
        except G.Blad: czy(True)
    q=copy.deepcopy(m); q.graph.initializer[0].float_data.append(1); kolo("dwa pola z danymi",q.SerializeToString()); czy(G.porownaj(A0,G.lekko(plik("b.onnx",q.SerializeToString())),t,t)["werdykt"]==Z,"drugie pole z danymi")
    q=copy.deepcopy(m); (t/"W.bin").write_bytes(w.tobytes()); i0=q.graph.initializer[0]; i0.data_location=TP.EXTERNAL; e=i0.external_data.add(); e.key,e.value="location","W.bin"; kolo("dane w pliku i w modelu",q.SerializeToString()); kolo("nieznana grupa",s0+war(500<<3|3)+b"\x08\x01"+war(500<<3|4))
    bz=copy.deepcopy(q); bz.graph.initializer[0].ClearField("raw_data"); dl2=copy.deepcopy(bz); e=dl2.graph.initializer[0].external_data.add(); e.key,e.value="length",str(w.nbytes); (t/"W.bin").write_bytes(w.tobytes()+b"12345678"); czy(G.porownaj(bz,dl2,t,t)["werdykt"]==Z,"brak długości danych")
    q=copy.deepcopy(m); q.graph.initializer[0].dims[1]=159; e=copy.deepcopy(q); z0=bytearray(w.tobytes()); z0[0]^=1; e.graph.initializer[0].raw_data=bytes(z0); r=G.porownaj(G.lekko(plik("c.onnx",q.SerializeToString())),G.lekko(plik("d.onnx",e.SerializeToString())),t,t); czy("zmieniona treść" in str(r),"zła długość danych",r["wagi"])
    A0=G.lekko(a); zm=bytearray(s0); zm[pocz+len(W0)]^=1; a.write_bytes(bytes(zm)+war(500<<3)+b"\x01")
    try: G.zapisz_model(A0,t/"u.onnx"); czy(False,"przyjęty zmieniony plik")
    except G.Blad: czy(not (t/"u.onnx").exists(),"zostaje uszkodzony plik")
# trzecia runda
from onnx import parser; pm=parser.parse_model
k=lambda v:pm('<ir_version:8,opset_import:["":17]> g (float[1] x) => (seq(float[N]) y) <float[1] w={%s}> { a = Add(x,w) s = SequenceConstruct(a) y = SequenceMap(s) <body = b (float[1] e) => (float[K] r) { c = Cast<to=7>(e) r = ConstantOfShape(c) }> }'%v); por("SequenceMap",k("1.0"),k("3.0"),S)
k=lambda v:pm('<ir_version:8,opset_import:["":17]> g (float[1,1] x) => (float[K] y) <float[1,1] w={%s}, float[1,1] m={1.0}, int64[1] ax={-1}> { a = Add(x,w) b = MatMul(a,m) c = Cast<to=7>(b) d = Reshape(c,ax) y = ConstantOfShape(d) }'%v); r=por("waga przed warstwą",k("1.0"),k("3.0"),W); czy(r["uwagi"],"brak uwagi",r)
k=lambda v:pm('<ir_version:8,opset_import:["":17,"com.microsoft":1]> g (float[2] x, float a) => (float[A,B] y) <float w={%s}> { b = Add(a,w) c = Cast<to=6>(b) y = com.microsoft.ExpandDims(x,c) }'%v); por("ExpandDims",k("0.0"),k("1.0"),S); q=[k("0.0"),k("1.0")]
for m in q: m.graph.node[-1].op_type="Nieznane"
por("nieznane działanie",*q,S)
k=lambda f:pm('<ir_version:10,opset_import:["":17,"loc":1]> g (float[2] x) => (float[2] y) { y = loc.%s(x) } <domain:"loc",opset_import:["":17]> %s (a) => (b) { b = Neg(a) }'%(f,f)); por("nazwa funkcji",k("Blok_1"),k("Blok_2"),Z)
k=lambda v:pm('<ir_version:8,opset_import:["":17]> g (float[2] x, float[S,2] s) => (float[Y] y) { y = Scan<num_scan_inputs=1, body = b (float[2] st, float[2] e) => (float[%s] st2) { st2 = Add(st,e) }>(x,s) }'%v); por("stan Scan",k("2"),k("Q"),Z)
k=lambda v:pm('<ir_version:8,opset_import:["":17]> g (float[2] x, int64 n) => (float[2] z, float[K,L] y) <bool t={1}> { z,y = Loop(n,t,x) <body = b (int64 i, bool c, float[%s] s) => (bool c2, float[A] s2, float[R] r) { c2 = Identity(c) s2 = Identity(s) r = Identity(s) }> }'%v); r=por("pętla bez powtórzeń",k("2"),k("P"),Z); czy(r["uwagi"],"brak uwagi o pętli",r); czy(not por("pętla, inna nazwa wymiaru",k("P"),k("Q"),Z)["uwagi"],"zbędna uwaga")
a=k("2"); a.opset_import.add().domain="moja"; b,w=G.do_tekstu(a); czy(G.ser(G.z_tekstu(b,w))==G.ser(a),"zestaw bez wersji")
a=M([n("Identity",["w"],["y"])],[],[vi("y",TP.FLOAT8E4M3FN,[4])],[TP(name="w",data_type=TP.FLOAT8E4M3FN,dims=[4],raw_data=b"abcd")]); czy(G.bajty(a.graph.initializer[0])==4,"rozmiar float8")
print("sprawdzeń",ile,"ZGODNE" if not zle else f"NIEZGODNE {zle}")
