"""Próby graf.py. python proby_graf.py [FOLDER_Z_MODELAMI ...]   Wszystko lokalnie, bez pobierania."""
import sys,warnings,glob,time,collections,random,tempfile,os,struct,copy; warnings.filterwarnings("ignore"); from pathlib import Path
import numpy as np,onnx,onnxruntime as ort; from onnx import helper as h,TensorProto as TP,numpy_helper as nh
import graf as G
ort.set_default_logger_severity(3)
F=TP.FLOAT; T=Path(tempfile.mkdtemp()); zle=0; n=0; t0=time.time(); R=random.Random(3)
def czy(ok,co):
    global zle,n
    n+=1
    if not ok: zle+=1; print("ŹLE",co)
vi=h.make_tensor_value_info
def model(nodes,we,wy,ini=(),ops=18,fun=(),dom=(),**k): m=h.make_model(h.make_graph(nodes,"g",we,wy,list(ini),**k),opset_imports=[h.make_opsetid("",ops)]+[h.make_opsetid(d,1) for d in dom],functions=list(fun)); m.ir_version=9; return m
def kolo(m,kat=".",co=""):
    p=T/f"k{n}"; t,w=G.do_tekstu(m,kat); w.zapisz(str(p)+".s"); q=G.z_tekstu(t,G.Wagi.wczytaj(str(p)+".s"),kat); czy(G.ser(q)==G.ser(m),("strata",co)); czy(G.porownaj(m,q,kat,kat)["werdykt"]=="TEN SAM MODEL",("porównanie z sobą",co)); return t,w
def licz(m,x): return ort.InferenceSession(m.SerializeToString(),providers=["CPUExecutionProvider"]).run(None,x)
# 1. modele, które łamały pierwszą próbę
x1=np.array([2],np.float32); K={}
K["kolizja t1"]=m=model([h.make_node("Neg",["x"],["tmp"]),h.make_node("Add",["tmp","t1"],["y"])],[vi("x",F,[1]),vi("t1",F,[1])],[vi("y",F,[1])]); kolo(m); czy(licz(G.z_tekstu(*G.do_tekstu(m)),dict(x=x1,t1=x1*3.5))[0]==5,"kolizja t1")
K["wejście z wartością domyślną"]=m=model([h.make_node("Add",["x","w"],["y"])],[vi("x",F,[1]),vi("w",F,[1])],[vi("y",F,[1])],[nh.from_array(np.array([3],np.float32),"w")]); q=G.z_tekstu(*G.do_tekstu(m)); czy(licz(q,dict(x=x1))[0]==5 and licz(q,dict(x=x1,w=x1*3.5))[0]==9,"wartość domyślna")
th=h.make_graph([h.make_node("Add",["x","c"],["a"])],"tak",[],[vi("a",F,[1])]); el=h.make_graph([h.make_node("Mul",["x","c"],["b"])],"nie",[],[vi("b",F,[1])],[nh.from_array(np.arange(20,dtype=np.float32),"wew")])
K["If z wartością z zewnątrz"]=model([h.make_node("If",["w"],["y"],then_branch=th,else_branch=el)],[vi("x",F,[1]),vi("w",TP.BOOL,[])],[vi("y",F,[1])],[nh.from_array(np.array([5],np.float32),"c")])
cialo=h.make_graph([h.make_node("Identity",["war"],["war2"]),h.make_node("Add",["s","x"],["s2"])],"cialo",[vi("i",TP.INT64,[]),vi("war",TP.BOOL,[]),vi("s",F,[1])],[vi("war2",TP.BOOL,[]),vi("s2",F,[1])])
K["Loop"]=model([h.make_node("Loop",["","w","x"],["y"],body=cialo)],[vi("x",F,[1]),vi("w",TP.BOOL,[])],[vi("y",F,[1])])
fn=h.make_function("moje","Podwoj",["a"],["b"],[h.make_node("Add",["a","a"],["b"])],[h.make_opsetid("",18)],["alfa"])
K["funkcja i obca domena"]=model([h.make_node("Podwoj",["x"],["z"],domain="moje"),h.make_node("Obca",["z"],["y"],domain="com.demo",k=3)],[vi("x",F,[1])],[vi("y",F,[1])],fun=[fn],dom=["moje","com.demo"])
NAZ=["class","return","None","wagi","main","t1","blok1","foo.bar","foo/bar","0","1.5f","true","ąę ż",'cu"dz','a\\b',"a,b","(x)","~abc","#x","@y","$z","«i»","}",".graf",".koniec","nl\nx","\u2028u","\x85e"," ","waga","zewn","ints","f32","inff","-1","->","a:b","|","tab\t","łańcuch=1","x;y","<",">","'"]
K["złośliwe nazwy"]=model([h.make_node("Neg" if i%2 else "Abs",[a],[b],name=b) for i,(a,b) in enumerate(zip(NAZ,NAZ[1:]))]+[h.make_node("Add",[NAZ[-1],NAZ[-1]],["y"])],[vi(NAZ[0],F,["b ż","?",3])],[vi("y",F,["b ż",None,3])],value_info=[vi(x,F,[1,2,3]) for x in NAZ[1:]]); K["złośliwe nazwy"].graph.name="}\n.koniec"
sp=np.array([np.nan,np.inf,-np.inf,-0.0,1e-45,3.4028235e38],np.float32); sp2=np.frombuffer(struct.pack("<3I",0x7fc00001,0xffc00000,0x7f800001),np.float32)
K["nietypowe liczby"]=model([h.make_node("Constant",[],["c"],value=nh.from_array(sp,"c")),h.make_node("Constant",[],["d"],value=nh.from_array(sp2,"")),h.make_node("Constant",[],["e"],value_float=float("nan")),h.make_node("Constant",[],["f"],value_floats=[-0.0,float("inf"),0.1]),h.make_node("Add",["x","w"],["y"])],[vi("x",F,[1])],[vi("y",F,None)],[nh.from_array(np.tile(sp,3),"w"),nh.from_array(np.array([.1,np.nan,-0.0]),"w64")])
def zbiory():
    I=[nh.from_array(np.arange(12,dtype=d).reshape(3,4),"d_"+str(np.dtype(d))) for d in(np.int8,np.uint8,np.int16,np.uint16,np.int32,np.uint32,np.int64,np.uint64,np.float16,np.float64)]+[nh.from_array(np.array([[True,False]]*9),"d_bool"),h.make_tensor("bf",TP.BFLOAT16,[12],[1.5]*12),h.make_tensor("i4",TP.INT4,[3],[1,-2,3]),h.make_tensor("napisy",TP.STRING,[2],[b"a",b"\xff\x00"]),nh.from_array(np.zeros((0,4),np.float32),"puste"),nh.from_array(np.float32(7),"skalar"),h.make_tensor("pola",F,[12],[.1]*12),h.make_tensor("pola_i",TP.INT32,[2],[-1,7]),h.make_tensor("","" and 0 or F,[1],[1.])]
    zly=TP(); zly.name="zła długość"; zly.data_type=F; zly.dims.extend([5]); zly.raw_data=b"\1\2\3"; nz_=TP(); nz_.name="nieznany typ"; nz_.data_type=999; nz_.dims.extend([-1]); nz_.raw_data=b"xyz"; return I+[zly,nz_,TP()]
K["typy danych"]=model([h.make_node("Identity",["skalar"],["y"])],[],[vi("y",F,[])],zbiory()+[nh.from_array(np.ones(20,np.float32),"podwójna"),nh.from_array(np.zeros(20,np.float32),"podwójna"),nh.from_array(np.zeros(20,np.float32),"__metadata__")])
a=h.make_node("Constant",[],["r"]); a.attribute.append(h.make_attribute("sparse_value",h.make_sparse_tensor(nh.from_array(np.array([1.],np.float32),"v"),nh.from_array(np.array([3],np.int64),"i"),[9]))); b=h.make_node("X",["", "x",""],["","y"],domain="d",s="ż\n«",ss=["a","\u2029"],b=b"\xff",pi=[1,-2],g2=[th,el]); c=h.make_node("X",[],[]); c.attribute.add().name="pusty"; c.attribute.append(h.make_attribute("puste_i",[],attr_type=onnx.AttributeProto.INTS)); c.attribute.append(h.make_attribute("puste_s",[],attr_type=onnx.AttributeProto.STRINGS)); c.attribute.append(onnx.AttributeProto(name="q",type=2,ref_attr_name="od:kogo")); c.doc_string="opis\n~x"; c.metadata_props.add().key="k"
K["atrybuty i metadane"]=m=model([a,b,c],[h.make_tensor_sequence_value_info("x",F,[2,"n"]),h.make_value_info("o",h.make_optional_type_proto(h.make_sequence_type_proto(h.make_tensor_type_proto(TP.INT64,None)))),h.make_value_info("mp",h.make_map_type_proto(TP.STRING,h.make_tensor_type_proto(F,[]))),onnx.ValueInfoProto()],[vi("y",F,[1])],doc_string="« »",dom=["d"]); m.producer_name='pro"g'; m.producer_version=""; m.doc_string="d"; m.model_version=-3; h.set_model_props(m,{"a":"b\n","":"~"})
K["pusty model"]=onnx.ModelProto(graph=onnx.GraphProto()); K["długie warstwy"]=model([h.make_node(["Add","Mul","Sub"][j%3],[f"w{i}/{j}" if i+j else "x",f"w{i}/{j}" if i+j else "x"],[f"w{i}/{j+1}" if j<299 else f"w{i+1}/0"],name=f"w{i}/op_{i*300+j}") for i in range(12) for j in range(300)],[vi("x",F,[1])],[vi("w12/0",F,[1])])
for k,m in K.items():
    try: t,w=kolo(m,co=k)
    except Exception as e: czy(False,(k,type(e).__name__,str(e)[:160])); continue
    if k=="długie warstwy": czy(t.count("\n")<330,("zwijanie długich warstw",t.count("\n")))
# 2. wagi w osobnym pliku, próba wyjścia poza folder
E=T/"zewn"; E.mkdir(); w=np.arange(5000,dtype=np.float32); m=model([h.make_node("Add",["x","w"],["y"])],[vi("x",F,[1])],[vi("y",F,[5000])],[nh.from_array(w,"w")]); onnx.save(m,E/"m.onnx",save_as_external_data=True,location="wagi.bin",size_threshold=0); m=G.wczytaj(E/"m.onnx"); t,_=kolo(m,E,"dane zewnętrzne"); czy("zewn" in t,"brak odwołania"); b=(E/"wagi.bin").read_bytes()
def odmowa(f,co):
    try: f()
    except G.Blad: czy(True,co)
    else: czy(False,("brak odmowy",co))
s_,w_=G.do_tekstu(m,E); (E/"wagi.bin").write_bytes(b[:-1]+b"\x01"); odmowa(lambda:G.z_tekstu(s_,w_,E),"zmienione dane zewnętrzne"); (E/"wagi.bin").write_bytes(b); (T/"sekret").write_bytes(b)
for loc in ("../sekret",str(T/"sekret"),"brak.bin",""): q=copy.deepcopy(m); q.graph.initializer[0].external_data[0].value=loc; odmowa(lambda:G.do_tekstu(q,E),("ścieżka",loc))
# 3. porównanie wersji: znane zmiany i oczekiwany werdykt
def siec(z=0): r=np.random.default_rng(z); return model([h.make_node("Gemm",["x","w0","b0"],["h0"],name="a0"),h.make_node("Relu",["h0"],["h1"],name="a1"),h.make_node("Constant",[],["c"],value=nh.from_array(np.float32([2]),"c")),h.make_node("Mul",["h1","c"],["h2"],name="a2"),h.make_node("Gemm",["h2","w1"],["y"],name="a3",alpha=1.0)],[vi("x",F,["b",8])],[vi("y",F,["b",4])],[nh.from_array(r.random((8,16),np.float32),"w0"),nh.from_array(r.random(16,np.float32),"b0"),nh.from_array(r.random((16,4),np.float32),"w1")])
B=siec()
def zm(f): q=copy.deepcopy(B); f(q); return q
def nazwij(q):
    for x in q.graph.node:
        x.name+="_n"
        for l in (x.input,x.output):
            for i,v in enumerate(l): l[i]=v if v in("x","y") else "p/"+v
    for t in q.graph.initializer: t.name="p/"+t.name
def jedna(q): t=q.graph.initializer[2]; b=bytearray(t.raw_data); b[-3]^=1; t.raw_data=bytes(b)
def stala(q): q.graph.node[2].attribute[0].t.raw_data=struct.pack("<f",2.5)
def kol(q): x=[copy.deepcopy(q.graph.node[i]) for i in (0,2,1,3,4)]; del q.graph.node[:]; q.graph.node.extend(x)
def wstaw(q): q.graph.node[3].input[0]="h9"; q.graph.node.insert(2,h.make_node("Tanh",["h1"],["h9"],name="nowa"))
def pola(q): t=q.graph.initializer[1]; v=nh.to_array(t).tolist(); t.ClearField("raw_data"); t.float_data.extend(v)
for co,f,ocz in (("inny trening",lambda q:q.CopyFrom(siec(1)),"TYLKO WARTOŚCI WAG"),("jeden bit wagi",jedna,"TYLKO WARTOŚCI WAG"),("stała",stala,"TYLKO WARTOŚCI WAG"),("nazwy",nazwij,"RÓŻNICE W ZAPISIE"),("kolejność",kol,"RÓŻNICE W ZAPISIE"),("opis",lambda q:setattr(q,"producer_name","x"),"RÓŻNICE W ZAPISIE"),("zapis liczb w innym polu",pola,"RÓŻNICE W ZAPISIE"),("dodana operacja",wstaw,"INNY GRAF"),("atrybut",lambda q:setattr(q.graph.node[4].attribute[0],"f",1.5),"INNY GRAF"),("typ operacji",lambda q:setattr(q.graph.node[1],"op_type","Elu"),"INNY GRAF"),("połączenie",lambda q:q.graph.node[3].input.__setitem__(0,"h0"),"INNY GRAF"),("nazwa wejścia",lambda q:(setattr(q.graph.input[0],"name","xx"),q.graph.node[0].input.__setitem__(0,"xx")),"INNY GRAF"),("kształt wejścia",lambda q:setattr(q.graph.input[0].type.tensor_type.shape.dim[0],"dim_param","c"),"INNY GRAF"),("opset",lambda q:setattr(q.opset_import[0],"version",19),"INNY GRAF"),("kształt wagi",lambda q:q.graph.initializer[1].dims.__setitem__(0,8),"INNY GRAF"),("usunięte odchylenie",lambda q:(q.graph.node[0].input.pop(),q.graph.initializer.pop(1)),"INNY GRAF"),("zamienione wagi",lambda q:(q.graph.node[3].input.__setitem__(1,"h1"),q.graph.node[3].input.__setitem__(0,"c")),"INNY GRAF")):
    q=zm(f); r=G.porownaj(B,q); czy(r["werdykt"]==ocz,(co,"oczekiwano",ocz,r)); czy(G.porownaj(q,B)["werdykt"]==ocz,(co,"odwrotnie")); czy(any(r[k] for k in r if k not in("werdykt","opis")),(co,"bez wyjaśnienia"))
r=G.porownaj(B,zm(jedna)); czy(len(r["wagi"])==1 and "zmienione 1 z 64" in r["wagi"][0] and "Gemm, wejście 2" in r["wagi"][0],r["wagi"])
q=copy.deepcopy(K["If z wartością z zewnątrz"]); q.graph.node[0].attribute[0].g.node[0].op_type="Sub"; czy(G.porownaj(K["If z wartością z zewnątrz"],q)["werdykt"]=="INNY GRAF","zmiana w gałęzi If"); q=copy.deepcopy(K["funkcja i obca domena"]); q.functions[0].node[0].op_type="Mul"; czy(G.porownaj(K["funkcja i obca domena"],q)["werdykt"]=="INNY GRAF","zmiana w funkcji")
q=copy.deepcopy(K["If z wartością z zewnątrz"]); g=[a for a in q.graph.node[0].attribute if a.name=="else_branch"][0].g; g.initializer[0].raw_data=np.ones(20,np.float32).tobytes(); r=G.porownaj(K["If z wartością z zewnątrz"],q); czy(r["werdykt"]=="RÓŻNICE W ZAPISIE" and "nie używa" in r["zapis"][0],("nieużywana waga w gałęzi If",r))
# 4. ręczna zmiana w tekście zmienia dokładnie to miejsce
t,w=G.do_tekstu(B); q=G.z_tekstu(t.replace("alpha=1.0f","alpha=0.5f"),w); czy(q.graph.node[4].attribute[0].f==.5 and [G.ser(x) for x in q.graph.node[:4]]==[G.ser(x) for x in B.graph.node[:4]],"edycja"); x=np.ones((1,8),np.float32); czy(np.allclose(licz(q,dict(x=x))[0]*2,licz(B,dict(x=x))[0]),"wynik po edycji")
# 5. psucie zapisu: usunięcie, powtórzenie albo zamiana znaku nigdy nie daje po cichu tego samego modelu
cicho=0; odm=inne=0
for k in ("If z wartością z zewnątrz","złośliwe nazwy","atrybuty i metadane","typy danych"):
    t,w=G.do_tekstu(K[k]); wz=G.ser(K[k])
    for _ in range(700):
        i=R.randrange(len(t)-1); u=R.choice([t[:i]+t[i+1:],t[:i]+t[i]+t[i:],t[:i]+R.choice("a0,;=~#@$ {}[]<>\"\n|")+t[i+1:]])
        if u==t: continue
        try: q=G.z_tekstu(u,w); same=G.ser(q)==wz
        except G.Blad: odm+=1; continue
        except Exception as e: czy(False,("nieobsłużony błąd",type(e).__name__,str(e)[:90],t[max(0,i-20):i+20])); continue
        inne+=not same
        if same and "".join(u.split())!="".join(t.split()): cicho+=1; print("CICHO",repr(t[max(0,i-25):i+15]),"→",repr(u[max(0,i-25):i+15]))
czy(cicho==0,("po cichu",cicho))
b=G.Wagi(); b.d.update(w_.d) if w_.d else None; t,w=G.do_tekstu(B); k=next(iter(w.d)); d=w.d[k]; w.d[k]=(d[0],d[1],d[2][:-1]+b"\0"); odmowa(lambda:G.z_tekstu(t,w),"zmieniona waga"); w.d[k]=d; w.d["obca"]=d; odmowa(lambda:G.z_tekstu(t,w),"nieużyta waga")
print("część 1–5:",n,"sprawdzeń",f"{time.time()-t0:.0f} s, zepsutych zapisów: odmowa {odm}, inny model {inne}")
# 6. modele z komputera
import onnx.backend.test.case.node as N
M=[(c.name,lambda c=c:c.model,".") for c in N.collect_testcases(None) if c.model is not None]
for f in [str(Path(onnx.__file__).parent.parent)+"/onnx*"]+sys.argv[1:]: M+=[(p,lambda p=p:G.wczytaj(p),str(Path(p).parent)) for p in glob.glob(f+"/**/*.onnx",recursive=True)]
st=[0,0]; wid=set(); ile=0; bez=0
for k,m,kat in M:
    try: m=m(); s=G.ser(m)
    except Exception as e: czy(False,(k,str(e)[:80])); continue
    if s in wid: continue
    wid.add(s); ile+=1
    try: t,w=G.do_tekstu(m,kat); czy(True,k); czy(G.porownaj(m,m,kat,kat)["werdykt"]=="TEN SAM MODEL",(k,"porównanie")); bez+=" ~" in t or "=~" in t
    except Exception as e: czy(False,(k,type(e).__name__,str(e)[:120])); continue
    if len(m.graph.node)>90: g=G.widok(m).split("\n\nwagi\n")[0].split("\n"); print(f"  {Path(k).name}: {len(m.graph.node)} operacji, {sum(int(np.prod(q.dims)) for q in m.graph.initializer)/1e6:.2f} mln liczb → {len(g)} linii widoku")
print("różnych modeli",ile,"· z fragmentami dosłownymi",bez,"· sprawdzeń",n,"ZGODNE" if not zle else f"NIEZGODNE {zle}",f"{time.time()-t0:.0f} s")
