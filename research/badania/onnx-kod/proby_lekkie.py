"""Oszczędny odczyt musi dawać to samo co zwykły. python proby_lekkie.py [FOLDER_Z_MODELAMI…]   (tylko czyta, pisze do folderu tymczasowego)"""
import sys,tempfile,struct,random; from pathlib import Path; import numpy as np,onnx; from onnx import helper as h,numpy_helper as nh,TensorProto as TP
import graf as G
ile=zle=0
def czy(w,*o):
    global ile,zle; ile+=1
    if not w: zle+=1; print("ŹLE",*o)
def pelny(m):
    q=onnx.ModelProto(); q.CopyFrom(m)
    for t in q.graph.initializer:
        if G.duza(t.raw_data): t.raw_data=G.cale(t.raw_data)
    return q
def proba(p,t,co):
    a=G.wczytaj(p); b=G.lekko(p); n=sum(1 for x in b.graph.initializer if G.duza(x.raw_data)); czy(G.ser(pelny(b))==G.ser(a),co,"odczyt")
    try: ta,wa=G.do_tekstu(a,p.parent)
    except G.Blad: return n
    tb,wb=G.do_tekstu(b,p.parent); czy(ta==tb,co,"tekst"); wa.zapisz(t/"a.st"); wb.zapisz(t/"b.st"); czy((t/"a.st").read_bytes()==(t/"b.st").read_bytes(),co,"plik wag"); m=G.z_tekstu(tb,G.Wagi.wczytaj(t/"b.st"),p.parent); G.zapisz_model(m,t/"n.onnx"); czy((t/"n.onnx").read_bytes()==G.ser(a),co,"zapis modelu")
    czy(G.widok(a)==G.widok(b),co,"widok"); czy(G.porownaj(a,b,p.parent,p.parent)["werdykt"] in("TEN SAM MODEL","RÓŻNICE W ZAPISIE","NIE ROZSTRZYGNIĘTO"),co,"porównanie"); [x.unlink() for x in t.iterdir()]; return n
G.PROG=65; L=0
with tempfile.TemporaryDirectory() as d:
    d=Path(d); t=d/"t"; t.mkdir()
    for k in sys.argv[1:]:
        for p in sorted(Path(k).rglob("*.onnx")): L+=proba(p,t,p.name)
    R=random.Random(1); vi=h.make_tensor_value_info
    for i in range(60):
        T=[nh.from_array(np.random.default_rng(i*9+j).integers(-9,9,R.choice([1,40,64,65,127,128,16383,16384,70000])).astype(R.choice([np.int8,np.float32,np.int64])),f"w{j}") for j in range(R.randint(1,5))]; T.append(TP(name="f",data_type=1,dims=[99],float_data=[.5]*99))
        if R.random()<.5: T.append(h.make_tensor("s",TP.STRING,[1],[b"x"*200]))
        m=h.make_model(h.make_graph([h.make_node("Identity",["w0"],["y"])],"g",[],[vi("y",T[0].data_type,None)],T)); p=d/"m.onnx"; b=m.SerializeToString()
        if i%3==1: b+=b"\xfa\x3f\x03abc"                                            # nieznane pole na końcu
        if i%3==2: g=m.graph.SerializeToString(); m.ClearField("graph"); b=b"\x3a"+G.warint(len(g))+g+m.SerializeToString()   # inna kolejność pól
        p.write_bytes(b); L+=proba(p,t,f"losowy {i}")
        for _ in range(4):                                                        # uszkodzone pliki: ten sam skutek co zwykły odczyt
            q=bytearray(b); k=R.randrange(len(q)); q[k]^=1<<R.randrange(8); q=q[:R.choice([len(q),R.randrange(1,len(q))])]; p.write_bytes(q)
            def f(g):
                try: return G.ser(pelny(g(p)))
                except G.Blad: return "odmowa"
            czy(f(G.lekko)==f(G.wczytaj),"uszkodzony",i)
    m=h.make_model(h.make_graph([h.make_node("Identity",["w"],["y"])],"g",[],[vi("y",1,[99])],[nh.from_array(np.arange(99,dtype=np.float32),"w")])); p=d/"z.onnx"; onnx.save(m,p); a=G.lekko(p); b=bytearray(p.read_bytes()); b[-150]^=1; p.write_bytes(b)
    try: G.zapisz_model(a,d/"x.onnx"); czy(False,"plik zmieniony w trakcie")
    except G.Blad: czy(True)
print("sprawdzeń",ile,"dużych wag",L,"ZGODNE" if not zle else f"NIEZGODNE {zle}")
