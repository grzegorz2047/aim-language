"""ONNX → czytelny tekst grafu + wagi (SafeTensors) i z powrotem, bez żadnej straty. Druga próba, nie część AIM.
python graf.py zapisz MODEL.onnx WYJŚCIE         → WYJŚCIE.graf i WYJŚCIE.safetensors
python graf.py odbuduj WYJŚCIE NOWY.onnx         → model z tych dwóch plików (i osobnych plików wag, jeśli oryginał je miał)
python graf.py widok MODEL.onnx                  → krótki opis dla człowieka
python graf.py porownaj STARY.onnx NOWY.onnx [--json]
Zasada: to, czego zapis nie umie pokazać czytelnie, idzie do tekstu dosłownie po znaku ~. Zapis kończy się dopiero wtedy,
gdy odbudowany model ma te same pola co oryginał. Nic nie jest uruchamiane, a dane spoza folderu modelu są odrzucane."""
import base64,collections,contextlib,hashlib,json,mmap,os,re,struct,sys
from pathlib import Path
import numpy as np, onnx
from onnx import numpy_helper as nh
TP=onnx.TensorProto; A=onnx.AttributeProto
SKR={"FLOAT":"f32","DOUBLE":"f64","FLOAT16":"f16","BFLOAT16":"bf16","INT8":"i8","INT16":"i16","INT32":"i32","INT64":"i64","UINT8":"u8","UINT16":"u16","UINT32":"u32","UINT64":"u64","BOOL":"bool","STRING":"str"}
DT={v:SKR.get(k,k.lower()) for k,v in TP.DataType.items()}; TD={v:k for k,v in DT.items()}
NP=dict(f32=np.float32,f64=np.float64,i8=np.int8,i16=np.int16,i32=np.int32,i64=np.int64,u8=np.uint8,u16=np.uint16,u32=np.uint32,u64=np.uint64,bool=np.bool_)
ST=dict(f32="F32",f64="F64",f16="F16",bf16="BF16",i8="I8",i16="I16",i32="I32",i64="I64",u8="U8",u16="U16",u32="U32",u64="U64",bool="BOOL"); BAJTY=dict(f32=4,f64=8,f16=2,bf16=2,i8=1,i16=2,i32=4,i64=8,u8=1,u16=2,u32=4,u64=8,bool=1)
class Blad(ValueError): pass
def ser(m): return m.SerializeToString(deterministic=True)
def b64(b):
    if LOS in b: raise Blad("Waga poza główną listą nie została wczytana.")     # znacznik nie może trafić do opisu
    return base64.urlsafe_b64encode(b).decode().rstrip("=")
def z64(s):
    try: return base64.b64decode(s+"="*(-len(s)%4),altchars=b"-_",validate=True)
    except ValueError: raise Blad("Uszkodzony zapis dosłowny.")
def napis(s): return json.dumps(s,ensure_ascii=False).replace("«","\\u00ab").replace("»","\\u00bb").replace("\u2028","\\u2028").replace("\u2029","\\u2029").replace("\x85","\\u0085")
def nz(s): return s if re.fullmatch(r"[A-Za-z0-9_/][A-Za-z0-9_/.:+-]*",s) else napis(s)
def rozpakuj(k,b):
    q=k()
    try: q.ParseFromString(b)
    except Exception: raise Blad("Uszkodzony zapis dosłowny.")
    return q
def reszta(m,znane):                                                           # pola, których czytelny zapis nie pokazał
    r=type(m)(); r.CopyFrom(m)
    for k in znane: r.ClearField(k)
    b=ser(r); return " ~"+b64(b) if b else ""
def pokazane(m,*pola): return [k for k in pola if getattr(m,k)]                # puste, ale jawnie ustawione pole zostaje w reszcie
def f32(x):
    b=struct.pack("<f",x); y=np.frombuffer(b,"<f4")[0]
    return repr(float(str(y)))+"f" if np.isfinite(y) else ("inff" if y>0 else "-inff") if np.isinf(y) else None
def z_f32(s):
    if not re.fullmatch(r"-?(?:inf|\d+(?:\.\d+)?(?:e[+-]?\d+)?)f",s): raise Blad(f"Oczekiwano liczby f32, jest {s}.")
    v=float(np.float32(s[:-1]))
    if f32(v)!=s: raise Blad(f"Zapisz liczbę {s} jako {f32(v)}.")                  # jeden zapis jednej liczby
    return v
def z_f64(s):
    if repr(float(s))!=s: raise Blad(f"Zapisz liczbę {s} jako {float(s)!r}.")
    return float(s)
def typ_txt(t):
    k=t.WhichOneof("value")
    if k in("tensor_type","sparse_tensor_type"):
        x=getattr(t,k); w=("rzadki " if k[0]=="s" else "")+DT.get(x.elem_type,"typ%d"%x.elem_type)
        return w+("["+", ".join(str(d.dim_value) if d.WhichOneof("value")=="dim_value" else "$"+nz(d.dim_param) if d.WhichOneof("value")=="dim_param" else "?" for d in x.shape.dim)+"]" if x.HasField("shape") else "[*]")
    if k in("sequence_type","optional_type"): return k.split("_")[0]+"("+typ_txt(getattr(t,k).elem_type)+")"
    if k=="map_type": return f"map({DT.get(t.map_type.key_type)}, {typ_txt(t.map_type.value_type)})"
    return "bez_typu"
def typ(t):                                                                    # czytelnie, a gdy to nie wystarcza, dodatkowo dosłownie
    s=typ_txt(t)
    try: ok=ser(Czyt(s).typ())==ser(t)
    except Blad: ok=False
    return s if ok else s+" ~"+b64(ser(t))
# Duże wagi zostają w pliku. W pamięci stoi za nie znacznik z losowym początkiem, skrótem i długością treści,
# więc równe treści mają równe znaczniki, a zwykłe dane nie mogą go udawać.
PROG=1<<16; LOS=b"graf-waga"+os.urandom(23); DUZE={}
def duza(b): return DUZE.get(b) if len(b)==72 and b[:32]==LOS else None
def dlug(b): return struct.unpack("<Q",b[64:])[0] if duza(b) else len(b)
def skr(b): return b[32:64].hex() if duza(b) else hashlib.sha256(b).hexdigest()
def kawalki(b):                                                                # treść po kawałku, z kontrolą, czy plik się nie zmienił
    q=duza(b)
    if not q: yield b; return
    p,o,_=q; n=dlug(b); h=hashlib.sha256()
    with open(p,"rb") as f:
        f.seek(o)
        while n:
            x=f.read(min(n,1<<20))
            if not x: break
            h.update(x); n-=len(x); yield x
    if n or h.digest()!=b[32:64]: raise Blad(f"Plik {Path(p).name} zmienił się w czasie pracy.")
def cale(b): return b"".join(kawalki(b)) if duza(b) else b
def pelny(t):
    if not duza(t.raw_data): return t
    q=TP(); q.CopyFrom(t); q.raw_data=cale(t.raw_data); return q
def stan(p): q=os.stat(p); return q.st_size,q.st_mtime_ns
def znacznik(p,o,n,x):
    h=hashlib.sha256(); [h.update(x[i:min(i+(1<<20),o+n)]) for i in range(o,o+n,1<<20)]
    b=LOS+h.digest()+struct.pack("<Q",n); DUZE[b]=(str(p),o,stan(p)); return b
def warint(n):
    o=b""
    while n>127: o+=bytes([n&127|128]); n>>=7
    return o+bytes([n])
def pola(x,a,kon,gl=0):                                                         # pola protobuf: numer, rodzaj, początek pola, początek treści, koniec
    def w(i,ile):
        v=k=0
        while True:
            if i>=kon or k>=7*ile: raise Blad("Uszkodzony plik ONNX.")
            c=x[i]; v|=(c&127)<<k; i+=1; k+=7
            if c<128: return v,i
    def tag(i):                                                                 # czytnik ONNX przyjmuje numer pola i długość do 5 bajtów
        t,i=w(i,5)
        if not 0<t>>3<1<<29: raise Blad("Uszkodzony plik ONNX.")
        return t,i
    def tresc_pola(r,i,nr,gl):
        if r==0: return w(i,10)[1]
        if r==1: return i+8
        if r==5: return i+4
        if r==2:
            n,i=w(i,5)
            if n>=1<<31: raise Blad("Uszkodzony plik ONNX.")
            return i+n
        if r!=3 or gl>50: raise Blad("Nieobsługiwany zapis pliku ONNX.")
        while True:                                                             # grupa: pola aż do jej końca
            t,i=tag(i)
            if t&7==4:
                if t>>3!=nr: raise Blad("Uszkodzony plik ONNX.")
                return i
            i=tresc_pola(t&7,i,t>>3,gl+1)
            if i>kon: raise Blad("Uszkodzony plik ONNX.")
    while a<kon:
        t,i=tag(a); e=tresc_pola(t&7,i,t>>3,0); j=w(i,5)[1] if t&7==2 else i
        if e>kon: raise Blad("Uszkodzony plik ONNX.")
        yield t>>3,t&7,a,j,e; a=e
def lekko(p):
    """Jak wczytaj, ale wagi od 64 KB zostają na dysku. Pamięć zależy od budowy sieci, nie od rozmiaru wag."""
    p=Path(p).resolve()
    if p.stat().st_size<=PROG: return wczytaj(p)
    with open(p,"rb") as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as x:
        def t(a,e):
            F=[q for q in pola(x,a,e)]; R=[q for q in F if q[0]==9]
            # przy powtórzonym polu liczy się ostatnie. Inne pola z danymi albo dane w osobnym pliku: czytamy zwyczajnie
            if not R or any(q[1]!=2 for q in R) or R[-1][4]-R[-1][3]<PROG or any(q[0] in(4,5,6,7,10,11,13) or q[0]==14 and x[q[3]:q[4]]!=b"\0" for q in F): return x[a:e]
            b=znacznik(p,R[-1][3],R[-1][4]-R[-1][3],x); return b"".join(b"\x4a"+warint(len(b))+b if q is R[-1] else x[q[2]:q[4]] for q in F if q[0]!=9 or q is R[-1])
        def czesci(a,e,nr,f):
            o=[]
            for k,r,i,j,kon in pola(x,a,e):
                if k==nr and r==2: b=f(j,kon); o.append(warint(nr<<3|2)+warint(len(b))+b)
                else: o.append(x[i:kon])
            return b"".join(o)
        try: b=czesci(0,len(x),7,lambda a,e:czesci(a,e,5,t))
        except Blad: b=None                                                     # nietypowy zapis: zwykły odczyt powie, czy plik jest poprawny
    return wczytaj(p) if b is None else z_bajtow(b)
@contextlib.contextmanager
def nowy_plik(p):                                                              # po błędzie nie zostaje nadpisany do połowy plik
    f=open(p,"xb")
    try:
        with f: yield f
    except BaseException: Path(p).unlink(missing_ok=True); raise
def zapisz_model(m,p):                                                         # to samo co ser(m), ale duże wagi idą prosto z pliku do pliku
    b=ser(m); C=[]
    if b.count(LOS)!=sum(1 for t in m.graph.initializer if duza(t.raw_data)): raise Blad("Waga poza główną listą nie została wczytana.")
    if any(duza(t.raw_data) for t in m.graph.initializer):
        for k,r,i,j,e in pola(b,0,len(b)):
            if k!=7: C.append(b[i:e]); continue
            G=[]
            for k2,r2,i2,j2,e2 in pola(b,j,e):
                R=[q for q in pola(b,j2,e2) if q[0]==9] if k2==5 else []
                if not R or not duza(b[R[0][3]:R[0][4]]): G.append(b[i2:e2]); continue
                _,_,i3,j3,e3=R[0]; w=b[j3:e3]; g=b[j2:i3]+b"\x4a"+warint(dlug(w)); G+=[b"\x2a"+warint(len(g)+dlug(w)+e2-e3)+g,w,b[e3:e2]]
            C+=[b"\x3a"+warint(sum(map(dlug,G)))]+G
    else: C=[b]
    if sum(map(dlug,C))>=1<<31: raise Blad("Model ma ponad 2 GB, a taki plik ONNX musi mieć wagi osobno.")
    with nowy_plik(p) as f:
        for c in C:
            for x in kawalki(c): f.write(x)
class Wagi:                                                                    # SafeTensors zapisany wprost, bo numpy nie zna bf16
    def __init__(s): s.d=collections.OrderedDict()
    def dodaj(s,n,dt,dims,b):
        k=n or "bez_nazwy"; i=2
        while k in s.d or k=="__metadata__": k=f"{n}#{i}"; i+=1
        s.d[k]=(dt,dims,b); return k
    def zapisz(s,p):
        h={}; o=0
        for k,(dt,dims,b) in s.d.items(): h[k]=dict(dtype=dt,shape=dims,data_offsets=[o,o+dlug(b)]); o+=dlug(b)
        j=json.dumps(h,ensure_ascii=False,separators=(",",":")).encode(); j+=b" "*(-len(j)%8)
        with nowy_plik(p) as f:
            f.write(struct.pack("<Q",len(j))+j)
            for _,_,b in s.d.values():
                for x in kawalki(b): f.write(x)
    @staticmethod
    def wczytaj(p):
        w=Wagi(); p=Path(p).resolve()
        try:
            with open(p,"rb") as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as x:
                n=struct.unpack("<Q",x[:8])[0]
                if 8+n>len(x): raise ValueError("ucięty nagłówek")
                for k,v in json.loads(x[8:8+n]).items():
                    if k=="__metadata__": continue
                    a,e=v["data_offsets"]
                    if not 0<=a<=e<=len(x)-8-n: raise ValueError(f"zły zakres {k}")
                    w.d[k]=(v["dtype"],v["shape"],x[8+n+a:8+n+e] if e-a<PROG else znacznik(p,8+n+a,e-a,x))
        except (ValueError,KeyError,TypeError,AttributeError,RecursionError,struct.error) as e: raise Blad(f"Niepoprawny plik wag {p.name} ({e}).")
        return w
DANE=("raw_data","float_data","int32_data","string_data","int64_data","double_data","uint64_data")
def plik_danych(t,kat):
    e={x.key:x.value for x in t.external_data}; p=Path(kat)/e.get("location","")
    try: p.resolve(strict=True).relative_to(Path(kat).resolve(strict=True)); ok=p.is_file() and int(e.get("offset","0"))>=0 and int(e.get("length","0"))>=0
    except (ValueError,OSError): ok=False
    if not ok: raise Blad(f"Dane {t.name} wskazują plik spoza folderu modelu albo brakujący ({e.get('location')}).")
    return p,int(e.get("offset","0")),int(e.get("length") or 0) if int(e.get("length") or 0) or 0 in t.dims else None   # długość 0 znaczy w praktyce „nie podano”
def bajty(t):                                                                  # ile bajtów zajmują dane tego typu i kształtu
    d=DT.get(t.data_type); n=int(np.prod(t.dims,dtype=object)) if t.dims else 1
    return n*BAJTY[d] if d in BAJTY else n if (d or "").startswith("float8") else (n+1)//2 if d in("int4","uint4","float4e2m1") else (n+3)//4 if d in("int2","uint2") else None
def skrot_zewn(t,kat):
    p,o,n=plik_danych(t,kat); h=hashlib.sha256()
    if n is None: n=bajty(t)                                                    # bez podanej długości programy czytają tyle, ile wynika z kształtu
    with open(p,"rb") as f:
        f.seek(o); zost=n if n is not None else p.stat().st_size-o
        if o>p.stat().st_size: raise Blad(f"Początek danych {t.name} leży za końcem pliku {p.name}.")
        while zost>0:
            b=f.read(min(zost,1<<20))
            if not b: raise Blad(f"Za krótki plik danych {p.name}.")
            h.update(b); zost-=len(b)
    return h.hexdigest()
class Pisz:
    def __init__(s,kat): s.w=Wagi(); s.kat=kat; s.L=[]
    def tensor(s,t,nazwa=True):
        d=DT.get(t.data_type,"typ%d"%t.data_type); g=f"{d}[{', '.join(map(str,t.dims))}]"; zn=["dims"]+pokazane(t,"data_type")+(["name"] if t.name or nazwa else []); kon=(" #"+nz(t.name) if nazwa and t.HasField("name") else "")
        if t.data_location==TP.EXTERNAL and t.external_data: return f"<{g} zewn "+", ".join(f"{napis(e.key)}={napis(e.value)}" for e in t.external_data)+f" sha256:{skrot_zewn(t,s.kat)}{reszta(t,zn+['external_data','data_location'])}{kon}>"
        ile=int(np.prod(t.dims,dtype=object)) if t.dims else 1
        if d in NP and 0<=ile<=8:                                                # krótkie stałe wprost w tekście
            try:
                a=nh.to_array(t).reshape(-1)
                if a.size==ile:
                    e=[str(bool(x)).lower() if d=="bool" else str(int(x)) if d[0] in "iu" else (f32(x) if d=="f32" else repr(float(x))) for x in a]
                    if None not in e:
                        for zn2,war in (("raw_data",";"),(next((k for k in DANE[1:] if getattr(t,k)),""),"'")):
                            if not zn2: continue
                            r=reszta(t,zn+[zn2]); x=f"<{g}{war} {', '.join(e)}{r}{kon}>"
                            try: y=Czyt(x).tensor()
                            except Blad: continue
                            if not nazwa: y.name=t.name
                            if ser(y)==ser(t): return x
            except (ValueError,TypeError,OverflowError): pass
        uz=[k for k in DANE if getattr(t,k)]
        if not uz: return f"<{g} pusty{reszta(t,zn)}{kon}>"
        if uz==["raw_data"]:
            b=t.raw_data; ok=d in ST and all(x>=0 for x in t.dims) and dlug(b)==ile*BAJTY[d]; k=s.w.dodaj(t.name,ST[d] if ok else "U8",list(t.dims) if ok else [dlug(b)],b); rodz="waga"
        else:
            q=TP()
            for x in uz:
                if x=="raw_data": q.raw_data=cale(t.raw_data)
                else: getattr(q,x).extend(getattr(t,x))
            b=ser(q); k=s.w.dodaj(t.name,"U8",[len(b)],b); rodz="pola"
        return f"<{g} {rodz} {nz(k)} sha256:{skr(b)}{reszta(t,zn+uz)}{kon}>"
    def atr(s,a,w):
        n=nz(a.name)+"="; T=a.type; v=None; ile=len(s.w.d)
        if a.ref_attr_name: v=f"${nz(a.ref_attr_name)} typ{T}"
        elif T==A.INT: v=str(a.i)
        elif T==A.FLOAT: v=f32(a.f)
        elif T==A.STRING:
            try: v=napis(a.s.decode())
            except UnicodeDecodeError: pass
        elif T==A.INTS: v="["+", ".join(map(str,a.ints))+"]" if a.ints else "ints[]"
        elif T==A.FLOATS: e=[f32(x) for x in a.floats]; v=None if None in e else "["+", ".join(e)+"]" if e else "floats[]"
        elif T==A.STRINGS:
            try: v="["+", ".join(napis(x.decode()) for x in a.strings)+"]" if a.strings else "strings[]"
            except UnicodeDecodeError: pass
        elif T==A.TENSOR: v=s.tensor(a.t)
        elif T==A.GRAPH: v="{\n"+"\n".join(s.graf(a.g,w+"    "))+f"\n{w}}}"
        elif T==A.TYPE_PROTO: v="typ "+typ(a.tp)
        if v is not None:
            pole={A.INT:"i",A.FLOAT:"f",A.STRING:"s",A.INTS:"ints",A.FLOATS:"floats",A.STRINGS:"strings",A.TENSOR:"t",A.GRAPH:"g",A.TYPE_PROTO:"tp"}.get(T); r=type(a)(); r.CopyFrom(a)
            for k in ["type"]+(["name"] if a.name else [])+(["ref_attr_name"] if a.ref_attr_name else [pole]): r.ClearField(k)
            if not a.ref_attr_name and T in(A.INT,A.FLOAT,A.STRING,A.TENSOR,A.GRAPH,A.TYPE_PROTO) and not a.HasField(pole): v=None
            elif not ser(r): return n+v
        while len(s.w.d)>ile: s.w.d.popitem()                                   # wagi z tego atrybutu są już w zapisie dosłownym
        return n+"~"+b64(ser(a))                                               # rzadkie rodzaje atrybutów dosłownie
    def wezel(s,n,w):
        at=", ".join(s.atr(a,w) for a in n.attribute); zn=["input","output","attribute","domain","overload","name"]+pokazane(n,"op_type")
        return w+f"{', '.join(map(nz,n.output))} = {nz(n.op_type)}({', '.join(map(nz,n.input))}{'; '+at if at else ''})"+"".join(" "+z+nz(getattr(n,k)) for z,k in (("@","domain"),("%","overload"),("#","name")) if n.HasField(k))+reszta(n,zn)
    def wart(s,slowo,v,w): return f"{w}.{slowo} {nz(v.name)}"+(" "+typ(v.type) if v.HasField("type") else "")+reszta_po(v,pokazane(v,"name")+["type"])
    def graf(s,g,w):
        L=[w+f".graf {nz(g.name)}"+reszta(g,pokazane(g,"name")+["node","initializer","input","output","value_info"])]
        L+=[s.wart("wejscie",v,w) for v in g.input]+[s.wart("wyjscie",v,w) for v in g.output]
        W=[]; 
        for n in g.node: W+=s.wezel(n,w).split("\n") if any(a.type in(A.GRAPH,) for a in n.attribute) else [s.wezel(n,w)]
        L+=zwin(W) if not w else W
        L+=[f"{w}.waga {nz(t.name)} {s.tensor(t,False)}"+(" !" if not t.name and t.HasField("name") else "") for t in g.initializer]
        K=[s.wart("ksztalt",v,w) for v in g.value_info]; return L+(zwin(K) if not w else K)
    def model(s,m):
        s.L=["graf-onnx 1",".model"+(f" {m.ir_version}" if m.HasField("ir_version") else "")+reszta(m,["ir_version","opset_import","graph","functions","metadata_props"]+pokazane(m,"producer_name","producer_version"))]
        if m.producer_name or m.producer_version: s.L.append(f".program {napis(m.producer_name)} {napis(m.producer_version)}")
        s.L+=[".opset "+(napis(o.domain)+" " if o.HasField("domain") else "")+(str(o.version) if o.HasField("version") else "")+reszta(o,["domain","version"]) for o in m.opset_import]
        s.L+=[f".opis {napis(p.key)} {napis(p.value)}"+reszta(p,pokazane(p,"key","value")) for p in m.metadata_props]
        for f in m.functions:
            s.L.append(f".funkcja {nz(f.name)}({', '.join(map(nz,f.input))}) -> ({', '.join(map(nz,f.output))})"+reszta(f,pokazane(f,"name")+["input","output","node"])+" {"); [s.L.extend(s.wezel(n,"    ").split("\n")) for n in f.node]; s.L.append("}")
        if m.HasField("graph"): s.L+=s.graf(m.graph,"")
        return "\n".join(s.L)+"\n"
def reszta_po(v,zn): r=reszta(v,zn); return " |"+r if r else ""
def zwin(L):                                                                   # warstwa po warstwie: te same linie z innymi numerami
    O=[]; stos=[L]; praca=[3e9]
    while stos:
        q=stos.pop()
        if isinstance(q,tuple): O+=q[0]; continue
        r=zwin1(q,praca)
        if r is None: O+=q
        else: stos+=[r[2],(r[1],),r[0]]
    return O
def zwin1(L,praca):                                                            # najdłuższe powtórzenie: (przed, blok, po) albo None
    if len(L)<6 or praca[0]<=0: return None                                     # składanie skraca opis, ale nie jest konieczne
    cz=[re.split(r"(\d+)",x) for x in L]; sl={}; s=np.array([sl.setdefault(tuple(c[::2]),len(sl)) for c in cz]); n=len(s); naj=(0,); praca[0]-=n*min(n//2,1500)
    for d in range(1,min(n//2,1500)+1):
        r=np.concatenate(([0],(s[:-d]==s[d:]).astype(np.int8),[0])); z=np.flatnonzero(np.diff(r))
        if not len(z): continue
        p,k=z[::2],z[1::2]; il=(k-p)//d; i=int(np.argmax(il)); ile=min(int(il[i])+1,100000); q=(ile-1)*d-3
        if il[i]>=1 and q>naj[0]: naj=(q,int(p[i]),d,ile)
    if naj[0]<3: return None
    _,p,d,ile=naj; blok=[]; listy=[]; nazwy={}
    for a in range(d):
        t=[cz[p+k*d+a] for k in range(ile)]; o=t[0][0]
        for j in range(1,len(t[0]),2):
            v=[x[j] for x in t]
            if len(set(v))==1: o+=v[0]
            else:
                q=[int(x) if len(x)<19 else -1 for x in v]; kr=q[1]-q[0]
                if min(q)>=0 and all(str(b)==c and b==q[0]+kr*i for i,(b,c) in enumerate(zip(q,v))): o+="«i"+(f"*{kr}" if kr!=1 else "")+(f"+{q[0]}" if q[0] else "")+"»"
                else:
                    k=tuple(v)
                    if k not in nazwy: nazwy[k]=f"n{len(nazwy)+1}"; listy.append(f"{nazwy[k]}={','.join(v)}")
                    o+=f"«{nazwy[k]}»"
            o+=t[0][j+1]
        blok.append("  "+o)
    return L[:p],[" ".join([f".powtorz {ile}"]+listy)]+blok+[".koniec"],L[p+d*ile:]
def rozwin(txt):
    O=[]; L=txt.split("\n"); i=0
    while i<len(L):
        if not L[i].startswith(".powtorz "): O.append(L[i]); i+=1; continue
        g=L[i].split(" "); 
        try: ile=int(g[1]); li={x.split("=")[0]:x.split("=")[1].split(",") for x in g[2:]}; k=L.index(".koniec",i)
        except (ValueError,IndexError): raise Blad("Niepoprawne powtórzenie.")
        if not 1<=ile<=100000 or any(len(v)!=ile for v in li.values()): raise Blad("Niezgodna liczba powtórzeń.")
        def daj(m,j):
            w=m[1]
            if w in li: return li[w][j]
            q=re.fullmatch(r"i(?:\*(-?\d+))?(?:\+(\d+))?",w)
            if not q: raise Blad(f"Nieznane pole powtórzenia {w}.")
            return str(j*int(q[1] or 1)+int(q[2] or 0))
        for j in range(ile):
            for x in L[i+1:k]:
                if not x.startswith("  "): raise Blad("Linia powtórzenia musi zaczynać się od dwóch spacji.")
                O.append(re.sub("«([^»]*)»",lambda m:daj(m,j),x[2:]))
        i=k+1
    return "\n".join(O)
TOK=re.compile(r'[ \t]+|(\n)|("(?:[^"\\\n]|\\.)*")|(->|[(),;=\[\]<>{}|!\']|\$)|([^\s(),;=\[\]<>{}|!\'"$«»]+)')
class Czyt:
    def __init__(s,txt,wagi=None,kat=None):
        s.t=[]; s.p=0; s.w=wagi; s.kat=kat; s.uz=set(); i=0
        while i<len(txt):
            m=TOK.match(txt,i)
            if not m: raise Blad(f"Nieznany znak {txt[i:i+12]!r}.")
            i=m.end()
            if m.lastindex: s.t.append((m.lastindex,m[m.lastindex]))
        s.t.append((0,""))
    def jest(s,*x): return s.t[s.p][0] in(1,3) and s.t[s.p][1] in x
    def zj(s,x):
        if not s.jest(x): raise Blad(f"Oczekiwano {x!r}, jest {s.t[s.p][1]!r} po {' '.join(q[1] for q in s.t[max(0,s.p-6):s.p])!r}.")
        s.p+=1
    def opc(s,x):
        if s.jest(x): s.p+=1; return True
        return False
    def slowo(s,zn=None):                                                      # słowo z początkowym znacznikiem, np. @ # ~
        k,v=s.t[s.p]
        if k!=4 or zn and not v.startswith(zn): raise Blad(f"Oczekiwano słowa {zn or ''}, jest {v!r}.")
        s.p+=1; return v
    def ma(s,zn): return s.t[s.p][0]==4 and s.t[s.p][1].startswith(zn)
    def dokl(s,x):
        if s.t[s.p]==(4,x): s.p+=1; return True
        return False
    def nap(s):
        k,v=s.t[s.p]
        if k!=2: raise Blad(f"Oczekiwano napisu, jest {v!r}.")
        s.p+=1
        try: return json.loads(v)
        except ValueError: raise Blad("Niepoprawny napis.")
    def naz(s):
        k,v=s.t[s.p]
        if k==2: return s.nap()
        if k!=4 or nz(v)!=v: raise Blad(f"Oczekiwano nazwy, jest {v!r}.")
        s.p+=1; return v
    def po(s,zn):                                                              # znacznik i nazwa, także w cudzysłowie
        k,v=s.t[s.p]
        if k!=4 or v[0]!=zn: return None
        if v==zn: s.p+=1; return s.nap()
        s.p+=1
        if nz(v[1:])!=v[1:]: raise Blad(f"Niepoprawna nazwa {v}.")
        return v[1:]
    def lic(s):
        v=s.slowo()
        if not re.fullmatch(r"-?(?:0|[1-9]\d*)",v): raise Blad(f"Oczekiwano liczby, jest {v!r}.")
        return int(v)
    def lista(s,f,kon):
        o=[]
        while not s.jest(*kon):
            if o: s.zj(",")
            o.append(f())
        return o
    def res(s,m):
        if s.ma("~"):
            m.MergeFrom(rozpakuj(type(m),z64(s.slowo()[1:])))
    def typ_wart(s):
        v=s.slowo()
        if re.fullmatch(r"typ\d+",v): return int(v[3:])
        if v not in TD: raise Blad(f"Nieznany typ {v}.")
        return TD[v]
    def typ(s):
        t=onnx.TypeProto(); v=s.slowo()
        if v in("sequence","optional"): s.zj("("); getattr(t,v+"_type").elem_type.CopyFrom(s.typ()); s.zj(")")
        elif v=="map": s.zj("("); t.map_type.key_type=s.typ_wart(); s.zj(","); t.map_type.value_type.CopyFrom(s.typ()); s.zj(")")
        elif v!="bez_typu":
            x=t.sparse_tensor_type if v=="rzadki" else t.tensor_type
            if v!="rzadki": s.p-=1
            x.elem_type=s.typ_wart(); s.zj("[")
            if s.dokl("*"): pass
            else:
                x.shape.SetInParent()
                while not s.jest("]"):
                    if len(x.shape.dim): s.zj(",")
                    d=x.shape.dim.add()
                    if s.opc("$"): d.dim_param=s.naz()
                    elif s.dokl("?"): pass
                    else: d.dim_value=s.lic()
            s.zj("]")
        if s.ma("~"):
            q=rozpakuj(onnx.TypeProto,z64(s.slowo()[1:]))
            if typ_txt(q)!=typ_txt(t): raise Blad(f"Typ {typ_txt(t)} nie zgadza się z zapisem dosłownym po ~ ({typ_txt(q)}).")
            return q
        return t
    def tensor(s):
        s.zj("<"); t=TP(); dt=s.typ_wart(); d=DT.get(dt)
        if dt: t.data_type=dt
        s.zj("["); t.dims.extend(s.lista(s.lic,"]")); s.zj("]"); L=False
        if s.jest(";","'"):
            raw=s.jest(";"); s.p+=1; L=True; v=[]
            while not s.jest(">") and not s.ma("~") and not s.ma("#"): 
                if v: s.zj(",")
                v.append(s.slowo())
            try: a=np.array([{"true":True,"false":False}[x] if d=="bool" else z_f32(x) if d=="f32" else z_f64(x) if d=="f64" else int(x) for x in v],NP[d])
            except (KeyError,ValueError,OverflowError) as e: raise Blad(f"Niepoprawne wartości {d}: {e}")
            if a.size!=int(np.prod(t.dims,dtype=object) if t.dims else 1): raise Blad("Liczba wartości nie pasuje do kształtu.")
            if raw: t.raw_data=a.tobytes()
            else: getattr(t,{"f32":"float_data","f64":"double_data","i64":"int64_data","u64":"uint64_data","u32":"uint64_data"}.get(d,"int32_data")).extend(a.tolist())
        elif s.dokl("zewn"):
            while not s.ma("sha256:"):
                if len(t.external_data): s.zj(",")
                e=t.external_data.add(); e.key=s.nap(); s.zj("="); e.value=s.nap()
            t.data_location=TP.EXTERNAL; h=s.slowo()[7:]
            if s.kat is not None and skrot_zewn(t,s.kat)!=h: raise Blad("Zmieniony zewnętrzny plik wag.")
        elif s.dokl("pusty"): pass
        else:
            r=s.slowo()
            if r not in("waga","pola"): raise Blad(f"Nieznany zapis tensora {r}.")
            k=s.naz(); h=s.slowo("sha256:")[7:]
            if s.w is None or k not in s.w.d: raise Blad(f"Brak wagi {k}.")
            wd,wk,b=s.w.d[k]; s.uz.add(k)
            if skr(b)!=h: raise Blad(f"Waga {k} ma inną treść niż w opisie.")
            if r=="waga":
                if wd!="U8" and (wd!=ST.get(d) or wk!=list(t.dims)): raise Blad(f"Waga {k} ma inny typ albo kształt niż w opisie.")
                t.raw_data=b
            else: t.MergeFrom(rozpakuj(TP,cale(b)))
        s.res(t); n=s.po("#")
        if n is not None: t.name=n
        s.zj(">"); return t
    def atr(s):
        a=A(); n=s.naz(); s.zj("=")
        if s.ma("~"):
            a=rozpakuj(A,z64(s.slowo()[1:]))
            if a.name!=n: raise Blad("Nazwa atrybutu różni się od zapisu dosłownego.")
            return a
        if n: a.name=n
        def pusta(t): s.zj("["); s.zj("]"); a.type=t
        if s.opc("$"):
            a.ref_attr_name=s.naz(); q=s.slowo("typ")[3:]
            if not re.fullmatch(r"\d{1,2}",q): raise Blad("Niepoprawny typ odwołania.")
            a.type=int(q); return a
        if s.jest("<"): a.type=A.TENSOR; a.t.CopyFrom(s.tensor())
        elif s.opc("{"): a.type=A.GRAPH; s.zj("\n"); a.g.CopyFrom(s.graf()); s.zj("}")
        elif s.t[s.p][0]==2: a.type=A.STRING; a.s=s.nap().encode()
        elif s.dokl("typ"): a.type=A.TYPE_PROTO; a.tp.CopyFrom(s.typ())
        elif s.t[s.p][1] in("ints","floats","strings"): pusta(dict(ints=A.INTS,floats=A.FLOATS,strings=A.STRINGS)[s.slowo()])
        elif s.opc("["):
            if s.t[s.p][0]==2: a.type=A.STRINGS; a.strings.extend(x.encode() for x in s.lista(s.nap,"]"))
            elif s.t[s.p][1].endswith("f"): a.type=A.FLOATS; a.floats.extend(z_f32(x) for x in s.lista(s.slowo,"]"))
            else: a.type=A.INTS; a.ints.extend(s.lista(s.lic,"]"))
            if not (a.ints or a.floats or a.strings): raise Blad("Pusta lista bez typu.")
            s.zj("]")
        elif s.t[s.p][1].endswith("f"): a.type=A.FLOAT; a.f=z_f32(s.slowo())
        else: a.type=A.INT; a.i=s.lic()
        return a
    def wezel(s):
        n=onnx.NodeProto(); n.output.extend(s.lista(s.naz,"=")); s.zj("="); o=s.naz()
        if o: n.op_type=o
        s.zj("("); n.input.extend(s.lista(s.naz,(";",")")))
        if s.opc(";"): n.attribute.extend(s.lista(s.atr,")"))
        s.zj(")")
        for zn,k in (("@","domain"),("%","overload"),("#","name")):
            v=s.po(zn)
            if v is not None: setattr(n,k,v)
        s.res(n); return n
    def wart(s):
        v=onnx.ValueInfoProto(); n=s.naz()
        if n: v.name=n
        if not s.jest("\n","|"): v.type.CopyFrom(s.typ())
        if s.opc("|"): s.res(v)
        return v
    def graf(s):
        g=onnx.GraphProto()
        if s.slowo()!=".graf": raise Blad("Oczekiwano .graf")
        n=s.naz()
        if n: g.name=n
        s.res(g); s.zj("\n")
        while s.t[s.p][0] and not s.jest("}"):
            k=s.t[s.p][1] if s.t[s.p][0]==4 else ""
            if k in(".wejscie",".wyjscie",".ksztalt"): s.p+=1; dict(zip((".wejscie",".wyjscie",".ksztalt"),(g.input,g.output,g.value_info)))[k].append(s.wart())
            elif k==".waga":
                s.p+=1; n=s.naz(); t=s.tensor(); g.initializer.append(t)
                if n or s.opc("!"): g.initializer[-1].name=n
            elif k[:1]==".": raise Blad(f"Nieznana linia {k}.")
            else: g.node.append(s.wezel())
            s.zj("\n")
        return g
    def model(s):
        if s.slowo()!="graf-onnx" or s.lic()!=1: raise Blad("To nie jest opis grafu w wersji 1.")
        s.zj("\n"); m=onnx.ModelProto()
        if s.slowo()!=".model": raise Blad("Oczekiwano .model")
        s.jest("\n") or s.ma("~") or setattr(m,"ir_version",s.lic()); s.res(m); s.zj("\n")
        while s.t[s.p][0]:
            k=s.t[s.p][1]
            if k==".graf": m.graph.CopyFrom(s.graf()); break
            s.p+=1
            if k==".program":
                a,b=s.nap(),s.nap()
                if a: m.producer_name=a
                if b: m.producer_version=b
            elif k==".opset":
                o=m.opset_import.add()
                if s.t[s.p][0]==2: o.domain=s.nap()
                s.jest("\n") or s.ma("~") or setattr(o,"version",s.lic()); s.res(o)
            elif k==".opis":
                p=m.metadata_props.add(); a,b=s.nap(),s.nap()
                if a: p.key=a
                if b: p.value=b
                s.res(p)
            elif k==".funkcja":
                f=m.functions.add(); n=s.naz()
                if n: f.name=n
                s.zj("("); f.input.extend(s.lista(s.naz,")")); s.zj(")"); s.zj("->"); s.zj("("); f.output.extend(s.lista(s.naz,")")); s.zj(")"); s.res(f); s.zj("{"); s.zj("\n")
                while not s.jest("}"): f.node.append(s.wezel()); s.zj("\n")
                s.zj("}")
            else: raise Blad(f"Nieznana linia {k}.")
            s.zj("\n")
        if s.t[s.p][0]: raise Blad("Dodatkowa treść po grafie.")
        if s.w is not None and s.uz!=set(s.w.d): raise Blad("Plik wag zawiera nieużyte wpisy: "+", ".join(sorted(set(s.w.d)-s.uz)[:3]))
        return m
def stopka(m,kat):                                                             # koniec opisu i wspólny skrót wszystkich danych zewnętrznych, także tych z części dosłownych
    h=[skrot_zewn(t,kat) for t in wszystkie(m) if zewn(t)]
    return ".koniec_modelu"+(f" zewn:{len(h)}:{hashlib.sha256(' '.join(h).encode()).hexdigest()}" if h else "")
def do_tekstu(m,kat="."):
    try: p=Pisz(kat); txt=p.model(m)+stopka(m,kat)+"\n"
    except Blad: raise
    except (TypeError,ValueError,RecursionError) as e: raise Blad(f"Nie umiem zapisać tego modelu ({e}).")
    if ser(z_tekstu(txt,p.w,kat))!=ser(m): raise Blad("Nie umiem zapisać tego modelu bez straty.")
    return txt,p.w
def z_tekstu(txt,wagi,kat=None):
    txt,_,st=txt.rstrip("\n").rpartition("\n")
    if not re.fullmatch(r"\.koniec_modelu(?: zewn:\d+:[0-9a-f]{64})?",st): raise Blad("Opis jest ucięty, brakuje linii .koniec_modelu.")
    try:
        m=Czyt(rozwin(txt+"\n"),wagi,kat).model(); glowne=list(m.graph.initializer); gl={id(t) for t in glowne}
        for t in wszystkie(m):                                                  # znaczniki tylko na głównej liście wag, w operacjach i gałęziach pełna treść
            if id(t) not in gl and duza(t.raw_data): t.raw_data=cale(t.raw_data)
    except Blad: raise
    except (ValueError,TypeError,OverflowError,IndexError,RecursionError) as e: raise Blad(f"Niepoprawny opis grafu ({e}).")
    if kat is not None and stopka(m,kat)!=st: raise Blad("Zmieniony zewnętrzny plik wag.")
    return m
# ---------------------------------------------------------------- widok dla człowieka: krótkie numery, stałe wpisane w miejscu użycia
def widok(m):
    """Tylko do czytania. Nie da się z niego odbudować modelu, do tego służy pełny zapis."""
    L=[]; W=collections.OrderedDict(); nr=[0]; uz=collections.Counter()
    def stala(t):
        if t.data_location==TP.EXTERNAL or DT.get(t.data_type) not in NP: return None
        try: a=nh.to_array(t)
        except Exception: return None
        return None if a.size>8 else json.dumps(a.tolist())+("" if a.dtype.kind=="b" or a.dtype==np.int64 else ":"+DT[t.data_type]) if a.dtype!=np.float32 else re.sub(r"'","",str([float(str(x)) for x in a.reshape(-1)]) if a.ndim else str(float(str(a)))) if a.ndim<2 else None
    def waga(t,n):
        def f():
            if id(t) not in W: W[id(t)]=(f"w{len(W)+1}",n,DT.get(t.data_type,"?")+str(list(t.dims)),t)   # t zostaje, żeby numer id nie przeszedł na inny tensor
            return W[id(t)][0]
        return f
    def ciag(nodes,zn,w):
        for n in nodes:
            if n.op_type=="Constant" and not n.domain and len(n.attribute)==1 and n.attribute[0].type==A.TENSOR:
                x=stala(n.attribute[0].t); zn[n.output[0]]=x if x is not None else waga(n.attribute[0].t,n.output[0]); continue
            at=[]; pod=[]
            for a in n.attribute:
                if a.ref_attr_name: at.append(f"{a.name}=${a.ref_attr_name}")
                elif a.type==A.GRAPH: pod.append(a)
                elif a.type==A.TENSOR: x=stala(a.t); at.append(f"{a.name}={x if x is not None else waga(a.t,a.name)()}")
                elif a.type==A.STRING: at.append(f"{a.name}={napis(a.s.decode(errors='replace'))}")
                elif a.type==A.INT: at.append(f"{a.name}={a.i}")
                elif a.type==A.FLOAT: at.append(f"{a.name}={f32(a.f)[:-1] if f32(a.f) else 'nan'}")
                elif a.type==A.INTS: at.append(f"{a.name}={list(a.ints)}")
                else: at.append(f"{a.name}=…")
            prz="%"+napis(n.overload) if n.overload else ""
            we=[(lambda v:v() if callable(v) else v)(zn.get(x,x)) if x else "_" for x in n.input]; o=[]
            for x in n.output:
                if x: nr[0]+=1; zn[x]=f"%{nr[0]}"; o.append(zn[x])
                else: o.append("_")
            L.append(w+f"{', '.join(o)} = {n.op_type}{'@'+n.domain if n.domain not in('','ai.onnx') else ''}{prz}({', '.join(we+at)})")
            for a in pod: L.append(f"{w}  {a.name}({', '.join(napis(v.name) for v in a.g.input)}):" if a.g.input else f"{w}  {a.name}:"); graf(a.g,dict(zn),w+"    ")
    def graf(g,zn,w):
        for t in g.initializer: x=stala(t); zn[t.name]=x if x is not None else waga(t,t.name)
        for v in g.input:
            if v.name in zn and not w: q=zn[v.name]; L.append(f"domyślnie {napis(v.name)} = {q() if callable(q) else q}")
            zn[v.name]=napis(v.name)
        ciag(g.node,zn,w); L.append(w+"wynik "+", ".join(str(v() if callable(v) else v) for v in (zn.get(q.name,q.name) for q in g.output)))
    for f in m.functions: L.append(f"funkcja {f.name}{'@'+f.domain if f.domain else ''}{'%'+napis(f.overload) if f.overload else ''}({', '.join(list(f.input)+['$'+x for x in f.attribute]+['$'+x.name+'='+wart_atr(x) for x in f.attribute_proto])})"); zn={x:x for x in f.input}; ciag(f.node,zn,"  "); L.append("  wynik "+", ".join(str(zn.get(x,x)) for x in f.output))
    P0=["operacje "+", ".join(f"{o.domain or 'ONNX'} {o.version}" for o in m.opset_import)]+[f"{k} {napis(v.name)} {typ_txt(v.type)}" for k,l in(("wejście",m.graph.input),("wyjście",m.graph.output)) for v in l]
    graf(m.graph,{},""); return "\n".join(P0+zwin(L)+["","wagi"]+[f"{a} {c} {b}" for a,b,c,_ in W.values()])+"\n"
def z_bajtow(b):
    m=onnx.ModelProto()
    try: m.ParseFromString(b)
    except Exception as e: raise Blad(f"To nie jest poprawny plik ONNX ({type(e).__name__}).")
    if not m.HasField("graph"): raise Blad("Plik nie zawiera grafu.")
    return m
def wczytaj(p): return z_bajtow(Path(p).read_bytes())
# ---------------------------------------------------------------- porównanie
class NieWiem(Exception): pass
STER={"Reshape":{1},"Expand":{1},"Resize":{1,2,3},"Upsample":{1},"Slice":{1,2,3,4},"Gather":{1},"GatherElements":{1},"GatherND":{1},"ScatterND":{1},"ScatterElements":{1},"Scatter":{1},"Where":{0},"If":{0},"Loop":{0,1},"Range":{0,1,2},"Tile":{1},"Pad":{1,3},"ConstantOfShape":{0},"TopK":{1},"Squeeze":{1},"Unsqueeze":{1},"Split":{1},"OneHot":{0,1},"Trilu":{1},"CumSum":{1},"NonMaxSuppression":{0,1,2,3,4},"Compress":{1},"CenterCropPad":{1},"AffineGrid":{1},"NonZero":{0},"Unique":{0},"SplitToSequence":{1},"SequenceAt":{1},"SequenceInsert":{2},"SequenceErase":{1},"BlackmanWindow":{0},"HannWindow":{0},"HammingWindow":{0},"MelWeightMatrix":{0,1,2,3,4},"DFT":{1,2},"STFT":{1,3},"MaxUnpool":{1,2},"RoiAlign":{2},"TensorScatter":{2},"ReverseSequence":{1},"Col2Im":{1,2},"LSTM":{4},"GRU":{4},"RNN":{4},"Dropout":{1,2},
    **{k:{1} for k in("ReduceSum","ReduceMean","ReduceMax","ReduceMin","ReduceProd","ReduceL1","ReduceL2","ReduceLogSum","ReduceLogSumExp","ReduceSumSquare")}}
STER["ExpandDims@com.microsoft"]={1}; STER["RotaryEmbedding@com.microsoft"]={1}
ZNANE_OBCE={k+"@com.microsoft" for k in("RotaryEmbedding","ExpandDims","Gelu","FastGelu","BiasGelu","QuickGelu","QLinearAdd","QLinearMul","QLinearSigmoid","QLinearLeakyRelu","QLinearSoftmax","QLinearConcat","QLinearAveragePool","QLinearGlobalAveragePool","QuantizeLinear","DequantizeLinear","Inverse")}
WARSTWY={"MatMul","Gemm","Conv","ConvTranspose","Einsum","LSTM","GRU","RNN","MatMulInteger","ConvInteger","QLinearMatMul","QLinearConv","Attention"}|{k+"@com.microsoft" for k in("MatMulNBits","GroupQueryAttention","MultiHeadAttention","Attention","QAttention","DecoderMaskedMultiHeadAttention","SparseAttention","DynamicQuantizeMatMul","MatMulIntegerToFloat","FusedMatMul","FusedConv","FusedGemm","QGemm","DynamicQuantizeLSTM")}
WIELE={"Sum","Mean","Max","Min","Concat","Einsum","Loop","Scan","SequenceConstruct","QLinearConcat"}       # dowolnie wiele wejść, więc puste na końcu też coś znaczy
WOLNE_WYNIKI={"LSTM","GRU","RNN","MaxPool","LayerNormalization","Unique","TopK","Dropout"}                 # brak nieużywanego wyniku nic nie zmienia. Split i BatchNormalization liczą swoje wyniki
PRZEZ={"Cast","CastLike","Identity","Transpose","Reshape","Unsqueeze","Squeeze","Flatten","Expand","Concat","Slice","Gather","Split","DequantizeLinear","Resize","Pad","Tile"}
WAGOWE={"MatMul":None,"Gemm":None,"Conv":None,"ConvTranspose":None,"Add":None,"Sub":None,"Mul":None,"Div":None,"PRelu":None,"Einsum":None,"BatchNormalization":None,"LayerNormalization":None,"InstanceNormalization":None,"GroupNormalization":None,"RMSNormalization":None,"LSTM":(0,1,2,3,5,6,7),"GRU":(0,1,2,3,5),"RNN":(0,1,2,3,5),"MatMulInteger":None,"ConvInteger":None,"QLinearMatMul":None,"QLinearConv":None,"QuantizeLinear":None,"DequantizeLinear":None,"Gather":(0,),"Transpose":(0,),"Identity":(0,),"Cast":(0,),"Reshape":(0,),"SimplifiedLayerNormalization":None,"SkipSimplifiedLayerNormalization@com.microsoft":None,"SkipLayerNormalization@com.microsoft":None,"MatMulNBits@com.microsoft":None,"GatherBlockQuantized@com.microsoft":(0,),
    **{k:(0,) for k in("Pow","Sqrt","Abs","Neg","Exp","Log","Relu","LeakyRelu","Sigmoid","Tanh","Erf","Gelu","HardSwish","HardSigmoid","Elu","Softplus","Softmax","LogSoftmax","ReduceSum","ReduceMean","ReduceProd","Reciprocal","AveragePool","GlobalAveragePool","MaxPool","Dropout")}}
KROTKIE=dict(value_float=(1,"f",0),value_floats=(1,"floats",1),value_int=(7,"i",0),value_ints=(7,"ints",1),value_string=(8,"s",0),value_strings=(8,"strings",1))
def stala_op(n):                                                               # tensor z operacji Constant albo None
    if n.op_type!="Constant" or n.input or len(n.attribute)!=1 or len(n.output)!=1 or n.attribute[0].ref_attr_name: return None
    a=n.attribute[0]
    if a.name=="value" and a.type==A.TENSOR: return a.t
    if a.name=="sparse_value" and a.type==A.SPARSE_TENSOR: return a.sparse_tensor
    if a.name in KROTKIE and a.type=={"f":A.FLOAT,"floats":A.FLOATS,"i":A.INT,"ints":A.INTS,"s":A.STRING,"strings":A.STRINGS}[KROTKIE[a.name][1]]:
        d,k,l=KROTKIE[a.name]; v=list(getattr(a,k)) if l else [getattr(a,k)]
        if d==8: return TP(data_type=8,dims=[len(v)]*l,string_data=v)
        return TP(data_type=d,dims=[len(v)]*l,raw_data=np.array(v,np.float32 if d==1 else np.int64).tobytes())
def bez_konca(l):                                                              # puste nazwy na końcu znaczą to samo co ich brak
    l=list(l)
    while l and not l[-1]: l.pop()
    return l
def kolejnosc(m):                                                              # wynik musi powstać przed użyciem, także w gałęziach
    def idz(nodes,wew):
        got=set(); swoje={o for n in nodes for o in n.output if o}
        def zewn_uz(g): w={o for n in g.node for o in n.output}|{v.name for v in g.input}|{t.name for t in g.initializer}|{t.values.name for t in g.sparse_initializer}; return ({x for n in g.node for x in uzyte(n)}|{v.name for v in g.output})-w
        def uzyte(n): u=set(n.input); [u.update(zewn_uz(g)) for a in n.attribute for g in ([a.g]*(a.type==A.GRAPH)+list(a.graphs))]; return u
        for n in nodes:
            zle=(uzyte(n)&swoje)-got-{""}
            if zle: raise NieWiem(f"operacja {n.op_type} ({n.name or ', '.join(n.output)}) stoi przed operacją, która liczy jej wejście {sorted(zle)[0]!r}, a format tego zabrania")
            got.update(n.output)
            for a in n.attribute:
                for g in [a.g]*(a.type==A.GRAPH)+list(a.graphs): idz(g.node,wew)
    for f in m.functions: idz(f.node,None)
    idz(m.graph.node,None)
class Zasieg:
    def __init__(s,nr,wyzej): s.nr=nr; s.wyzej=wyzej; s.d={}; s.wezly=[]; s.we={}
def wersje_op(o,dom):                                                          # jedna wersja na zestaw, bo przy dwóch programy wybierają różnie
    d={}
    for x in o:
        if d.setdefault(dom(x.domain),x.version)!=x.version: raise NieWiem(f"zestaw operacji {x.domain or 'ONNX'} podany w dwóch wersjach")
    return d
def wymiary(t):
    k=t.WhichOneof("value")
    if k in("tensor_type","sparse_tensor_type"): yield from getattr(t,k).shape.dim
    elif k in("sequence_type","optional_type"): yield from wymiary(getattr(t,k).elem_type)
    elif k=="map_type": yield from wymiary(t.map_type.value_type)
def typ_kan(t,mp):                                                             # nazwy nieznanych wymiarów według kolejności, bo eksporter nadaje je dowolnie
    q=type(t)(); q.CopyFrom(t)
    for d in wymiary(q):
        if d.dim_param: d.dim_param=mp.setdefault(d.dim_param,f"w{len(mp)}")
    return typ_txt(q)
def sprzeczne(x,y,scisle=False):
    """Brak typu albo wymiaru to brak opisu, a nie inny typ. Ściśle: tam, gdzie podany kształt trafia do wyniku (pętla bez powtórzeń)."""
    k,l=x.WhichOneof("value"),y.WhichOneof("value")
    if k is None or l is None: return scisle and k!=l
    if k!=l: return True
    p,q=getattr(x,k),getattr(y,l)
    if k in("sequence_type","optional_type"): return sprzeczne(p.elem_type,q.elem_type,scisle)
    if k=="map_type": return p.key_type!=q.key_type or sprzeczne(p.value_type,q.value_type,scisle)
    if k=="opaque_type": return ser(p)!=ser(q)
    if p.elem_type and q.elem_type and p.elem_type!=q.elem_type: return True
    if not p.HasField("shape") or not q.HasField("shape"): return scisle and p.HasField("shape")!=q.HasField("shape")
    a,b=p.shape.dim,q.shape.dim
    return len(a)!=len(b) or any(u.WhichOneof("value")==v.WhichOneof("value")=="dim_value" and u.dim_value!=v.dim_value or scisle and (u.WhichOneof("value")=="dim_value")!=(v.WhichOneof("value")=="dim_value") for u,v in zip(a,b))
class Slad:
    """Graf przejrzany od wyników do wejść w kolejności zależnej tylko od połączeń, nie od nazw i miejsca w pliku.
    Równe ślady = te same operacje, atrybuty i połączenia. Każdy tensor ma własne miejsce, więc zamiana dwóch wag jest widoczna."""
    def __init__(s,m,kat,nazwy_f=True):                                          # nazwy_f: nazwa wywołanej funkcji się liczy, bo oba modele mają te same funkcje
        s.kat=kat; s.nazwy_f=nazwy_f; s.pod=[]; s.miejsca=[]; s.gdzie={}; s.nazwy=[]; s.zas=[]; s.memo={}; s.w_toku=set(); s.fun={}; s.nfun={}; s.skroty={}; s.wez=[]; s.typy=[]; s.bezim=set(); s.zcel={}; s.skany=False
        kolejnosc(m)
        for f in m.functions:
            k=(s.dom(f.domain),f.name,f.overload)
            if k in s.fun: raise NieWiem(f"powtórzona funkcja {f.name}")
            s.fun[k]=f
        s.wersje=wersje_op(m.opset_import,s.dom); z=s.zasieg(m.graph,None); s.glowny=z; wy=[(v.name,s.wartosc(z,v.name,"wynik")) for v in m.graph.output]; s.nr_wynikow=len(s.pod); s.pod.append(("wyniki",wy)); s.wez.append(None); s.role()
        s.martwe=[n.op_type for z in s.zas for i,n in enumerate(z.wezly) if (z.nr,i) not in s.memo and i not in z.stale]; s.luzem=sorted(repr(k) for k in s.fun if k not in s.nfun); s.uzd=set().union(*(z.dom for z in s.zas))
        op=" (opcjonalne)" if m.ir_version>=4 else " (z wartością wstępną, w formacie sprzed wersji 4 część programów nie pozwala jej zmienić)"
        def port(f): return [("wejście",v.name,f(v.type),op if v.name in z.domyslne else "") for v in m.graph.input]+[("wyjście",v.name,f(v.type),"") for v in m.graph.output]
        mp={}; s.port=port(typ_txt); s.port_kan=port(lambda t:typ_kan(t,mp))
        s.wolne=[(x[1],x[2]) for z in s.zas for x in z.d.values() if x[0]=="tensor" and id(x[2]) not in s.gdzie]; s.nieuzyte=sorted(x[0] for x in s.wolne)
    def dom(s,d): return "" if d=="ai.onnx" else d
    def stala(s,n): return stala_op(n) if s.dom(n.domain)=="" and ("","Constant",n.overload) not in s.fun else None
    def zasieg(s,g,wyzej,droga="",nr_op=-1):                                            # g: graf albo funkcja
        z=Zasieg(len(s.zas),wyzej); s.zas.append(z); z.droga=droga; z.nr_op=nr_op; z.kiedy={}; z.dom=wyzej.dom if wyzej is not None else set(); z.domyslne=set(); f=isinstance(g,onnx.FunctionProto)
        def dodaj(n,co):
            if n in z.d: raise NieWiem(f"powtórzona nazwa {n!r}")
            q=wyzej; k=nr_op
            while q is not None:                                                # format zabrania zasłaniania nazw widocznych w gałęzi, a programy różnie je rozumieją
                if n in q.d and q.kiedy.get(n,-1)<k: raise NieWiem(f"nazwa {n!r} w gałęzi zasłania nazwę z zewnątrz")
                k=q.nr_op; q=q.wyzej
            z.d[n]=co
        for i,v in enumerate(g.input): dodaj(v if f else v.name,("wejscie",i))
        if not f:
            for t in list(g.initializer)+list(g.sparse_initializer):
                n=t.name if isinstance(t,TP) else t.values.name
                if n in z.d and z.d[n][0]=="wejscie": z.d[n]=("domyslne",z.d[n][1],t); z.domyslne.add(n)
                else: dodaj(n,("tensor",n,t))
        z.wezly=list(g.node)
        z.stale=set()
        for i,n in enumerate(z.wezly):
            c=s.stala(n)
            if c is not None: z.stale.add(i)
            for j,o in enumerate(n.output):
                if o: z.kiedy[o]=i; dodaj(o,("tensor",o,c) if c is not None else ("wezel",i,j))
        return z
    def miejsce(s,t,nazwa,uzycie):
        k=id(t)
        if k not in s.gdzie: s.gdzie[k]=len(s.miejsca); s.miejsca.append((t,nazwa,[]))
        x=t if isinstance(t,TP) else t.values
        return ("T",s.gdzie[k],isinstance(t,TP),x.data_type,tuple(t.dims))
    def wartosc(s,z,n,uzycie):
        if not n: return ("-",)
        q=z
        while q is not None and n not in q.d: q=q.wyzej
        if q is None: raise NieWiem(f"nieznana wartość {n!r}")
        x=q.d[n]
        if x[0]=="tensor": return s.miejsce(x[2],x[1],uzycie)
        we=("we",n if q.nr==0 else x[1],q.nr)
        if x[0]=="wejscie": return we
        if x[0]=="domyslne": return we+(s.miejsce(x[2],n,uzycie),)
        return ("O",s.wezel(q,x[1]),x[2])
    def funkcja(s,k):
        if k not in s.nfun:
            s.nfun[k]=None; f=s.fun[k]; z=s.zasieg(f,None,f"funkcja {f.name}{'%'+f.overload if f.overload else ''} · "); wy=[s.wartosc(z,o,f"funkcja {f.name}, wynik") for o in f.output]; s.nfun[k]=len(s.pod); s.wez.append(None)
            s.pod.append(("funkcja",z.nr,len(f.input),wy,sorted(f.attribute),[s.atrybut(z,a,"atrybut domyślny funkcji "+f.name) for a in sorted(f.attribute_proto,key=lambda a:a.name)],sorted((d,v) for d,v in wersje_op(f.opset_import,s.dom).items() if d in z.dom)))
        if s.nfun[k] is None: raise NieWiem("funkcja wywołuje samą siebie")
        return s.nfun[k]
    def czysty(s,a): b=A(); b.CopyFrom(a); b.ClearField("doc_string"); return ser(b)
    def atrybut(s,z,a,op,i=-1):
        T=a.type; u=f"{op}, {a.name}"
        if a.ref_attr_name: return (a.name,s.czysty(a))
        def pod(g):
            q=s.zasieg(g,z,f"{z.droga}{op}/{a.name} · ",i); stany=len(z.wezly[i].input)-1 if op=="Loop" else len(z.wezly[i].input)-next((x.i for x in z.wezly[i].attribute if x.name=="num_scan_inputs"),0) if op=="Scan" and s.wersje.get("",0)>=9 else 0; s.skany|=op in("Loop","Scan") and len(g.output)>stany
            s.typy+=[(f"{q.droga}{co} {k+1}",v.type,co=="wynik" and op in("Loop","Scan") and k>=stany) for co,l in(("wejście",g.input),("wynik",g.output)) for k,v in enumerate(l)]
            return ("graf",q.nr,len(g.input),[s.wartosc(q,v.name,u) for v in g.output])
        def ten(t):
            n=t.name if isinstance(t,TP) else t.values.name
            if not n: s.bezim.add(id(t))
            return s.miejsce(t,n or a.name,u)
        if T==A.TENSOR: return (a.name,T,ten(a.t))
        if T==A.GRAPH: return (a.name,T,pod(a.g))
        if T==A.TENSORS: return (a.name,T,[ten(t) for t in a.tensors])
        if T==A.GRAPHS: return (a.name,T,[pod(g) for g in a.graphs])
        if T==A.SPARSE_TENSOR: return (a.name,T,ten(a.sparse_tensor))
        if T==A.SPARSE_TENSORS: return (a.name,T,[ten(t) for t in a.sparse_tensors])
        return (a.name,s.czysty(a))
    def wezel(s,z,i):
        k=(z.nr,i)
        if k in s.memo: return s.memo[k]
        if k in s.w_toku: raise NieWiem("pętla w połączeniach")
        s.w_toku.add(k); n=z.wezly[i]; d=s.dom(n.domain); z.dom.add(d); we=[s.wartosc(z,x,f"{n.op_type}, wejście {j+1}") for j,x in enumerate(n.input if n.op_type in WIELE or d not in("","com.microsoft") else bez_konca(n.input))]
        if len({a.name for a in n.attribute})!=len(n.attribute): raise NieWiem(f"powtórzony atrybut w {n.op_type}")
        at=[s.atrybut(z,a,n.op_type,i) for a in sorted(n.attribute,key=lambda a:a.name)]; f=s.funkcja((d,n.op_type,n.overload)) if (d,n.op_type,n.overload) in s.fun else None
        s.memo[k]=len(s.pod); s.pod.append(((n.op_type,d,n.overload) if f is None else ("funkcja",f)+((d,n.op_type,n.overload) if s.nazwy_f else ()),we,at,[] if d=="" and f is None and n.op_type in WOLNE_WYNIKI else [bool(o) for o in n.output],z.nr)); s.wez.append((n,z.droga)); s.nazwy.append((n.name,tuple(n.output),(n.op_type,n.overload))); return s.memo[k]
    def op(s,i):                                                               # nazwa operacji standardowej, dla innych z dopiskiem, żeby nie udawała standardowej
        n=s.wez[i][0]; return n.op_type if s.pod[i][0][0]!="funkcja" and s.dom(n.domain)=="" else n.op_type+"@"+s.dom(n.domain)+("()" if s.pod[i][0][0]=="funkcja" else "")
    def role(s):
        """Dokąd dociera każda wartość. Wartość to wynik operacji (numer) albo wejście ciała pętli lub funkcji ("we", zakres, numer).
        Przepływ idzie przez gałęzie, pętle i funkcje, więc widać, czy liczba decyduje w końcu o kształcie, miejscu albo wyborze."""
        s.uzycia=[[] for _ in s.miejsca]; U=s.kons=collections.defaultdict(list); E=collections.defaultdict(list); start={}; wyw=collections.defaultdict(list)
        def zr(x): return x[1] if x[0]=="O" else ("we",x[2],x[1]) if x[0]=="we" and x[2] else None
        def uzyj(x,i,co):
            if x[0]=="T": s.uzycia[x[1]].append((i,co))
            elif zr(x) is not None: U[zr(x)].append((i,co))
            if x[0]=="we" and len(x)>3: s.uzycia[x[3][1]].append((i,co))
        def atrybuty(l,i,op):
            for a in l:
                for q in ([] if len(a)<3 else a[2] if isinstance(a[2],list) else [a[2]]):
                    if q[0]!="graf": uzyj(q,i,a[0]); continue
                    for p,x in enumerate(q[3]):
                        uzyj(x,i,a[0]); v=zr(x)
                        if v is None: continue
                        E[v].append(i)
                        if op=="Loop" and p==0: start.setdefault(v,"Loop, warunek dalszych powtórzeń")
                        elif op in("Loop","Scan"): E[v].append(("we",q[1],p+(op=="Loop")))
        for i,p in enumerate(s.pod):
            if p[0]=="wyniki": [uzyj(x,i,"wynik modelu") for _,x in p[1]]; continue
            if p[0]=="funkcja": [uzyj(x,i,"wynik funkcji") for x in p[3]]; atrybuty(p[5],i,""); continue
            op=s.op(i); ciala=[q[1:3] for a in p[2] if len(a)>2 for q in(a[2] if isinstance(a[2],list) else [a[2]]) if q[0]=="graf"]
            if p[0][0]=="funkcja": wyw[p[0][1]].append(i)
            for j,x in enumerate(p[1]):
                uzyj(x,i,j); v=zr(x)
                if v is None: continue
                if p[0][0]=="funkcja": E[v].append(("we",s.pod[p[0][1]][1],j))
                elif op=="Loop" and j>1: E[v]+=[("we",nr,j) for nr,_ in ciala]
                elif op=="SequenceMap": E[v]+=[("we",nr,j) for nr,_ in ciala]
                elif op=="Scan": E[v]+=[("we",nr,k) for nr,ile in ciala for k in range(ile)]
            atrybuty(p[2],i,op)
        for f,l in wyw.items():
            for x in s.pod[f][3]:
                if zr(x) is not None: E[zr(x)]+=l
        def dociera(stop):                                                      # wstecz od miejsc, które sterują
            przed=collections.defaultdict(list); D=dict(start)
            for v,l in list(U.items()):
                for k,c in l:
                    if not s.wez[k] or not isinstance(c,int): continue
                    o=s.op(k)
                    if c in STER.get(o,()): D.setdefault(v,f"{o}, wejście {c+1}")
                    elif "@" in o and stop&WARSTWY and s.pod[k][0][0]!="funkcja" and o not in WARSTWY and o not in WAGOWE and o not in ZNANE_OBCE: D.setdefault(v,f"{o}, wejście {c+1}, działanie spoza standardu")
                    elif o not in stop and s.pod[k][0][0]!="funkcja": przed[k].append(v)
            for v,l in E.items():
                for k in l: przed[k].append(v)
            kol=collections.deque(D)
            while kol:
                v=kol.popleft()
                for u in przed[v]:
                    if u not in D: D[u]=D[v]; kol.append(u)
            return D
        s.dalej=dociera(WARSTWY|{"Shape","Size"}); s.przez_warstwy=dociera({"Shape","Size"})
    def cel(s,nr):                                                              # wszystkie użycia tensora: (operacja, wejście, droga, czym steruje, czym steruje za warstwami)
        if nr in s.zcel: return s.zcel[nr]
        u=s.uzycia[nr]; stos=[(i,c,None) for i,c in reversed(u)]; byl=set(); O=[]
        while stos:
            i,c,skad=stos.pop()
            if (i,c) in byl: continue
            byl.add((i,c))
            if not s.wez[i]: O.append(("",c,(c,skad),None,None)); continue
            op=s.op(i); t=(f"{op}, wejście {c+1}" if isinstance(c,int) else f"{op}, {c}",skad)
            if op in PRZEZ and isinstance(c,int) and (c==0 or op=="Concat") and s.kons.get(i): stos+=[(k,d,t) for k,d in reversed(s.kons[i])]; continue
            O.append((op,c,t,None if op in WARSTWY or op in("Shape","Size") else s.dalej.get(i),s.przez_warstwy.get(i) if op not in("Shape","Size") and (op in WARSTWY or i not in s.dalej) else None))
        s.zcel[nr]=O,(s.wez[u[0][0]][1] if u and s.wez[u[0][0]] else ""); return s.zcel[nr]
    @staticmethod
    def txt(t):
        L=[]
        while t: L.append(t[0]); t=t[1]
        L=L[::-1]; return " → ".join(L if len(L)<7 else L[:3]+["…"]+L[-2:])
    def skrot(s,t):
        k=id(t)
        if k not in s.skroty: s.skroty[k]=skr(tresc(t,s.kat)) if not zewn(t) else skrot_zewn(t,s.kat)
        return s.skroty[k]
def typ_t(t): x=t if isinstance(t,TP) else t.values; return f"{x.data_type} {list(t.dims)}"
def zewn(t): return isinstance(t,TP) and t.data_location==TP.EXTERNAL and len(t.external_data)>0
def tresc(t,kat):                                                              # te same liczby dają te same bajty niezależnie od pola, w którym je zapisano
    if not isinstance(t,TP): return b"rzadki"+repr([skr(tresc(x,kat)) if not zewn(x) else skrot_zewn(x,kat) for x in(t.values,t.indices)]+[list(t.indices.dims),t.indices.data_type]).encode()
    if DT.get(t.data_type) in ST:
        if [k for k in DANE if len(getattr(t,k))]==["raw_data"]: return t.raw_data
        try: return nh.to_array(t).tobytes()
        except Exception: pass
    b=TP(); b.CopyFrom(t)
    for k in("name","doc_string","metadata_props"): b.ClearField(k)
    return b"doslownie"+ser(b)
def liczby(t,kat):
    q=duza(t.raw_data); d=NP.get(DT.get(t.data_type))
    if q and stan(q[0])!=q[2]: raise Blad(f"Plik {Path(q[0]).name} zmienił się w czasie pracy.")
    if q and bajty(t)!=dlug(t.raw_data): return None                            # długość danych nie pasuje do kształtu
    try: a=np.memmap(q[0],d,"r",q[1],tuple(t.dims)) if q and d else nh.to_array(pelny(t),str(kat))
    except (Blad,OSError): raise
    except Exception: return None
    return a if a.dtype.kind in "iufcb" and a.dtype.isbuiltin==1 else a.astype(np.float64) if a.dtype.kind!="O" else None
def opis_zmiany(x,y,ka,kb):
    if not isinstance(x,TP): return "zmieniona stała rzadka"
    p,q=liczby(x,ka),liczby(y,kb)
    if p is None or q is None or p.shape!=q.shape or p.dtype!=q.dtype: return "zmieniona treść"
    p,q=p.reshape(-1),q.reshape(-1); K=p.dtype.kind; ile=nies=0; naj=None
    for i in range(0,p.size,1<<21):
        a,b=np.asarray(p[i:i+(1<<21)]),np.asarray(q[i:i+(1<<21)]); d=a!=b
        if K in "fc": d&=~(np.isnan(a)&np.isnan(b))
        if not d.any(): continue
        a,b=a[d],b[d]; ile+=a.size
        if K=="b": continue
        if K in "iu": r=int((np.maximum(a,b).astype(np.uint64)-np.minimum(a,b).astype(np.uint64)).max())
        else:
            if K=="f": a,b=a.astype(np.float64),b.astype(np.float64)
            ok=np.isfinite(a)&np.isfinite(b); nies+=a.size-int(ok.sum())
            if not ok.any(): continue
            with np.errstate(over="ignore"): r=float(np.abs(a[ok]-b[ok]).max())
        naj=r if naj is None else max(naj,r)
    if not ile: return "te same liczby, inny zapis bitowy (np. −0 albo NaN)"
    if p.size<=4: return f"{p.tolist()} → {q.tolist()}"
    return f"zmienione {ile} z {p.size}"+(f", największa różnica {naj}" if K in "iu" else f", największa różnica {naj:.3g}" if naj is not None else "")+(f", w tym {nies} z nieskończonością albo NaN" if nies else "")
def wart_atr(a):
    v=onnx.helper.get_attribute_value(a) if not a.ref_attr_name else "$"+a.ref_attr_name
    return f32(v)[:-1] if isinstance(v,float) and f32(v) else v.decode(errors="replace") if isinstance(v,bytes) else str(v)[:60]
def zmiany_atr(x,y):
    p,q=[{a.name:a for a in n.attribute if a.type not in(A.GRAPH,A.GRAPHS,A.TENSOR,A.TENSORS,A.SPARSE_TENSOR,A.SPARSE_TENSORS)} for n in(x,y)]
    return ", ".join(f"{k}: {wart_atr(p[k]) if k in p else 'brak'} → {wart_atr(q[k]) if k in q else 'brak'}" for k in sorted(p.keys()|q.keys()) if k not in p or k not in q or ser(p[k])!=ser(q[k]) and wart_atr(p[k])!=wart_atr(q[k]))
def opis_op(w): n,d=w; return f"{d}{n.op_type}{' @'+n.domain if n.domain not in('','ai.onnx') else ''}{' %'+n.overload if n.overload else ''} ({n.name or ', '.join(n.output)})"
def myers(a,b,granica):                                                        # najkrótsza lista zmian, pary równych miejsc albo None, gdy zmian jest za dużo
    p=0; n,m=len(a),len(b)
    while p<min(n,m) and a[p]==b[p]: p+=1
    k=0
    while k<min(n,m)-p and a[n-1-k]==b[m-1-k]: k+=1
    A1,B1=a[p:n-k],b[p:m-k]; N,M=len(A1),len(B1); V={1:0}; H=[]
    if abs(N-M)>granica: return None
    for d in range(granica+1):
        H.append(dict(V)) if d<=granica else None; kon=False
        for q in range(-d,d+1,2):
            x=V[q+1] if q==-d or q!=d and V.get(q-1,-1)<V.get(q+1,-1) else V[q-1]+1; y=x-q
            if x>N+1 or y>M+1: V[q]=x; continue
            while x<N and y<M and A1[x]==B1[y]: x+=1; y+=1
            V[q]=x
            if x>=N and y>=M: kon=True; break
        if kon: break
    else: return None
    R=[]; x,y=N,M
    for d in range(len(H)-1,-1,-1):
        V=H[d]; q=x-y; r=q+1 if q==-d or q!=d and V.get(q-1,-1)<V.get(q+1,-1) else q-1; x0=V[r]; y0=x0-r
        while x>x0 and y>y0 and x>0 and y>0: x-=1; y-=1; R.append((p+x,p+y))
        x,y=x0,y0
    return [(i,i) for i in range(p)]+R[::-1]+[(n-k+i,m-k+i) for i in range(k)]
def roznice(X,Y,przepiete):
    """Lista zmian dwoma sposobami: po nazwach wyników i po kolejności połączeń. Zostaje krótsza."""
    zn=lambda s,i:(s.pod[i][0] if s.pod[i][0][0]!="funkcja" else ("funkcja",s.dom(s.wez[i][0].domain),s.wez[i][0].op_type,s.wez[i][0].overload),tuple(x for x in s.pod[i][2] if len(x)==2),s.wez[i][1]); I,J=[[i for i,w in enumerate(s.wez) if w] for s in(X,Y)]
    def nazwy(s,L): d=collections.defaultdict(list); [d[(s.wez[i][1],next((o for o in s.wez[i][0].output if o),""))].append(i) for i in L]; return {k:v[0] for k,v in d.items() if len(v)==1}
    def zrodlo(s,x,pelna):
        if x[0]=="-": return "brak"
        if x[0]=="T": return s.miejsca[x[1]][1]
        if x[0]=="we": return f"wejście {x[1]+1 if isinstance(x[1],int) else x[1]}"
        n=s.wez[x[1]][0]; return (n.output[x[2]] or "?")+(f" z {opis_op(s.wez[x[1]])}" if pelna else "")
    def dolacz(P):                                                              # operacje tego samego rodzaju w tym samym miejscu, np. ze zmienioną nazwą i atrybutem
        d=dict(P); e={j:i for i,j in P}; g=collections.defaultdict(lambda:([],[])); w=None
        for i in I:
            if i in d: w=i
            else: g[w][0].append(i)
        w=None
        for j in J:
            if j in e: w=e[j]
            else: g[w][1].append(j)
        for a,b in g.values():
            if a and b: P=P+[(a[i],b[j]) for i,j in myers([(X.wez[i][0].op_type,X.wez[i][1]) for i in a],[(Y.wez[j][0].op_type,Y.wez[j][1]) for j in b],300) or []]
        return P
    A1,B1=nazwy(X,I),nazwy(Y,J); wyn=[]
    pary=[(A1[k],B1[k]) for k in A1 if k in B1 and X.wez[A1[k]][0].op_type==Y.wez[B1[k]][0].op_type]
    kan=myers([zn(X,i) for i in I],[zn(Y,j) for j in J],1200)
    kand=([pary] if len(pary)*2>=min(len(I),len(J)) else [])+([[(I[i],J[j]) for i,j in kan]] if kan is not None else [])
    for P in kand+[dolacz(P) for P in kand]:
        P=sorted(P); d=dict(P); e={j:i for i,j in P}; op=[]; po=[]; tp={}
        def porownaj_zrodla(p,q,co):
            for k in range(max(len(p),len(q))):
                u,v=(p[k] if k<len(p) else ("-",)),(q[k] if k<len(q) else ("-",)); a,b=zrodlo(X,u,False),zrodlo(Y,v,False)
                if u[0]==v[0]=="T":
                    inne=przepiete(u[1],v[1])
                    if not inne: tp.setdefault(u[1],v[1])
                elif u[0]==v[0]=="O":
                    if a==b and (u[1] not in d or v[1] not in e): continue      # tę zmianę pokazuje już lista operacji
                    inne=d.get(u[1])!=v[1] or u[2]!=v[2]
                elif u[0]==v[0]=="we":
                    inne=u[1]!=v[1]
                    if len(u)>3 and len(v)>3: tp.setdefault(u[3][1],v[3][1])
                else: inne=u[0]!=v[0]
                if inne: po.append(f"{co(k)}: {a} → {b}" if a!=b else f"{co(k)}: {zrodlo(X,u,True)} → {zrodlo(Y,v,True)}")
        def atrybuty(l,r,co):
            r={a[0]:a for a in r}
            for a in l:
                b=r.get(a[0])
                if len(a)<3 or b is None or len(b)<3: continue
                for u,v in zip(*[x[2] if isinstance(x[2],list) else [x[2]] for x in(a,b)]):
                    if u[0]==v[0]=="graf": porownaj_zrodla(u[3],v[3],lambda k:f"{co}/{a[0]}, wynik {k+1}")
                    elif u[0]==v[0]=="T": tp.setdefault(u[1],v[1])
        for i in I:
            if i not in d: op.append(f"usunięta  {opis_op(X.wez[i])}")
        for j in J:
            if j not in e: op.append(f"dodana  {opis_op(Y.wez[j])}")
        for i,j in P:
            o=opis_op(Y.wez[j])
            if zn(X,i)!=zn(Y,j): op.append(f"zmieniona  {opis_op(X.wez[i])}: {zmiany_atr(X.wez[i][0],Y.wez[j][0]) or 'inne atrybuty'}")
            elif X.pod[i][3]!=Y.pod[j][3]: op.append(f"zmieniona  {opis_op(X.wez[i])}: liczba wyników {len(X.wez[i][0].output)} → {len(Y.wez[j][0].output)}")
            porownaj_zrodla(X.pod[i][1],Y.pod[j][1],lambda k:f"{o}, wejście {k+1}"); atrybuty(X.pod[i][2],Y.pod[j][2],o)
        for k in X.nfun:                                                        # funkcje o tej samej nazwie
            if k not in Y.nfun: continue
            f,g=X.fun[k],Y.fun[k]; p,q=X.pod[X.nfun[k]],Y.pod[Y.nfun[k]]; n=f"funkcja {k[1]}{'%'+k[2] if k[2] else ''}"
            t=[zmiany_atr(onnx.NodeProto(attribute=f.attribute_proto),onnx.NodeProto(attribute=g.attribute_proto))]+[f"atrybuty {p[4]} → {q[4]}"]*(p[4]!=q[4])+[f"operacje {x or 'ONNX'}: {dict(p[6]).get(x,'brak')} → {dict(q[6]).get(x,'brak')}" for x in sorted({x for x,_ in p[6]+q[6]}) if dict(p[6]).get(x)!=dict(q[6]).get(x)]+[f"liczba wejść {p[2]} → {q[2]}"]*(p[2]!=q[2])
            if any(t): op.append(f"zmieniona  {n}: "+", ".join(x for x in t if x))
            porownaj_zrodla(p[3],q[3],lambda k:f"{n}, wynik {k+1}"); atrybuty(p[5],q[5],n)
        g,h=dict(X.pod[X.nr_wynikow][1]),dict(Y.pod[Y.nr_wynikow][1]); wsp=[x for x in g if x in h]; porownaj_zrodla([g[x] for x in wsp],[h[x] for x in wsp],lambda k:f"wynik modelu {wsp[k]}")
        wyn.append((op,po,tp))
    if wyn: return min(wyn,key=lambda w:len(w[0])+len(w[1]))
    ca,cb=[collections.Counter(s.wez[i][0].op_type for i in L) for s,L in((X,I),(Y,J))]
    return ["zmian jest zbyt dużo na dokładną listę, poniżej liczba operacji"]+[f"{x}: {ca[x]} → {cb[x]}" for x in sorted(ca|cb) if ca[x]!=cb[x]],[],{}
def wszystkie(m):                                                              # każdy tensor w pliku, także w gałęziach i funkcjach
    def idz(nodes):
        for n in nodes:
            for a in n.attribute:
                if a.type==A.TENSOR: yield a.t
                yield from a.tensors
                for s in [a.sparse_tensor]*(a.type==A.SPARSE_TENSOR)+list(a.sparse_tensors): yield s.values; yield s.indices
                for g in [a.g]*(a.type==A.GRAPH)+list(a.graphs): yield from gr(g)
    def gr(g):
        yield from g.initializer
        for s in g.sparse_initializer: yield s.values; yield s.indices
        yield from idz(g.node)
    for f in m.functions: yield from idz(f.node); yield from idz([onnx.NodeProto(attribute=f.attribute_proto)] if f.attribute_proto else [])
    for q in m.training_info: yield from gr(q.initialization); yield from gr(q.algorithm)
    yield from gr(m.graph)
def bez_pol(m,pola):
    q=type(m)(); q.CopyFrom(m); [q.ClearField(k) for k in pola if k in q.DESCRIPTOR.fields_by_name]; return q
def opisy_typow(m):                                                            # ile razy występuje każdy opis kształtu, bez nazw wymiarów
    C=collections.Counter()
    def gr(g):
        for v in [*g.input,*g.output,*g.value_info]: C[re.sub(r"\$\w+","$",typ_kan(v.type,{}))]+=1
        for n in g.node:
            for x in n.attribute:
                for q in [x.g]*(x.type==A.GRAPH)+list(x.graphs): gr(q)
    gr(m.graph); return C
WERDYKTY={"TEN SAM MODEL":"Wszystkie pola modelu i dane są takie same.","RÓŻNICE W ZAPISIE":"Operacje, połączenia i wszystkie użyte liczby są te same. Różni się tylko sposób zapisu.","TYLKO WARTOŚCI WAG":"Operacje i połączenia są te same. Zmieniły się liczby w wagach.","WARTOŚCI STERUJĄCE":"Operacje i połączenia są te same, ale zmieniły się liczby, które mogą sterować działaniem, np. kształt albo próg.","INNY GRAF":"Zmieniły się operacje, połączenia, wejścia, wyjścia albo wersja operacji.","NIE ROZSTRZYGNIĘTO":"Nie da się rzetelnie porównać tych modeli."}
def porownaj(a,b,ka=".",kb="."):
    r=dict(werdykt="",uwagi=[],powod=[],wejscia_wyjscia=[],wersje=[],struktura=[],polaczenia=[],sterujace=[],wagi=[],zapis=[])
    def koniec(w): r["werdykt"]=w; r["opis"]=WERDYKTY[w]; return r
    if ser(a)==ser(b) and all(skrot_zewn(x,ka)==skrot_zewn(y,kb) for x,y in zip(wszystkie(a),wszystkie(b)) if zewn(x)): return koniec("TEN SAM MODEL")
    gl=sys.getrecursionlimit(); sys.setrecursionlimit(max(gl,1000000))
    fn=[{("" if f.domain=="ai.onnx" else f.domain,f.name,f.overload) for f in m.functions} for m in(a,b)]
    try: X,Y=[Slad(m,k,fn[0]==fn[1]) for m,k in((a,ka),(b,kb))]
    except NieWiem as e: r["powod"]=[str(e)]; return koniec("NIE ROZSTRZYGNIĘTO")
    finally: sys.setrecursionlimit(gl)
    if X.port_kan!=Y.port_kan: r["wejscia_wyjscia"]=[f"było  {x[0]} {x[1]} {x[2]}{x[3]}" for x in X.port if x not in Y.port]+[f"jest  {x[0]} {x[1]} {x[2]}{x[3]}" for x in Y.port if x not in X.port] or ["zmieniona kolejność"]
    uzd=X.uzd|Y.uzd; va,vb=[sorted((d,v) for d,v in q.wersje.items() if d in uzd) for q in(X,Y)]
    ma,mb=[{n:t for t,n,_ in s.miejsca if id(t) not in s.bezim}|{n:t for n,t in s.wolne} for s in(X,Y)]; ua,ub=[{n for t,n,_ in s.miejsca if id(t) not in s.bezim} for s in(X,Y)]; te_same=ua==ub or ma.keys()==mb.keys()
    def tozsame(t,t2):                                                          # małe typy (np. int4) mają kilka zapisów tych samych liczb
        if X.skrot(t)==Y.skrot(t2): return True
        if not isinstance(t,TP) or not isinstance(t2,TP) or t.data_type!=t2.data_type or DT.get(t.data_type) in ST or list(t.dims)!=list(t2.dims) or t.data_type==8: return False
        try: return nh.to_array(pelny(t),str(ka)).tobytes()==nh.to_array(pelny(t2),str(kb)).tobytes()
        except (Blad,OSError): raise
        except Exception: return False
    def przepiety(i,j):                                                         # znana nazwa z tą samą treścią albo te same nazwy w obu modelach: podłączono inny tensor, a nie zmieniono liczby
        (t,n,_),(t2,n2,_)=X.miejsca[i],Y.miejsca[j]
        return n!=n2 and (te_same and (n2 in ma or n in mb) or n2 in ma and tozsame(ma[n2],t2) or n in mb and tozsame(t,mb[n]))
    if va!=vb: r["wersje"]=[f"operacje {d or 'ONNX'}: {[v for q,v in va if q==d]} → {[v for q,v in vb if q==d]}" for d in sorted({d for d,_ in va+vb}) if [v for q,v in va if q==d]!=[v for q,v in vb if q==d]]
    if X.pod!=Y.pod:
        r["struktura"],r["polaczenia"],tp=roznice(X,Y,lambda i,j:przepiety(i,j) and X.miejsca[i][1] in mb and Y.miejsca[j][1] in ma); op=lambda t:DT.get(t.data_type,"?")+str(list(t.dims)) if isinstance(t,TP) else "rzadka"+str(list(t.dims))
        zuz=set(); wzi=set()
        for i,j in tp.items():
            (t,n,_),(t2,n2,_)=X.miejsca[i],Y.miejsca[j]; zuz.add(i); wzi.add(j); co=n if n==n2 else n+" → "+n2; opisz=lambda:f"{co} · {X.txt(X.cel(i)[0][0][2])}" if X.cel(i)[0] else co
            if op(t)!=op(t2): r["wagi"].append(f"{opisz()} · inny kształt albo typ: {op(t)} → {op(t2)}")
            elif not tozsame(t,t2): r["wagi"].append(f"{opisz()} · {opis_zmiany(t,t2,ka,kb)}")
        r["wagi"]+=[f"usunięta  {n} · {op(t)}" for i,(t,n,_) in enumerate(X.miejsca) if i not in zuz and id(t) not in X.bezim and not (n in mb and tozsame(t,mb[n]))]+[f"dodana  {n} · {op(t)}" for j,(t,n,_) in enumerate(Y.miejsca) if j not in wzi and id(t) not in Y.bezim and not (n in ma and tozsame(ma[n],t))]
        if not r["struktura"] and not r["polaczenia"] and not any("inny kształt" in x for x in r["wagi"]): r["polaczenia"]=["te same operacje, inne połączenia albo inny typ lub kształt tensora"]
        return koniec("INNY GRAF")
    for (co,x,sc),(_,y,_) in zip(X.typy,Y.typy):
        if sprzeczne(x,y,sc): r["polaczenia"].append(f"{co}: {typ_txt(x)} → {typ_txt(y)}")
    przepiete=[]; za=None
    for nr,((t,n,_),(t2,n2,_)) in enumerate(zip(X.miejsca,Y.miejsca)):
        def gdzie(x=None):
            u,droga=X.cel(nr); x=x or (u[0] if u else None)
            return f"{droga}{n if n==n2 else n+' → '+n2} · {X.txt(x[2]) if x else 'nieużywana'}"+(f" → … → {x[3]}" if x and x[3] else "")+(f" i {len(u)-1} innych" if len(u)>1 else "")
        if tozsame(t,t2):
            if n!=n2 and te_same and id(t) not in X.bezim: przepiete.append(gdzie())
            continue
        if przepiety(nr,nr): r["polaczenia"].append("w to miejsce trafia inny tensor  "+gdzie()); continue
        d=DT.get(t.data_type) if isinstance(t,TP) else "f32"; u=X.cel(nr)[0]
        def waga(x):
            op,p,_,st,_=x
            return op in("Shape","Size") or not st and isinstance(p,int) and op in WAGOWE and (WAGOWE[op] is None or p in WAGOWE[op]) and (d in("f16","bf16","f32","f64","i8","u8","int4","uint4","int2","uint2") or (d or "").startswith("float8") or d=="i32" and op in("QLinearConv","DequantizeLinear"))
        zle=next((x for x in u if not waga(x)),None); za=za or next((x[4] for x in u if x[4]),None)
        r["wagi" if u and not zle else "sterujace"].append(gdzie(zle)+" · "+opis_zmiany(t,t2,ka,kb))
    if za: r["uwagi"].append(f"wynik warstw z tymi wagami decyduje dalej o kształcie albo wyborze ({za})")
    if przepiete: r["zapis"].append(f"podłączono inny tensor o tej samej treści ({len(przepiete)}), np. {przepiete[0]}")
    if r["wejscia_wyjscia"] or r["wersje"] or r["polaczenia"]: return koniec("INNY GRAF")
    if X.port!=Y.port: r["zapis"].append("nazwy nieznanych wymiarów")
    if X.skany and opisy_typow(a)!=opisy_typow(b): r["uwagi"].append("opisy typów są różne, a pętla bez ani jednego powtórzenia może z nich brać kształt pustego wyniku")
    if any(ser(x)!=ser(y) for (_,x,_),(_,y,_) in zip(X.typy,Y.typy)): r["zapis"].append("opisy typów w gałęziach albo pętlach")
    if X.nazwy!=Y.nazwy or [x[1] for x in X.miejsca]!=[y[1] for y in Y.miejsca]: r["zapis"].append("nazwy operacji, wyników albo wag")
    if X.martwe!=Y.martwe: r["zapis"].append(f"nieużywane operacje: {len(X.martwe)} → {len(Y.martwe)}" if len(X.martwe)!=len(Y.martwe) else "inne nieużywane operacje albo ich kolejność")
    if X.nieuzyte!=Y.nieuzyte: r["zapis"].append(f"nieużywane tensory: {len(X.nieuzyte)} → {len(Y.nieuzyte)}" if len(X.nieuzyte)!=len(Y.nieuzyte) else "nazwy nieużywanych tensorów")
    elif sorted((n,X.skrot(t),typ_t(t)) for n,t in X.wolne)!=sorted((n,Y.skrot(t),typ_t(t)) for n,t in Y.wolne): r["zapis"].append("treść tensorów, których model nie używa")
    if X.luzem!=Y.luzem or [ser(f) for f in a.functions if repr((X.dom(f.domain),f.name,f.overload)) in X.luzem]!=[ser(f) for f in b.functions if repr((Y.dom(f.domain),f.name,f.overload)) in Y.luzem]: r["zapis"].append("funkcje, których model nie używa")
    if [n.op_type for n in a.graph.node]!=[n.op_type for n in b.graph.node] and not X.martwe!=Y.martwe: r["zapis"].append("kolejność zapisu albo miejsce stałych")
    if sorted((X.dom(o.domain),o.version) for o in a.opset_import)!=sorted((X.dom(o.domain),o.version) for o in b.opset_import): r["zapis"].append("wersje zestawów operacji, których model nie używa")
    for x,y,o in((a,b,"model"),(a.graph,b.graph,"graf")):
        x,y=[bez_pol(q,("graph","node","initializer","functions","opset_import")) for q in(x,y)]; P=[f.name for f in x.DESCRIPTOR.fields]
        if ser(x)!=ser(y): r["zapis"]+=[f"pole {f} ({o})" for f in P if ser(bez_pol(x,[k for k in P if k!=f]))!=ser(bez_pol(y,[k for k in P if k!=f]))]
    tr=[([ser(q) for q in m.training_info],[skrot_zewn(t,k) for t in wszystkie(onnx.ModelProto(training_info=m.training_info)) if zewn(t)]) for m,k in((a,ka),(b,kb))]
    if tr[0]!=tr[1]: r["powod"]=["zmieniła się część modelu do treningu, a jej nie umiem porównać"]; return koniec("NIE ROZSTRZYGNIĘTO")
    if r["sterujace"]: return koniec("WARTOŚCI STERUJĄCE")
    if r["wagi"]: return koniec("TYLKO WARTOŚCI WAG")
    if not r["zapis"]: r["zapis"]=["inny zapis tych samych danych (np. kolejność, opisy albo pole, w którym są liczby)"]
    return koniec("RÓŻNICE W ZAPISIE")
def pokaz(r,ile=12):
    """Podobne linie z różnych warstw łączy w jedną i pokazuje tę z największą zmianą. Pełna lista jest w --json."""
    def klucz(x):
        a,q,b=x.rpartition(" · "); m=re.match(r"zmienione |\[|te same liczby",b) if q else None
        if m: gl,ogon=a,"te same" if m[0][0]=="t" else "zmiana"
        else: gl,k,ogon=x.partition("): ") if x.startswith("zmieniona ") else (x,"","")
        return re.sub(r"[a-z0-9]*\[[^\]]*\]|(?:wejście|wynik) \d+|\d+",lambda m:m[0] if not m[0].isdigit() else "N",gl),ogon
    def wielkosc(x):
        b=x.rpartition(" · ")[2]
        if "NaN" in b and "te same" not in b or re.search(r"\b(nan|inf)\b",b): return float("inf")
        m=re.search(r"największa różnica ([-+\d.e]+)",b); p=re.fullmatch(r"\[(.*)\] → \[(.*)\]",b)
        try: return float(m[1]) if m else max(abs(float(u)-float(v)) for u,v in zip(p[1].split(", "),p[2].split(", "))) if p else 0
        except ValueError: return 0
    L=[r["werdykt"]+" · "+r["opis"]]
    for k,n in (("uwagi","Uwaga"),("powod","Powód"),("wejscia_wyjscia","Wejścia i wyjścia"),("wersje","Wersje operacji"),("struktura","Operacje"),("polaczenia","Połączenia"),("sterujace","Wartości, które mogą sterować działaniem"),("wagi","Wagi"),("zapis","Sposób zapisu")):
        G=collections.OrderedDict()
        for x in r[k]: G.setdefault(klucz(x),[]).append(x)
        def linia(v):
            m=max(v,key=wielkosc)
            return "  "+(m if len(v)<2 else f"{len(v)} × podobnie, "+("największa zmiana: " if wielkosc(m) else "np. ")+m)
        if G: L+=["",f"{n} ({len(r[k])})"]+[linia(v) for v in list(G.values())[:ile]]+([f"  … i {len(G)-ile} innych rodzajów"] if len(G)>ile else [])
    return "\n".join(L)
def skrocony(m):                                                               # duże wagi zastąpione skrótem, niezależnie od tego, czy leżą w pamięci, czy na dysku
    q=onnx.ModelProto(); q.CopyFrom(m)
    for t in q.graph.initializer:
        if dlug(t.raw_data)>=PROG: t.raw_data=b"skrot"+bytes.fromhex(skr(t.raw_data))
    return q
def main(a):
    for f in(sys.stdout,sys.stderr):
        if hasattr(f,"reconfigure"): f.reconfigure(encoding="utf-8")            # na Windows zapis do pliku domyślnie nie zna strzałek
    if len(a)>=3 and a[0]=="zapisz":
        t,w=do_tekstu(lekko(a[1]),Path(a[1]).parent); g=Path(a[2]+".graf"); s=Path(a[2]+".safetensors")
        if g.exists() or s.exists(): raise Blad("Plik wynikowy już istnieje.")
        w.zapisz(s)
        lista=lambda w:[(k,d,list(x),dlug(b),skr(b)) for k,(d,x,b) in w.d.items()]
        if lista(Wagi.wczytaj(s))!=lista(w): s.unlink(); raise Blad("Zapisany plik wag różni się od modelu.")
        g.write_text(t,encoding="utf8",newline="\n"); print(f"{g.name}: {t.count(chr(10))} linii · {s.name}: {len(w.d)} wag · odbudowany model ma te same pola co oryginał")
    elif len(a)>=2 and a[0]=="widok": print(widok(lekko(a[1])),end="")
    elif len(a)>=3 and a[0]=="odbuduj":
        cel=Path(a[2])                                                          # dane zewnętrzne muszą leżeć tam, skąd przeczyta je nowy model
        try: t=Path(a[1]+".graf").read_text(encoding="utf8")
        except UnicodeDecodeError: raise Blad("Opis nie jest tekstem UTF-8.")
        w=Wagi.wczytaj(a[1]+".safetensors")
        try: m=z_tekstu(t,w,cel.parent)
        except Blad as e: raise Blad(f"{e} Jeśli model ma wagi w osobnych plikach, skopiuj je najpierw do folderu wyniku." if "zewn" in t else str(e))
        zapisz_model(m,cel)
        if ser(skrocony(lekko(cel)))!=ser(skrocony(m)): cel.unlink(); raise Blad("Zapisany plik różni się od modelu.")
        print("zapisano",a[2])
    elif len(a)>=3 and a[0]=="porownaj":
        r=porownaj(lekko(a[1]),lekko(a[2]),Path(a[1]).parent,Path(a[2]).parent); print(json.dumps(r,ensure_ascii=False) if "--json" in a else pokaz(r))
    else: print(__doc__); return 2
    return 0
if __name__=="__main__":
    try: sys.exit(main(sys.argv[1:]))
    except (Blad,OSError) as e: print("graf ·",e,file=sys.stderr); sys.exit(2)
