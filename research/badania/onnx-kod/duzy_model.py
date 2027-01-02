"""Próby na dużym modelu językowym. python duzy_model.py ODPOWIEDZI|ZMIANY MODEL.onnx [ODBUDOWANY.onnx]"""
import sys,time,copy; import numpy as np,onnx,ctypes
import graf as G
def pam():
    class C(ctypes.Structure): _fields_=[("cb",ctypes.c_ulong),("f",ctypes.c_ulong)]+[(k,ctypes.c_size_t) for k in("szczyt","ws","a","b","c","d","pf","ppf")]
    c=C(); c.cb=ctypes.sizeof(c); k=ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype=ctypes.c_void_p; k.K32GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()),ctypes.byref(c),c.cb); return f"{c.szczyt/2**20:.0f} MB"
if sys.argv[1]=="ODPOWIEDZI":
    import onnxruntime as ort; wy=[]
    for p in sys.argv[2:4]:
        o=ort.SessionOptions(); o.intra_op_num_threads=4; o.log_severity_level=4; s=ort.InferenceSession(p,o,providers=["CPUExecutionProvider"]); ids=np.array([[785,6722,315,9625,374]],np.int64); we=dict(input_ids=ids,attention_mask=np.ones_like(ids),position_ids=np.arange(5)[None]); we|={i.name:np.zeros((1,i.shape[1],0,i.shape[3]),np.float32) for i in s.get_inputs() if i.name.startswith("past")}
        r=s.run(None,we); wy.append(r); print("następny numer",r[0][0,-1].argmax(),"wyników",len(r)); del s
    print("wszystkie wyniki co do bitu:",all(a.tobytes()==b.tobytes() and a.shape==b.shape for a,b in zip(*wy))); sys.exit()
a=G.wczytaj(sys.argv[2]); W={t.name:t for t in a.graph.initializer}
def test(co,f,ocz):
    b=onnx.ModelProto(); b.CopyFrom(a); f(b); t=time.time(); r=G.porownaj(a,b); print(("OK  " if r["werdykt"]==ocz else "ŹLE ")+f"{co}: {r['werdykt']} {time.time()-t:.1f} s"); print("   ",[(k,len(v),v[:2]) for k,v in r.items() if v and k not in("werdykt","opis")])
duza=next(n for n in a.graph.node if n.op_type=="MatMulInteger" and n.input[1] in W and len(W[n.input[1]].raw_data)>1e6)
def waga(b): t=next(t for t in b.graph.initializer if t.name==duza.input[1]); q=bytearray(t.raw_data); q[1000]^=1; t.raw_data=bytes(q)
def nazwy(b):
    st={i.name for i in b.graph.input}|{o.name for o in b.graph.output}; f=lambda v:v if not v or v in st else "x"+v
    for n in b.graph.node:
        n.name="q"+n.name
        for l in(n.input,n.output):
            for i,v in enumerate(l): l[i]=f(v)
    for t in b.graph.initializer: t.name=f(t.name)
def wagi_warstw(b):
    k=[n for n in b.graph.node if n.op_type=="MatMulInteger"]; i,j=next((p,q) for p in range(len(k)) for q in range(p+1,len(k)) if list(W[k[p].input[1]].dims)==list(W[k[q].input[1]].dims)); k[i].input[1],k[j].input[1]=k[j].input[1],k[i].input[1]
def atr(b): n=[n for n in b.graph.node if n.op_type=="Softmax"][7]; n.attribute[0].i=1
def usun(b):
    k=[i for i,n in enumerate(b.graph.node) if n.op_type=="Sigmoid"][11]; o,w=b.graph.node[k].output[0],b.graph.node[k].input[0]; del b.graph.node[k]
    for n in b.graph.node:
        for i,v in enumerate(n.input):
            if v==o: n.input[i]=w
for q in(("bez zmian",lambda b:None,"TEN SAM MODEL"),("jeden bit jednej wagi",waga,"TYLKO WARTOŚCI WAG"),("wszystkie nazwy",nazwy,"RÓŻNICE W ZAPISIE"),("zamienione wagi dwóch miejsc",wagi_warstw,"INNY GRAF"),("oś w 8. Softmax",atr,"INNY GRAF"),("usunięta 12. aktywacja",usun,"INNY GRAF")): test(*q)
print("najwięcej pamięci",pam())
