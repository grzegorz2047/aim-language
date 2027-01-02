import onnx,numpy as np,sys; from onnx import helper as o,numpy_helper as h
N,d,H,V=int(sys.argv[1]),32,4,100; r=np.random.default_rng(0); I=[];X=[]; c=[0]
def w(n,*s): I.append(h.from_array((r.standard_normal(s)*.1).astype(np.float32),n)); return n
def k(n,v): I.append(h.from_array(np.array(v),n)); return n
def op(t,*i,**a): c[0]+=1; X.append(o.make_node(t,list(i),[f"q{c[0]}"],**a)); return f"q{c[0]}"
sh=k("ksz",np.array([0,0,H,d//H])); sb=k("ksz2",np.array([0,0,d])); sc=k("skala",np.float32((d//H)**.5)); ma=k("maska",np.triu(np.full((16,16),-1e9,np.float32),1))
x=op("Add",op("Gather",w("tokeny",V,d),"ids"),w("pozycje",16,d))
for i in range(N):
    p=f"warstwa.{i}."; y=op("LayerNormalization",x,w(p+"norma1",d)); f=lambda n:op("Transpose",op("Reshape",op("MatMul",y,w(p+n,d,d)),sh),perm=[0,2,1,3]); q,e,v=f("zapytanie"),f("klucz"),f("wartosc")
    a=op("Softmax",op("Add",op("Div",op("MatMul",q,op("Transpose",e,perm=[0,1,3,2])),sc),ma)); x=op("Add",x,op("MatMul",op("Reshape",op("Transpose",op("MatMul",a,v),perm=[0,2,1,3]),sb),w(p+"wynik",d,d)))
    y=op("LayerNormalization",x,w(p+"norma2",d)); x=op("Add",x,op("MatMul",op("Relu",op("MatMul",y,w(p+"mlp1",d,4*d))),w(p+"mlp2",4*d,d)))
z=op("MatMul",x,w("wyjscie",d,V)); X[-1].output[0]="logits"
onnx.save(o.make_model(o.make_graph(X,"g",[o.make_tensor_value_info("ids",7,["b",16])],[o.make_tensor_value_info("logits",1,["b",16,V])],I),opset_imports=[o.make_opsetid("",18)],ir_version=9),f"gpt{N}.onnx")
