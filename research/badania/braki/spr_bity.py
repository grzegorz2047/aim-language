"""Własne sprawdzenie dwóch twierdzeń recenzji, bez jej kodu."""
import numpy as np,onnx,onnxruntime as ort
from onnx import helper as h,numpy_helper as nh,TensorProto as T
def v(n,s): return h.make_tensor_value_info(n,T.FLOAT,s)
def sess(m,opt=True):
    o=ort.SessionOptions(); o.log_severity_level=4; o.intra_op_num_threads=1
    o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL if opt else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(m.SerializeToString(),o)
def mk(nodes,i,o,init): return h.make_model(h.make_graph(nodes,"g",i,o,init),opset_imports=[h.make_opsetid("",17)],ir_version=8)
N=h.make_node; r=np.random.default_rng(3); W=nh.from_array(r.normal(size=(7,7)).astype("f4"),"W")
free=mk([N("MatMul",["x","W"],["a"]),N("Shape",["x"],["s"]),N("Gather",["s","j"],["d"]),N("Cast",["d"],["f"],to=1),N("Sqrt",["f"],["q"]),N("Div",["a","q"],["y"])],[v("x",["B","N"])],[v("y",None)],[W,nh.from_array(np.int64(1),"j")])
A=onnx.ModelProto(); A.CopyFrom(free)
for d,k in zip(A.graph.input[0].type.tensor_type.shape.dim,(3,7)): d.dim_value=k
C=mk([N("MatMul",["x","W"],["a"]),N("Div",["a","q"],["y"])],[v("x",[3,7])],[v("y",[3,7])],[W,nh.from_array(np.sqrt(np.float32(7)),"q")])
for opt in (True,False):
    f,a,c=(sess(m,opt) for m in (free,A,C)); df=da=0; mx=0
    for i in range(200):
        x=r.normal(size=(3,7)).astype("f4")*50; F,AA,CC=(s.run(None,{"x":x})[0] for s in (f,a,c))
        df+=F.tobytes()!=CC.tobytes(); da+=AA.tobytes()!=CC.tobytes(); mx=max(mx,np.max(abs(F-CC)/np.maximum(abs(F),1e-9)))
    print("optymalizacja",opt,"| C inne niż nietknięty:",df,"/200, C inne niż A:",da,"/200, największa różnica względna %.1e"%mx)
