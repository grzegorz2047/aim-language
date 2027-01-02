"""Pułapki ustalania długości: co robi sam ONNX i ONNX Runtime."""
import sys,numpy as np,onnx,onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T
def mk(nodes,i,o,init=()): return h.make_model(h.make_graph(nodes,"g",i,o,list(init)),opset_imports=[h.make_opsetid("",17)],ir_version=8)
def v(n,s,t=T.FLOAT): return h.make_tensor_value_info(n,t,s)
def run(m,x,name="x"):
    o=ort.SessionOptions(); o.log_severity_level=4
    try: return ort.InferenceSession(m.SerializeToString(),o).run(None,{name:x})[0]
    except Exception as e: return "BŁĄD "+str(e).replace("\n"," ")[:110]
# 1. ta sama nazwa w dwóch wymiarach
m=mk([h.make_node("Relu",["x"],["y"])],[v("x",["N","N"])],[v("y",["N","N"])]); print("1 N,N z 2x3:",type(run(m,np.zeros((2,3),"f4"))).__name__,"(ORT nie pilnuje nazw)" )
# 2. eksport z długością wpisaną na stałe w Reshape: nazwa mówi N, a działa tylko 8
m=mk([h.make_node("Reshape",["x","s"],["a"]),h.make_node("Relu",["a"],["y"])],[v("x",["N"])],[v("y",None)],[nh.from_array(np.array([2,4],np.int64),"s")]); print("2 stała w Reshape N=8:",getattr(run(m,np.zeros(8,"f4")),"shape",0),"N=6:",run(m,np.zeros(6,"f4")))
# 3. wyjście z deklaracją sprzeczną z rzeczywistością
m=mk([h.make_node("Relu",["x"],["y"])],[v("x",["N"])],[v("y",["M"])]); m.graph.input[0].type.tensor_type.shape.dim[0].dim_value=5
i=onnx.shape_inference.infer_shapes(m,strict_mode=True); print("3 wyjście M po ustaleniu N=5:",[d.dim_param or d.dim_value for d in i.graph.output[0].type.tensor_type.shape.dim])
# 4. wymiar zależny od danych
m=mk([h.make_node("NonZero",["x"],["y"])],[v("x",["N"])],[v("y",None,T.INT64)]); m.graph.input[0].type.tensor_type.shape.dim[0].dim_value=5
i=onnx.shape_inference.infer_shapes(m,data_prop=True); print("4 NonZero:",[d.dim_param or d.dim_value or "?" for d in i.graph.output[0].type.tensor_type.shape.dim])
# 5. fałszywy value_info
m=mk([h.make_node("Shape",["a"],["s"]),h.make_node("Abs",["x"],["a"]),h.make_node("Reshape",["x","s"],["y"])][1:2]+[h.make_node("Shape",["a"],["s"]),h.make_node("Reshape",["x","s"],["y"])],[v("x",[5])],[v("y",None)]); m.graph.value_info.append(v("a",[1,5]))
try: i=onnx.shape_inference.infer_shapes(m,data_prop=True); print("5 kłamiące value_info a:",[[d.dim_value for d in q.type.tensor_type.shape.dim] for q in i.graph.value_info if q.name=="a"])
except Exception as e: print("5 kłamiące value_info:",str(e)[:80])
# 6. ułamki z długości: bity zależnie od wątków i optymalizacji
m=mk([h.make_node("Shape",["x"],["s"]),h.make_node("Squeeze",["s"],["q"]),h.make_node("Range",["z","q","j"],["r"]),h.make_node("Cast",["r"],["f"],to=1),h.make_node("Add",["f","p"],["f1"]),h.make_node("Log",["f1"],["l"]),h.make_node("Sin",["l"],["y"])],[v("x",["N"])],[v("y",None)],[nh.from_array(np.int64(0),"z"),nh.from_array(np.int64(1),"j"),nh.from_array(np.float32(.5),"p")])
ref=None
for th in (1,2,4,8):
    for lv in (ort.GraphOptimizationLevel.ORT_DISABLE_ALL,ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
        o=ort.SessionOptions(); o.intra_op_num_threads=th; o.graph_optimization_level=lv
        y=ort.InferenceSession(m.SerializeToString(),o).run(None,{"x":np.zeros(50001,"f4")})[0]; ref=y if ref is None else ref; print("6 wątki",th,str(lv)[-11:],"innych bitów:",int((y.view("i4")!=ref.view("i4")).sum()))
# 7. wymiar bez nazwy i wymiar równy 0
m=mk([h.make_node("Relu",["x"],["y"])],[v("x",[0,4])],[v("y",None)]); print("7 wymiar 0 w pliku, podane 1:",getattr(run(m,np.zeros((1,4),"f4")),"shape",run(m,np.zeros((1,4),"f4"))))
