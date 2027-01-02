"""Próba: wpisz długość 1 w zmienne wymiary, a przy kilku wyjściach zrób osobną sieć na każde. Oryginały bez zmian."""
import sys,onnx,numpy as np,onnxruntime as ort
for p in sys.argv[1:]:
    m=onnx.load(p+".onnx"); g=m.graph; print(p,[(i.name,[d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.input],"wyjść",len(g.output))
    del g.value_info[:]
    for v in (*g.input,*g.output):
        for d in v.type.tensor_type.shape.dim:
            if not d.HasField("dim_value") or d.dim_value<1: d.ClearField("dim_param"); d.dim_value=1
    outs=list(g.output)
    for k,o in enumerate(outs):
        q=onnx.ModelProto(); q.CopyFrom(m); del q.graph.output[:]; q.graph.output.extend([o]); need={o.name}; keep=[]
        for n in reversed(q.graph.node):
            if need&set(n.output): keep.append(n); need|=set(n.input)
        keep=keep[::-1]; nodes=[onnx.NodeProto() for _ in keep]
        for a,b in zip(nodes,keep): a.CopyFrom(b)
        del q.graph.node[:]; q.graph.node.extend(nodes); w=[t for t in q.graph.initializer if t.name in need]; w=[onnx.TensorProto.FromString(t.SerializeToString()) for t in w]; del q.graph.initializer[:]; q.graph.initializer.extend(w)
        x=np.random.default_rng(1).normal(size=[d.dim_value for d in g.input[0].type.tensor_type.shape.dim]).astype("f4")
        a=ort.InferenceSession(p+".onnx").run([o.name],{g.input[0].name:x})[0]; b=ort.InferenceSession(q.SerializeToString()).run(None,{g.input[0].name:x})[0]
        onnx.save(q,f"u_{p}_{k}.onnx"); print("  wyjście",k,"te same bity:",a.tobytes()==b.tobytes(),"działań",len(nodes),"z",len(g.node))
